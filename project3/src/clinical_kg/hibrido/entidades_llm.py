"""E2 · Menções de entidades propostas pelo LLM e ancoradas no UMLS com SapBERT.

O gargalo medido no MACCROBAT é o reconhecimento de entidades (F1 exato 0,42 do gazetteer do P1).
Aqui o LLM lê cada sentença e propõe menções com a categoria; duas verificações decidem o que fica:

1. **regra literal**: a menção tem de ser um trecho da sentença (o LLM não pode parafrasear);
2. **âncora no UMLS**: a menção é codificada com o SapBERT (Liu et al., 2021) e comparada aos nomes
   dos conceitos UMLS do projeto; abaixo de um limiar de similaridade ela é descartada, acima ela
   ganha o CUI do vizinho mais próximo.

Vocabulário: os conceitos UMLS que o gazetteer do P1 achou nos corpora da aplicação
(data/processed/app/*/entidades.csv), com nome preferido e formas de superfície. É um recorte do
UMLS (o UMLS completo é licenciado e não está no repositório), e inclui conceitos achados no
próprio MACCROBAT; por isso a âncora mede "ligável a um conceito já visto", não o UMLS inteiro.

Âncoras comparadas: `sapbert` (cambridgeltl/SapBERT-from-PubMedBERT-fulltext, vetor [CLS]) e
`caracteres` (cosseno de trigramas de caracteres), uma linha de base sem modelo.

    python -m clinical_kg.hibrido.entidades_llm anotar  --docs 30      # LLM: preenche o cache
    python -m clinical_kg.hibrido.entidades_llm avaliar --docs 30      # SapBERT + medida

Grava data/processed/resultados/maccrobat/p3_e2_entidades.csv e p3_e2_resumo.csv.
"""

import argparse
import collections
import csv
import json
import math
import random
import re

from clinical_kg.maccrobat.avaliacao import GRUPO_P1, GRUPOS, casar_entidades, gold_entidades
from clinical_kg.paths import CACHE, PASTA_APP, RESULTADOS_MACCROBAT

TIPOS = ("Diagnosis", "Symptom", "Finding", "Exam", "Treatment", "BodyPart")
MODELO_SAPBERT = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"

SISTEMA = """You are a clinical named-entity recognizer. From ONE sentence of a clinical case report, list every
mention of these categories:
- Diagnosis: diseases, disorders, syndromes
- Symptom: what the patient feels or reports
- Finding: signs and abnormal results found by examination or tests
- Exam: diagnostic procedures, lab tests, imaging
- Treatment: medications, therapeutic procedures, surgeries
- BodyPart: anatomical structures and locations
Copy each mention EXACTLY as it appears in the sentence (same words, same order); do not paraphrase,
do not add words. Keep mentions short (the entity itself, without articles).
Answer ONLY with JSON: {"entities": [{"text": "...", "type": "<one of the categories>"}]}"""


# -------------------------------------------------------------------------------------------
# sentenças e chamadas ao LLM

def sentencas(texto: str) -> list[tuple[int, int]]:
    """(início, fim) de cada sentença: corta em . ! ? seguidos de espaço e maiúscula ou fim de linha."""
    limites, inicio = [], 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z(\[]|\s*\n|\s*$)|\n+", texto):
        fim = m.end()
        if texto[inicio:fim].strip():
            limites.append((inicio, fim))
        inicio = fim
    if texto[inicio:].strip():
        limites.append((inicio, len(texto)))
    return limites


def amostra_de_documentos(n: int, semente: int = 13):
    from clinical_kg.maccrobat.brat import ler_zip
    from clinical_kg.maccrobat.preparar import garantir_zip
    docs = sorted(ler_zip(garantir_zip()), key=lambda d: str(d.pmid))
    return random.Random(semente).sample(docs, min(n, len(docs)))


def _json(texto: str) -> list[dict]:
    m = re.search(r"\{.*\}", texto, re.DOTALL)
    if not m:
        return []
    try:
        dados = json.loads(m.group(0))
    except ValueError:
        return []
    ents = dados.get("entities", []) if isinstance(dados, dict) else []
    return [e for e in ents if isinstance(e, dict) and isinstance(e.get("text"), str)
            and e.get("type") in TIPOS and e["text"].strip()]


def mencoes_llm(doc, provedor) -> tuple[list[dict], collections.Counter]:
    """Menções do LLM com posição no documento. Conta as propostas e as descartadas pela regra literal."""
    conta = collections.Counter()
    saida = []
    for ini, fim in sentencas(doc.texto):
        frase = doc.texto[ini:fim]
        resposta = provedor.completar(f"Sentence: {frase.strip()}", sistema=SISTEMA, temperatura=0.0)
        ocupados = []
        for e in _json(resposta):
            conta["propostas"] += 1
            alvo = e["text"].strip()
            pos = [m.start() for m in re.finditer(re.escape(alvo), frase, re.IGNORECASE)]
            pos = [p for p in pos if not any(p < f and o < p + len(alvo) for o, f in ocupados)]
            if not pos:
                conta["descartadas_regra_literal"] += 1
                continue
            p = pos[0]
            ocupados.append((p, p + len(alvo)))
            saida.append({"start": ini + p, "end": ini + p + len(alvo), "texto": frase[p:p + len(alvo)],
                          "entity_type": e["type"]})
    return saida, conta


# -------------------------------------------------------------------------------------------
# vocabulário e âncoras

def vocabulario_umls() -> dict[str, tuple[str, str]]:
    """{nome em minúsculas: (cui, nome preferido)} com nomes preferidos e formas de superfície."""
    nomes = {}
    for pasta in sorted(PASTA_APP.iterdir()):
        arquivo = pasta / "entidades.csv"
        if not arquivo.exists():
            continue
        with open(arquivo, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not r.get("cui"):
                    continue
                for n in (r.get("preferred_term", ""), r.get("surface_text", "")):
                    n = n.strip().lower()
                    if 2 < len(n) < 80:
                        nomes.setdefault(n, (r["cui"], r.get("preferred_term", n)))
    return nomes


def _normalizar(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class AncoraCaracteres:
    """Cosseno de trigramas de caracteres: linha de base sem modelo (e a âncora usada nos testes)."""
    nome = "caracteres"

    def __init__(self, nomes: list[str]):
        self.nomes = nomes
        self.indice = collections.defaultdict(list)
        self.vetores = []
        for k, n in enumerate(nomes):
            v = self._vetor(n)
            self.vetores.append(v)
            for g in v:
                self.indice[g].append(k)

    @staticmethod
    def _vetor(texto: str) -> dict:
        t = f"  {texto.lower()} "
        c = collections.Counter(t[i:i + 3] for i in range(len(t) - 2))
        n = math.sqrt(sum(x * x for x in c.values())) or 1.0
        return {g: x / n for g, x in c.items()}

    def vizinhos(self, mencoes: list[str]) -> list[tuple[int, float]]:
        saida = []
        for m in mencoes:
            v = self._vetor(m)
            candidatos = collections.Counter()
            for g, x in v.items():
                for k in self.indice.get(g, ()):
                    candidatos[k] += x * self.vetores[k][g]
            saida.append(max(candidatos.items(), key=lambda kv: kv[1]) if candidatos else (-1, 0.0))
        return saida


class AncoraSapBERT:
    """SapBERT: vetor [CLS] normalizado; vizinho mais próximo por produto interno."""
    nome = "sapbert"

    def __init__(self, nomes: list[str], modelo: str = MODELO_SAPBERT, lote: int = 128):
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.np, self.torch = np, torch
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(modelo)
        self.modelo = AutoModel.from_pretrained(modelo).to(self.dispositivo).eval()
        self.lote = lote
        cache = CACHE / "sapbert" / f"vocab_{len(nomes)}.npy"
        if cache.exists():
            self.matriz = np.load(cache)
        else:
            print(f"SapBERT: codificando {len(nomes)} nomes do vocabulário em {self.dispositivo}…", flush=True)
            self.matriz = self._codificar(nomes)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.matriz)

    def _codificar(self, textos: list[str]):
        partes = []
        with self.torch.no_grad():
            for i in range(0, len(textos), self.lote):
                t = self.tok(textos[i:i + self.lote], padding=True, truncation=True, max_length=25,
                             return_tensors="pt").to(self.dispositivo)
                cls = self.modelo(**t).last_hidden_state[:, 0, :]
                partes.append(self.torch.nn.functional.normalize(cls, dim=-1).cpu().numpy())
        return self.np.concatenate(partes) if partes else self.np.zeros((0, 768), dtype="float32")

    def vizinhos(self, mencoes: list[str]) -> list[tuple[int, float]]:
        if not mencoes:
            return []
        q = self._codificar(mencoes)
        sims = q @ self.matriz.T
        idx = sims.argmax(axis=1)
        return [(int(k), float(sims[i, k])) for i, k in enumerate(idx)]


# -------------------------------------------------------------------------------------------
# medida

def entidades_gazetteer() -> dict[str, list[dict]]:
    por_caso = collections.defaultdict(list)
    with open(PASTA_APP / "maccrobat" / "entidades.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            por_caso[r["case_id"]].append({"start": int(r["start"]), "end": int(r["end"]),
                                           "entity_type": r["entity_type"]})
    return por_caso


def medir(docs, previstas_por_doc: dict) -> dict:
    """F1 exato e com sobreposição, com e sem tipo (mesma convenção de maccrobat.avaliacao)."""
    conta = collections.Counter()
    for doc in docs:
        gold = gold_entidades(doc)
        prev = [(e["start"], e["end"], GRUPO_P1[e["entity_type"]]) for e in previstas_por_doc.get(doc.pmid, [])]
        for modo in ("exato", "exato_tipo", "sobreposicao", "sobreposicao_tipo"):
            ok_g, ok_p = casar_entidades(gold, prev, modo)
            conta[(modo, "vg")] += len(ok_g)
            conta[(modo, "vp")] += len(ok_p)
        conta["gold"] += len(gold)
        conta["prev"] += len(prev)
    linha = {"gold": conta["gold"], "previstas": conta["prev"]}
    for modo in ("exato", "exato_tipo", "sobreposicao", "sobreposicao_tipo"):
        p = conta[(modo, "vp")] / conta["prev"] if conta["prev"] else 0.0
        r = conta[(modo, "vg")] / conta["gold"] if conta["gold"] else 0.0
        linha[f"{modo}_p"], linha[f"{modo}_r"] = round(p, 4), round(r, 4)
        linha[f"{modo}_f1"] = round(2 * p * r / (p + r), 4) if p + r else 0.0
    return linha


def uniao(a: list[dict], b: list[dict]) -> list[dict]:
    """O gazetteer mais as menções do LLM que não se sobrepõem a nenhuma entidade dele."""
    return a + [e for e in b if not any(e["start"] < x["end"] and x["start"] < e["end"] for x in a)]


def cmd_anotar(args):
    from clinical_kg.llm.provedor import provedor_padrao
    provedor = provedor_padrao()
    docs = amostra_de_documentos(args.docs, args.semente)
    total = collections.Counter()
    for k, doc in enumerate(docs):
        _, conta = mencoes_llm(doc, provedor)
        total.update(conta)
        print(f"{k + 1}/{len(docs)} PMID {doc.pmid}: {conta['propostas']} menções", flush=True)
    print(f"\n{total['propostas']} menções propostas; {total['descartadas_regra_literal']} descartadas pela regra literal")


def cmd_avaliar(args):
    from clinical_kg.llm.provedor import provedor_padrao
    provedor = provedor_padrao()
    docs = amostra_de_documentos(args.docs, args.semente)
    vocab = vocabulario_umls()
    nomes = sorted(vocab)
    print(f"{len(docs)} documentos do MACCROBAT; vocabulário UMLS: {len(nomes)} nomes, "
          f"{len({c for c, _ in vocab.values()})} conceitos", flush=True)

    llm, conta = {}, collections.Counter()
    for doc in docs:
        llm[doc.pmid], c = mencoes_llm(doc, provedor)
        conta.update(c)
    gaz_por_caso = entidades_gazetteer()
    gaz = {doc.pmid: gaz_por_caso.get(f"MACCROBAT_{doc.pmid}", []) for doc in docs}

    ancoras = [AncoraCaracteres(nomes)]
    if not args.sem_sapbert:
        ancoras.append(AncoraSapBERT(nomes))

    linhas = [{"variante": "gazetteer do P1", "ancora": "-", "limiar": "-", **medir(docs, gaz)},
              {"variante": "LLM (só a regra literal)", "ancora": "-", "limiar": "-", **medir(docs, llm)},
              {"variante": "gazetteer + LLM", "ancora": "-", "limiar": "-",
               **medir(docs, {d: uniao(gaz[d], llm[d]) for d in llm})}]
    ligacoes = []
    for ancora in ancoras:
        todas = [(d, e) for d in llm for e in llm[d]]
        viz = ancora.vizinhos([e["texto"] for _, e in todas])
        for (d, e), (k, s) in zip(todas, viz):
            e[f"sim_{ancora.nome}"], e[f"cui_{ancora.nome}"] = s, (vocab[nomes[k]][0] if k >= 0 else "")
            e[f"conceito_{ancora.nome}"] = vocab[nomes[k]][1] if k >= 0 else ""
        for limiar in args.limiares:
            filtradas = {d: [e for e in llm[d] if e[f"sim_{ancora.nome}"] >= limiar] for d in llm}
            linhas.append({"variante": "LLM ancorado", "ancora": ancora.nome, "limiar": limiar,
                           **medir(docs, filtradas)})
            linhas.append({"variante": "gazetteer + LLM ancorado", "ancora": ancora.nome, "limiar": limiar,
                           **medir(docs, {d: uniao(gaz[d], filtradas[d]) for d in llm})})
    for d in llm:
        for e in llm[d]:
            ligacoes.append({"pmid": d, **e})

    RESULTADOS_MACCROBAT.mkdir(parents=True, exist_ok=True)
    with open(RESULTADOS_MACCROBAT / "p3_e2_entidades.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    with open(RESULTADOS_MACCROBAT / "p3_e2_mencoes.csv", "w", newline="", encoding="utf-8") as f:
        campos = sorted({k for l in ligacoes for k in l}, key=lambda k: (k not in ("pmid", "start", "end", "texto",
                                                                                  "entity_type"), k))
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(ligacoes)
    with open(RESULTADOS_MACCROBAT / "p3_e2_resumo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["documentos", "sentencas", "mencoes_propostas", "descartadas_regra_literal", "nomes_vocab",
                    "modelo_llm"])
        w.writerow([len(docs), sum(len(sentencas(d.texto)) for d in docs), conta["propostas"],
                    conta["descartadas_regra_literal"], len(nomes), provedor.modelo])

    print(f"\nmenções propostas pelo LLM: {conta['propostas']}; descartadas pela regra literal: "
          f"{conta['descartadas_regra_literal']}")
    print(f"{'variante':<28}{'âncora':<12}{'limiar':>7}{'prev':>7}{'F1 exato':>10}{'P':>7}{'R':>7}"
          f"{'F1 sobrep.':>12}{'F1 ex.tipo':>12}")
    for l in linhas:
        print(f"{l['variante']:<28}{l['ancora']:<12}{str(l['limiar']):>7}{l['previstas']:>7}{l['exato_f1']:>10.3f}"
              f"{l['exato_p']:>7.3f}{l['exato_r']:>7.3f}{l['sobreposicao_f1']:>12.3f}{l['exato_tipo_f1']:>12.3f}")
    print("\ndata/processed/resultados/maccrobat/p3_e2_{entidades,mencoes,resumo}.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nome, func, ajuda in (("anotar", cmd_anotar, "chama o LLM nas sentenças da amostra (preenche o cache)"),
                              ("avaliar", cmd_avaliar, "ancora com SapBERT e mede contra o gold do MACCROBAT")):
        p = sub.add_parser(nome, help=ajuda)
        p.add_argument("--docs", type=int, default=30, help="documentos do MACCROBAT na amostra")
        p.add_argument("--semente", type=int, default=13)
        if nome == "avaliar":
            p.add_argument("--limiares", type=float, nargs="+", default=[0.6, 0.7, 0.8])
            p.add_argument("--sem-sapbert", action="store_true", help="só a âncora por caracteres")
        p.set_defaults(func=func)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
