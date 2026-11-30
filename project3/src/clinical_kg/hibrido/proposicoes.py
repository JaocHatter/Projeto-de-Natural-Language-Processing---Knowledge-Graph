"""E1 · Quebra de sentenças em proposições atômicas (atividade *Breaking Sentences*).

Frases clínicas empacotam vários fatos ("...ESR of 120 mm/h, CRP of 91 mg/dl, a white blood cell count of
28,000/mm3..."). A etapa de medidas do P1 liga cada valor à entidade mais próxima que vem antes dele na
mesma sentença; quando a sentença é uma lista longa, essa vizinhança erra.

Aqui o LLM reescreve cada sentença que tem alguma medida como proposições atômicas, um fato por linha, e
uma **regra literal** confere cada proposição: todo número e toda palavra de conteúdo dela têm de estar na
sentença original, senão ela é descartada (o LLM não pode acrescentar nada). Depois, cada medida é ligada à
entidade que aparece **na mesma proposição** que o seu número; se nenhuma proposição aceita decide, vale a
ligação do P1.

Medida (MACCROBAT, entidades do gold, como em `avaliar_medidas`): dos vínculos valor -> exame e
dose -> medicamento anotados e detectados pelo P1, quantos são ligados ao alvo certo pelo P1 sobre o texto
original e quantos com as proposições. Também contamos vínculos corrigidos e estragados.

    python -m clinical_kg.hibrido.proposicoes anotar     # LLM: preenche o cache
    python -m clinical_kg.hibrido.proposicoes avaliar    # medida (só lê o cache)

Grava data/processed/resultados/maccrobat/p3_e1_{medidas,resumo}.csv e p3_e1_proposicoes.jsonl.
"""

import argparse
import collections
import csv
import json
import re

from clinical_kg.paths import RESULTADOS_MACCROBAT

SISTEMA = """You split ONE sentence of a clinical case report into atomic propositions: short sentences that
each state exactly one fact.
Rules:
- Copy words, numbers and units EXACTLY as they appear in the sentence. Do not paraphrase, translate,
  interpret or add any information that is not written in the sentence.
- Every number with its unit must stay in the same proposition as the test, measurement or medication it
  belongs to (e.g. "C-reactive protein was 91 mg/dl").
- If the sentence has only one fact, return it as a single proposition.
Answer ONLY with JSON: {"propositions": ["...", "..."]}"""

# Palavras de ligação que o LLM pode usar para montar a proposição sem que contem como conteúdo novo.
LIGACAO = {
    "the", "and", "with", "was", "were", "is", "are", "has", "had", "have", "been", "be", "of", "for", "at",
    "on", "in", "to", "by", "from", "patient", "patients", "his", "her", "their", "this", "that", "which",
    "there", "also", "value", "values", "level", "levels", "count", "showed", "shows", "revealed", "found",
    "measured", "given", "received", "administered", "noted", "result", "results", "she", "he", "they", "it",
    "its", "an", "a", "as", "not", "no", "per", "dose", "daily", "who",
}
_TOKEN = re.compile(r"[A-Za-z]+|\d+(?:[.,]\d+)*")


def _numeros(texto: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)*", texto)


def verificar(proposicao: str, frase: str) -> list[str]:
    """Tokens da proposição que não estão na frase (lista vazia = aceita pela regra literal)."""
    frase_baixa = frase.lower()
    palavras_frase = set(re.findall(r"[a-z]+", frase_baixa))
    numeros_frase = set()
    for n in _numeros(frase):        # "28,000" vale como "28,000", "28000", "28" e "000"
        numeros_frase.update({n, n.replace(",", ""), *re.split(r"[.,]", n)})
    faltando = []
    for tok in _TOKEN.findall(proposicao):
        if tok[0].isdigit():
            if tok not in numeros_frase and tok.replace(",", "") not in numeros_frase:
                faltando.append(tok)
            continue
        baixa = tok.lower()
        if len(baixa) < 3 or baixa in LIGACAO:
            continue
        if baixa not in palavras_frase and baixa not in frase_baixa:
            faltando.append(tok)
    return faltando


def _json(texto: str) -> list[str]:
    m = re.search(r"\{.*\}", texto, re.DOTALL)
    if not m:
        return []
    try:
        dados = json.loads(m.group(0))
    except ValueError:
        return []
    props = dados.get("propositions", []) if isinstance(dados, dict) else []
    return [p.strip() for p in props if isinstance(p, str) and p.strip()]


def sentencas_com_medida(texto: str):
    """(índice, início, fim) das sentenças do P1 que têm alguma medida número + unidade."""
    from clinical_kg.extraction.measurements import _sentence_index, find_measurements, split_sentences
    spans = split_sentences(texto)
    inicios = [s for s, _ in spans]
    com = sorted({_sentence_index(m["start"], inicios) for m in find_measurements(texto)})
    return [(i, *spans[i]) for i in com]


def proposicoes_do_documento(doc, provedor) -> tuple[dict, collections.Counter]:
    """{índice da sentença: [(proposição, aceita, faltando)]} e as contagens."""
    conta = collections.Counter()
    saida = {}
    for i, ini, fim in sentencas_com_medida(doc.texto):
        frase = doc.texto[ini:fim].strip()
        if not frase:
            continue
        resposta = provedor.completar(f"Sentence: {frase}", sistema=SISTEMA, temperatura=0.0)
        props = _json(resposta)
        conta["sentencas"] += 1
        conta["sem_json"] += int(not props)
        itens = []
        for p in props:
            falta = verificar(p, frase)
            conta["propostas"] += 1
            conta["descartadas"] += int(bool(falta))
            itens.append((p, not falta, falta))
        saida[i] = itens
    return saida, conta


def _contem(texto: str, alvo: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(alvo.lower()) + r"(?![a-z0-9])", texto.lower()) is not None


def _contem_numero(texto: str, numero: str) -> bool:
    return re.search(r"(?<![\d.,])" + re.escape(numero) + r"(?![\d])", texto) is not None


def ligar_por_proposicao(medida: dict, texto: str, entidades: list[dict], inicios: list[int],
                         props_da_sentenca: list[tuple]) -> dict | None:
    """Entidade ligada pela proposição que contém o número da medida, ou None (fica a regra do P1).

    Entre as proposições aceitas que têm o número, usa a mais curta (a mais atômica). Candidatas são as
    entidades da mesma sentença cujo texto aparece nessa proposição; ganha a mais próxima antes da medida,
    senão a mais próxima depois.
    """
    from clinical_kg.extraction.measurements import _sentence_index
    nums = _numeros(texto[medida["start"]:medida["end"]])
    if not nums or not props_da_sentenca:
        return None
    aceitas = [p for p, ok, _ in props_da_sentenca if ok and _contem_numero(p, nums[0])]
    if not aceitas:
        return None
    prop = min(aceitas, key=len)
    s = _sentence_index(medida["start"], inicios)
    cands = [e for e in entidades
             if _sentence_index(e["start"], inicios) == s
             and not (e["start"] < medida["end"] and medida["start"] < e["end"])
             and _contem(prop, e["surface_text"])]
    if not cands:
        return None
    antes = [e for e in cands if e["end"] <= medida["start"]]
    if antes:
        escolhida = max(antes, key=lambda e: e["end"])
    else:
        escolhida = min(cands, key=lambda e: e["start"])
    return {"linked_entity_start": escolhida["start"], "linked_entity_end": escolhida["end"],
            "linked_entity_surface": escolhida["surface_text"], "proposicao": prop}


def _sobrepoe(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def avaliar(documentos, provedor) -> tuple[list[dict], collections.Counter, list[dict]]:
    """Vínculos certos do P1 (texto original) e com proposições, por papel."""
    from clinical_kg.extraction.measurements import find_measurements, link_measurement, split_sentences
    from clinical_kg.maccrobat.mapeamento import entidades_p1, relacoes_mapeadas
    from clinical_kg.extraction.measurements import _sentence_index

    conta_llm = collections.Counter()
    c = collections.Counter()
    exemplos = []
    for doc in documentos:
        props, cl = proposicoes_do_documento(doc, provedor)
        conta_llm.update(cl)
        ents, _ = entidades_p1(doc)
        inicios = [s for s, _ in split_sentences(doc.texto)]
        medidas = find_measurements(doc.texto)
        for r in relacoes_mapeadas(doc):
            papel = r["papel_p3"]
            if papel not in ("VALOR_DE_EXAME", "DOSE_DE_MEDICAMENTO"):
                continue
            if papel == "DOSE_DE_MEDICAMENTO" and r["arg1_tipo"] != "Dosage":
                continue
            valor, alvo = doc.trechos[r["arg1"]], doc.trechos[r["arg2"]]
            if not any(ch.isdigit() for ch in valor.texto):
                continue
            achada = next((m for m in medidas if _sobrepoe((m["start"], m["end"]), (valor.inicio, valor.fim))), None)
            if achada is None:
                continue
            c[(papel, "detectadas")] += 1
            base = link_measurement(achada, ents, inicios)
            certo_base = base["linked_entity_start"] != "" and _sobrepoe(
                (int(base["linked_entity_start"]), int(base["linked_entity_end"])), (alvo.inicio, alvo.fim))
            s = _sentence_index(achada["start"], inicios)
            novo = ligar_por_proposicao(achada, doc.texto, ents, inicios, props.get(s, []))
            if novo is None:
                certo_e1 = certo_base
            else:
                c[(papel, "decididas_por_proposicao")] += 1
                certo_e1 = _sobrepoe((novo["linked_entity_start"], novo["linked_entity_end"]), (alvo.inicio, alvo.fim))
            c[(papel, "certas_p1")] += certo_base
            c[(papel, "certas_e1")] += certo_e1
            c[(papel, "corrigidas")] += (certo_e1 and not certo_base)
            c[(papel, "estragadas")] += (certo_base and not certo_e1)
            if novo is not None and certo_e1 != certo_base:
                exemplos.append({"pmid": doc.pmid, "papel": papel, "valor": valor.texto, "alvo_gold": alvo.texto,
                                 "p1": base["linked_entity_surface"], "e1": novo["linked_entity_surface"],
                                 "proposicao": novo["proposicao"], "e1_certo": certo_e1})
    linhas = []
    for papel in ("VALOR_DE_EXAME", "DOSE_DE_MEDICAMENTO"):
        det = c[(papel, "detectadas")]
        linhas.append({
            "vinculo": papel, "detectadas": det,
            "decididas_por_proposicao": c[(papel, "decididas_por_proposicao")],
            "certas_p1": c[(papel, "certas_p1")], "acerto_p1": round(c[(papel, "certas_p1")] / det, 4) if det else 0.0,
            "certas_e1": c[(papel, "certas_e1")], "acerto_e1": round(c[(papel, "certas_e1")] / det, 4) if det else 0.0,
            "corrigidas": c[(papel, "corrigidas")], "estragadas": c[(papel, "estragadas")],
        })
    return linhas, conta_llm, exemplos


def _documentos(n: int | None):
    from clinical_kg.maccrobat.brat import ler_zip
    from clinical_kg.maccrobat.preparar import garantir_zip
    docs = sorted(ler_zip(garantir_zip()), key=lambda d: str(d.pmid))
    return docs[:n] if n else docs


def cmd_anotar(args):
    from clinical_kg.llm.provedor import provedor_padrao
    provedor = provedor_padrao()
    docs = _documentos(args.docs)
    total = collections.Counter()
    for k, doc in enumerate(docs):
        _, conta = proposicoes_do_documento(doc, provedor)
        total.update(conta)
        print(f"{k + 1}/{len(docs)} PMID {doc.pmid}: {conta['sentencas']} sentenças, {conta['propostas']} "
              f"proposições, {conta['descartadas']} descartadas", flush=True)
    print(f"\n{total['sentencas']} sentenças; {total['propostas']} proposições; "
          f"{total['descartadas']} descartadas pela regra literal; chamadas novas ao LLM: {provedor.chamadas}")


def cmd_avaliar(args):
    from clinical_kg.llm.provedor import provedor_padrao
    provedor = provedor_padrao()
    docs = _documentos(args.docs)
    linhas, conta, exemplos = avaliar(docs, provedor)
    RESULTADOS_MACCROBAT.mkdir(parents=True, exist_ok=True)
    with open(RESULTADOS_MACCROBAT / "p3_e1_medidas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    with open(RESULTADOS_MACCROBAT / "p3_e1_resumo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["documentos", "sentencas", "proposicoes", "descartadas_regra_literal", "sem_json", "modelo_llm"])
        w.writerow([len(docs), conta["sentencas"], conta["propostas"], conta["descartadas"], conta["sem_json"],
                    provedor.modelo])
    with open(RESULTADOS_MACCROBAT / "p3_e1_exemplos.jsonl", "w", encoding="utf-8") as f:
        for e in exemplos:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{len(docs)} documentos; {conta['sentencas']} sentenças com medida; {conta['propostas']} proposições; "
          f"{conta['descartadas']} descartadas pela regra literal; {conta['sem_json']} respostas sem JSON")
    print(f"{'vínculo':<22}{'detect.':>8}{'por prop.':>10}{'P1':>8}{'E1':>8}{'corrig.':>9}{'estrag.':>9}")
    for l in linhas:
        print(f"{l['vinculo']:<22}{l['detectadas']:>8}{l['decididas_por_proposicao']:>10}{l['acerto_p1']:>8.3f}"
              f"{l['acerto_e1']:>8.3f}{l['corrigidas']:>9}{l['estragadas']:>9}")
    print("\ndata/processed/resultados/maccrobat/p3_e1_{medidas,resumo}.csv e p3_e1_exemplos.jsonl")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for nome, fn in (("anotar", cmd_anotar), ("avaliar", cmd_avaliar)):
        s = sub.add_parser(nome)
        s.add_argument("--docs", type=int, default=None, help="só os N primeiros documentos (padrão: todos)")
        s.set_defaults(fn=fn)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
