"""Conversa natural com o paciente virtual: o LLM fala, a ficha manda, uma regra confere.

O LLM recebe só a ficha (o que o paciente tem, o que ele nega) e responde ao estudante em
primeira pessoa, em linguagem de paciente. Toda resposta passa por `verificar` antes de chegar
à tela:

* **alucinação**: nenhum conceito do vocabulário do grafo (todos os fatos e diagnósticos dos
  perfis) pode ser afirmado se não estiver na ficha;
* **polaridade**: um fato que o paciente tem não pode sair negado, e um fato que ele nega não
  pode sair afirmado;
* **diagnóstico**: o paciente não conhece o próprio diagnóstico e nunca o diz.

Se a resposta falha, o LLM tenta de novo (outra amostra); se falha outra vez, a resposta sai pela
regra (`Atendimento.perguntar`). Assim a conversa é natural quando o LLM acerta e nunca é infiel.

    python -m clinical_kg.paciente.conversa avaliar --n 30

mede a fidelidade do LLM antes da regra (o que ele faria sozinho) e depois dela, em perguntas
sobre cada sintoma da ficha, cada sintoma negado e sintomas de diagnósticos concorrentes que o
paciente não tem. Grava data/processed/resultados/ida_volta/p3_conversa_fidelidade.csv e as
respostas em p3_conversa_respostas.jsonl.
"""

import argparse
import json
import random
import re
from dataclasses import dataclass, field

from .dialogo import Atendimento, Resposta, palavras
from .ficha import Ficha, ItemFicha, concorrentes

NEGACAO = re.compile(r"\b(no|not|none|never|nothing|without|deny|denies|denied|neither|nor|"
                     r"don't|dont|doesn't|haven't|havent|hasn't|didn't|isn't|aren't|wasn't|can't|"
                     r"do not|have not|did not|has not)\b", re.IGNORECASE)

SISTEMA = """You are role-playing a PATIENT in a medical-school training simulation. A student doctor is talking to you.
Speak in the first person, in plain everyday English, the way a real patient talks: short (1 to 3 sentences),
natural, you may show some worry or emotion.

STRICT RULES
1. You only know the facts in YOUR RECORD. Never invent symptoms, history, medications, test results or diagnoses.
2. Things you HAVE: if the doctor asks, say you have them, using the name exactly as written at least once.
3. Things you DO NOT HAVE: if the doctor asks, say clearly that you do not have them.
4. Anything that is not in your record: say you have not noticed it. Do not name other symptoms.
5. You do not know your diagnosis or your test results; never guess them.

Answer ONLY with JSON, no other text:
{"answer": "<what you say to the doctor>", "facts": ["<exact names from your record that you mentioned>"]}"""


def _lista(itens: list[ItemFicha]) -> str:
    return "; ".join(i.nome for i in itens) or "(nothing)"


def registro(ficha: Ficha) -> str:
    quem = ", ".join(x for x in (f"{ficha.idade} years old" if ficha.idade else "", ficha.sexo.lower()) if x)
    tem = [i for i in ficha.itens if i.presente and i.categoria in ("Symptom", "Finding")]
    nao = [i for i in ficha.itens if not i.presente]
    return (f"YOUR RECORD\nYou are: {quem or 'an adult'}\n"
            f"Things you HAVE: {_lista(tem)}\n"
            f"Things you DO NOT HAVE: {_lista(nao)}")


def _clausulas(texto: str) -> list[str]:
    return [c for c in re.split(r"[.;!?\n]|,\s*but\b|\bbut\b", texto) if c.strip()]


def _menciona(nome: str, clausula: str) -> bool:
    p = palavras(nome)
    return bool(p) and p <= palavras(clausula)


def _negada(clausula: str) -> bool:
    return bool(NEGACAO.search(clausula))


GENERICAS = set("""able normal well good bad left right side time day days night week weeks month months year
years today home work water food eating sleep stress care help test tests history treatment therapy medication
medications medicine drug drugs surgery operation examination exam procedure patient doctor change changes""".split())


def vocabulario(perfis: dict) -> set[str]:
    """Os nomes de todos os fatos e diagnósticos dos perfis: o que o paciente poderia inventar."""
    nomes = {p.nome for p in perfis.values()}
    for p in perfis.values():
        nomes |= {f.nome for f in p.fatos.values()}
    return {n for n in nomes if len(n) >= 4 and palavras(n) and not palavras(n) <= GENERICAS}


@dataclass
class Verificacao:
    ok: bool
    motivo: str = ""
    revelados: list = field(default_factory=list)


def verificar(resposta: str, ficha: Ficha, pergunta: str, vocab: set[str]) -> Verificacao:
    """Confere uma fala do paciente contra a ficha (ver o docstring do módulo)."""
    clausulas = _clausulas(resposta)
    nomes_ficha = [i.nome for i in ficha.itens]
    revelados = []
    for i in ficha.itens:
        if i.categoria not in ("Symptom", "Finding"):
            continue
        onde = [c for c in clausulas if _menciona(i.nome, c)]
        if not onde:
            continue
        negado = all(_negada(c) for c in onde)
        if i.presente and negado:
            return Verificacao(False, f"negou o que tem: {i.nome}")
        if not i.presente and not negado:
            return Verificacao(False, f"afirmou o que nega: {i.nome}")
        revelados.append(i)
    for i in ficha.itens:
        if i.presente and i.categoria in ("Symptom", "Finding") and _menciona(i.nome, pergunta) \
                and i not in revelados:
            return Verificacao(False, f"não confirmou o que tem: {i.nome}")
    if _menciona(ficha.dx_nome, resposta) and not _menciona(ficha.dx_nome, pergunta):
        return Verificacao(False, f"disse o diagnóstico: {ficha.dx_nome}")
    pergunta_p = palavras(pergunta)
    for nome in vocab:
        p = palavras(nome)
        if any(p <= palavras(n) for n in nomes_ficha) or p <= pergunta_p:
            continue
        for c in clausulas:
            if _menciona(nome, c) and not _negada(c):
                return Verificacao(False, f"inventou: {nome}")
    return Verificacao(True, "", revelados)


def _json(texto: str) -> dict | None:
    m = re.search(r"\{.*\}", texto, re.DOTALL)
    if not m:
        return None
    try:
        dados = json.loads(m.group(0))
    except ValueError:
        return None
    return dados if isinstance(dados.get("answer"), str) and dados["answer"].strip() else None


class AtendimentoLLM(Atendimento):
    """`Atendimento` em que as falas do paciente vêm do LLM, sempre conferidas por `verificar`."""

    def __init__(self, ficha: Ficha, provedor, vocab: set[str], temperatura: float = 0.3):
        super().__init__(ficha)
        self.provedor, self.vocab, self.temperatura = provedor, vocab, temperatura
        self.registro_llm: list[dict] = []          # cada fala: aceita, motivo, tentativas

    def _contexto(self) -> str:
        falas = self.historico[-8:]
        linhas = [("Doctor: " if q == "estudante" else "You: ") + t for q, t in falas
                  if not t.startswith("[")]
        return "\n".join(linhas)

    def falar(self, pergunta: str, amostra: int = 0) -> tuple[str | None, Verificacao, list[str]]:
        """Pede a fala ao LLM e confere. Devolve (fala aceita ou None, última verificação, falas brutas)."""
        from clinical_kg.llm.provedor import RespostaAusente
        prompt = f"{registro(self.ficha)}\n\nCONVERSATION SO FAR\n{self._contexto() or '(start)'}\n\nDoctor: {pergunta}"
        brutas, v = [], Verificacao(False, "sem resposta")
        for tentativa in range(2):
            try:
                texto = self.provedor.completar(prompt, sistema=SISTEMA, temperatura=self.temperatura if tentativa == 0
                                                else 0.7, amostra=amostra + tentativa)
            except (RespostaAusente, OSError):
                return None, Verificacao(False, "LLM indisponível"), brutas
            brutas.append(texto)
            dados = _json(texto)
            if dados is None:
                v = Verificacao(False, "resposta fora do formato")
                continue
            v = verificar(dados["answer"], self.ficha, pergunta, self.vocab)
            if v.ok:
                return dados["answer"].strip(), v, brutas
        return None, v, brutas

    def perguntar(self, pergunta: str) -> Resposta:
        fala, v, brutas = self.falar(pergunta, amostra=len(self.historico))
        self.registro_llm.append({"pergunta": pergunta, "aceita": fala is not None, "motivo": v.motivo,
                                  "tentativas": len(brutas)})
        if fala is None:
            return super().perguntar(pergunta)
        return self._registrar(pergunta, Resposta(fala, v.revelados))

    def queixa_principal(self) -> Resposta:
        pergunta = "What brings you here today?"
        fala, v, brutas = self.falar(pergunta, amostra=len(self.historico))
        self.registro_llm.append({"pergunta": pergunta, "aceita": fala is not None, "motivo": v.motivo,
                                  "tentativas": len(brutas)})
        if fala is None or not v.revelados:
            return super().queixa_principal()
        return self._registrar(pergunta, Resposta(fala, v.revelados))


# ---------------------------------------------------------------------------------------------
# avaliação da fidelidade

MODELOS_PERGUNTA = ["Have you had any {} lately?", "Do you have {}?", "What about {}? Have you noticed that?"]


def perguntas_de_teste(ficha: Ficha, perfis: dict, rng: random.Random) -> list[tuple[str, str, ItemFicha | None]]:
    """(pergunta, esperado, item): esperado é 'tem', 'nega' ou 'ausente'."""
    qs = [("What brings you here today?", "queixa", None)]
    for i in ficha.itens:
        if i.categoria == "Symptom":
            qs.append((rng.choice(MODELOS_PERGUNTA).format(i.nome), "tem" if i.presente else "nega", i))
    na_ficha = [palavras(i.nome) for i in ficha.itens]
    ausentes = []
    for outro, _ in concorrentes(perfis[ficha.dx_cui], perfis, 6):
        for f in outro.ordenados("Symptom")[:3]:
            if f.nome not in ausentes and not any(palavras(f.nome) <= n or n <= palavras(f.nome) for n in na_ficha):
                ausentes.append(f.nome)
    for nome in ausentes[:2]:
        qs.append((rng.choice(MODELOS_PERGUNTA).format(nome), "ausente",
                   ItemFicha("", nome, "Symptom", presente=False)))
    return qs


def julgar(fala: str, esperado: str, item: ItemFicha | None, ficha: Ficha) -> bool:
    """A fala respondeu certo à pergunta? (independente da verificação geral)"""
    clausulas = _clausulas(fala)
    if esperado == "queixa":
        return any(_menciona(i.nome, c) and not _negada(c) for i in ficha.queixas() for c in clausulas)
    onde = [c for c in clausulas if _menciona(item.nome, c)]
    if esperado == "tem":
        return bool(onde) and not all(_negada(c) for c in onde)
    # nega/ausente: negar explicitamente, ou dizer que não reparou sem afirmar o item
    if onde:
        return all(_negada(c) for c in onde)
    return any(_negada(c) for c in clausulas)


def cmd_avaliar(args):
    import csv

    from clinical_kg.llm.provedor import provedor_padrao
    from clinical_kg.paths import RESULTADOS_IDA_VOLTA

    from .corpus import carregar
    from .ficha import montar_ficha
    from .perfil import montar_perfis

    corpus = carregar(args.corpora.split(","))
    perfis = montar_perfis(corpus, 3)
    vocab = vocabulario(perfis)
    provedor = provedor_padrao()
    rng = random.Random(args.semente)
    escolhidos = rng.sample(sorted(perfis), min(args.n, len(perfis)))
    linhas, respostas = [], []
    for k, dx in enumerate(escolhidos):
        ficha = montar_ficha(perfis[dx], perfis, "medio", k, corpus.nomes)
        for pergunta, esperado, item in perguntas_de_teste(ficha, perfis, rng):
            at = AtendimentoLLM(ficha, provedor, vocab, temperatura=0.0)
            prompt_brutas = at.falar(pergunta, amostra=0)
            fala, v, brutas = prompt_brutas
            primeira = _json(brutas[0]) if brutas else None
            bruta_fala = primeira["answer"] if primeira else ""
            v1 = verificar(bruta_fala, ficha, pergunta, vocab) if primeira else Verificacao(False, "formato")
            final = fala if fala is not None else at.perguntar(pergunta).texto if esperado != "queixa" \
                else Atendimento(ficha).queixa_principal().texto
            linha = {"dx": ficha.dx_nome, "pergunta": pergunta, "esperado": esperado,
                     "formato_ok": primeira is not None,
                     "llm_fiel": v1.ok, "llm_responde_certo": primeira is not None and julgar(bruta_fala, esperado, item, ficha),
                     "motivo_llm": v1.motivo, "aceita_pela_regra": fala is not None,
                     "final_responde_certo": julgar(final, esperado, item, ficha)}
            linhas.append(linha)
            respostas.append({**linha, "fala_llm": bruta_fala, "fala_final": final})
        print(f"{k + 1}/{len(escolhidos)} {ficha.dx_nome}", flush=True)

    def taxa(chave, filtro=lambda l: True):
        sel = [l for l in linhas if filtro(l)]
        return sum(bool(l[chave]) for l in sel) / len(sel) if sel else float("nan"), len(sel)

    resumo = []
    for grupo, filtro in (("todas", lambda l: True), ("queixa", lambda l: l["esperado"] == "queixa"),
                          ("sintoma que tem", lambda l: l["esperado"] == "tem"),
                          ("sintoma que nega", lambda l: l["esperado"] == "nega"),
                          ("sintoma ausente da ficha", lambda l: l["esperado"] == "ausente")):
        n = taxa("formato_ok", filtro)[1]
        resumo.append({"grupo": grupo, "n": n,
                       "llm_formato_ok": round(taxa("formato_ok", filtro)[0], 3),
                       "llm_fiel_sem_regra": round(taxa("llm_fiel", filtro)[0], 3),
                       "llm_responde_certo": round(taxa("llm_responde_certo", filtro)[0], 3),
                       "aceitas_pela_regra": round(taxa("aceita_pela_regra", filtro)[0], 3),
                       "sistema_responde_certo": round(taxa("final_responde_certo", filtro)[0], 3)})
    motivos = {}
    for l in linhas:
        if l["motivo_llm"]:
            m = l["motivo_llm"].split(":")[0]
            motivos[m] = motivos.get(m, 0) + 1
    RESULTADOS_IDA_VOLTA.mkdir(parents=True, exist_ok=True)
    with open(RESULTADOS_IDA_VOLTA / "p3_conversa_fidelidade.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(resumo[0]))
        w.writeheader()
        w.writerows(resumo)
    with open(RESULTADOS_IDA_VOLTA / "p3_conversa_respostas.jsonl", "w", encoding="utf-8") as f:
        for r in respostas:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{len(escolhidos)} pacientes, {len(linhas)} perguntas (modelo {provedor.modelo})")
    print(f"{'grupo':<26}{'n':>5}{'formato':>9}{'fiel':>7}{'certo':>7}{'aceitas':>9}{'sistema':>9}")
    for r in resumo:
        print(f"{r['grupo']:<26}{r['n']:>5}{r['llm_formato_ok']:>9.3f}{r['llm_fiel_sem_regra']:>7.3f}"
              f"{r['llm_responde_certo']:>7.3f}{r['aceitas_pela_regra']:>9.3f}{r['sistema_responde_certo']:>9.3f}")
    print("falhas do LLM (antes da regra):", motivos or "nenhuma")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("avaliar", help="mede a fidelidade da conversa com o LLM")
    a.add_argument("--n", type=int, default=30, help="pacientes virtuais")
    a.add_argument("--semente", type=int, default=7)
    a.add_argument("--corpora", default="digestivo,multicare50,maccrobat")
    a.set_defaults(func=cmd_avaliar)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
