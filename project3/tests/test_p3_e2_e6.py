"""E2 (menções do LLM ancoradas) e E6 (conversa do paciente conferida pela ficha), sem rede."""

import json

from clinical_kg.hibrido.entidades_llm import AncoraCaracteres, mencoes_llm, sentencas, uniao
from clinical_kg.llm.cache import CacheLLM
from clinical_kg.llm.provedor import ProvedorFalso
from clinical_kg.paciente.conversa import AtendimentoLLM, verificar
from clinical_kg.paciente.ficha import Ficha, ItemFicha


def _ficha():
    itens = [ItemFicha("C1", "abdominal pain", "Symptom"), ItemFicha("C2", "vomiting", "Symptom"),
             ItemFicha("C3", "fever", "Symptom", presente=False)]
    return Ficha("CDX", "acute appendicitis", "30", "Male", "medio", 0, itens, ["PMC1"])


VOCAB = {"abdominal pain", "vomiting", "fever", "jaundice", "acute appendicitis", "headache"}


def test_verificar_aceita_resposta_fiel():
    v = verificar("Yes, the abdominal pain started yesterday.", _ficha(), "Do you have abdominal pain?", VOCAB)
    assert v.ok and [i.nome for i in v.revelados] == ["abdominal pain"]


def test_verificar_recusa_invencao_polaridade_e_diagnostico():
    f = _ficha()
    assert verificar("Yes, and I also have jaundice.", f, "Anything else?", VOCAB).motivo.startswith("inventou")
    assert verificar("Yes, I have a fever.", f, "Do you have fever?", VOCAB).motivo.startswith("afirmou")
    assert verificar("No, no vomiting.", f, "Any vomiting?", VOCAB).motivo.startswith("negou")
    assert verificar("I haven't noticed that.", f, "Any vomiting?", VOCAB).motivo.startswith("não confirmou")
    assert verificar("I think it is acute appendicitis.", f, "What do you think?", VOCAB).motivo.startswith("disse")
    assert verificar("No, I haven't had any headache.", f, "Headache?", VOCAB).ok


def test_atendimento_llm_cai_na_regra_quando_o_llm_inventa(tmp_path):
    respostas = iter([json.dumps({"answer": "Yes, and jaundice too.", "facts": []}),
                      json.dumps({"answer": "Also a headache.", "facts": []})])
    p = ProvedorFalso(lambda s, pr, t: next(respostas), cache=CacheLLM(tmp_path / "c.jsonl"))
    at = AtendimentoLLM(_ficha(), p, VOCAB)
    r = at.perguntar("Do you have vomiting?")
    assert r.texto == "Yes, I have vomiting." and at.registro_llm[0]["aceita"] is False


def test_atendimento_llm_usa_a_fala_aprovada(tmp_path):
    fala = "Yes doctor, I've been vomiting since this morning, it's awful."
    p = ProvedorFalso(lambda s, pr, t: json.dumps({"answer": fala, "facts": ["vomiting"]}),
                      cache=CacheLLM(tmp_path / "c.jsonl"))
    at = AtendimentoLLM(_ficha(), p, VOCAB)
    assert at.perguntar("Any vomiting?").texto == fala
    assert "C2" in at.revelados


class _Doc:
    pmid = "1"
    texto = "The patient had severe abdominal pain. CT scan showed appendicitis."


def test_mencoes_llm_exige_trecho_literal(tmp_path):
    def responder(s, prompt, t):
        if "abdominal" in prompt:
            return json.dumps({"entities": [{"text": "abdominal pain", "type": "Symptom"},
                                            {"text": "belly ache", "type": "Symptom"}]})
        return json.dumps({"entities": [{"text": "CT scan", "type": "Exam"}]})
    p = ProvedorFalso(responder, cache=CacheLLM(tmp_path / "c.jsonl"))
    mencoes, conta = mencoes_llm(_Doc(), p)
    assert [m["texto"] for m in mencoes] == ["abdominal pain", "CT scan"]
    assert conta["descartadas_regra_literal"] == 1
    assert _Doc.texto[mencoes[1]["start"]:mencoes[1]["end"]] == "CT scan"
    assert len(sentencas(_Doc.texto)) == 2


def test_ancora_por_caracteres_e_uniao():
    a = AncoraCaracteres(["abdominal pain", "aspirin"])
    (k, s), = a.vizinhos(["abdominal pains"])
    assert k == 0 and s > 0.8
    gaz = [{"start": 0, "end": 5, "entity_type": "Symptom"}]
    assert len(uniao(gaz, [{"start": 2, "end": 6}, {"start": 10, "end": 12}])) == 2
