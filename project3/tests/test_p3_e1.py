"""E1: regra literal das proposições e ligação valor -> exame pela proposição."""

from clinical_kg.extraction.measurements import find_measurements, link_measurement, split_sentences
from clinical_kg.hibrido.proposicoes import _json, ligar_por_proposicao, verificar

FRASE = ("Laboratory tests showed an erythrocyte sedimentation rate of 120 mm/h, C-reactive protein of 91 mg/dl "
         "and a white blood cell count of 28,000/mm3.")


def test_regra_literal_aceita_copia_e_recusa_invencao():
    assert verificar("C-reactive protein was 91 mg/dl.", FRASE) == []
    assert verificar("White blood cell count was 28,000/mm3.", FRASE) == []
    assert verificar("C-reactive protein was 95 mg/dl.", FRASE) == ["95"]
    assert verificar("The patient had a severe infection.", FRASE) == ["severe", "infection"]


def test_json_tolera_texto_em_volta():
    assert _json('ok: {"propositions": ["a b", " ", 3]} fim') == ["a b"]
    assert _json("sem json") == []


def _ent(texto, alvo):
    i = texto.index(alvo)
    return {"start": i, "end": i + len(alvo), "surface_text": alvo, "entity_type": "Exam"}


def test_proposicao_decide_o_exame():
    texto = "Values: 91 mg/dl for C-reactive protein, erythrocyte sedimentation rate 120 mm/h."
    ents = [_ent(texto, "C-reactive protein"), _ent(texto, "erythrocyte sedimentation rate")]
    inicios = [s for s, _ in split_sentences(texto)]
    medida = next(m for m in find_measurements(texto) if "91" in texto[m["start"]:m["end"]])
    # o P1 liga ao vizinho anterior; não há entidade antes de "91", então ele procura adiante
    props = [("C-reactive protein was 91 mg/dl.", True, []), ("Erythrocyte sedimentation rate was 120 mm/h.", True, [])]
    novo = ligar_por_proposicao(medida, texto, ents, inicios, props)
    assert novo["linked_entity_surface"] == "C-reactive protein"
    # proposição descartada pela regra não decide nada
    assert ligar_por_proposicao(medida, texto, ents, inicios, [(props[0][0], False, ["x"])]) is None
    assert link_measurement(medida, ents, inicios)["linked_entity_start"] != ""
