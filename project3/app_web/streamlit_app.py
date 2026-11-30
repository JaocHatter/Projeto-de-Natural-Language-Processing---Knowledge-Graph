"""Entrada do Paciente Virtual para o Streamlit Community Cloud.

No Cloud não dá para definir PYTHONPATH=src, então este arquivo põe `project3/src` no caminho e roda a
aplicação do Projeto 3. Localmente continua valendo `streamlit run src/clinical_kg/app/projeto3.py`.
Sem as variáveis CLINICAL_KG_LLM_*, o paciente responde pelas regras (não precisa de LLM nem de UMLS).
"""

import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

runpy.run_path(str(SRC / "clinical_kg" / "app" / "projeto3.py"), run_name="__main__")
