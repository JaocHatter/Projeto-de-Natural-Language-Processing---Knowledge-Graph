#!/usr/bin/env bash
# Abre o Paciente Virtual localmente, com a conversa pelo LLM do Ollama (qwen2.5:7b) se ele estiver instalado.
# Uso, na raiz do repositório:  bash project3/app_web/abrir_app.sh
set -e
AQUI="$(cd "$(dirname "$0")" && pwd)"
python3 -m pip install -q -r "$AQUI/requirements.txt"

if command -v ollama >/dev/null 2>&1 && ollama run qwen2.5:7b "ok" >/dev/null 2>&1; then
    export CLINICAL_KG_LLM_URL="http://localhost:11434/v1"
    export CLINICAL_KG_LLM_MODELO="qwen2.5:7b"
else
    echo "Ollama/qwen2.5:7b indisponível: o paciente vai responder pelas regras."
fi

python3 -m streamlit run "$AQUI/streamlit_app.py"
