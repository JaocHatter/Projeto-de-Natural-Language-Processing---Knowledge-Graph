# Como executar o Paciente Virtual

Há dois jeitos de usar a aplicação do Projeto 3:

| | Online | Local |
|---|---|---|
| Instalar algo | Nada | Git, Python e (opcional) Ollama |
| Ficha, anamnese, exames, diagnóstico, feedback e subgrafo | Sim | Sim |
| Respostas do paciente | **Por regras** (frases montadas a partir da ficha): na nuvem não há GPU nem LLM | **Conversa natural pelo LLM qwen2.5:7b**, o mesmo avaliado nos slides, conferida pela ficha |
| Tempo até abrir | Alguns segundos (mais se estiver hibernando) | ~10 min na primeira vez (download do modelo) |

## 1. Online (sem instalar nada)

Abra o link: **<https://paciente-virtual-p3.streamlit.app/>**

* Se aparecer uma tela dizendo que a aplicação está dormindo, clique no botão para acordá-la. Ela hiberna depois de
  12 horas sem visitas.
* **Na nuvem não há GPU nem LLM:** o paciente responde pelas regras (frases montadas a partir da ficha), e a opção
  "Conversa natural com o LLM" não aparece. Todo o resto funciona igual à versão local. Para ver a conversa
  natural, rode localmente (seção 2).

## 2. Local (com o mesmo LLM avaliado)

### 2.1 Pré-requisitos (uma vez só)

1. **Git:** <https://git-scm.com/downloads>.
2. **Python 3.11 ou mais novo:** <https://www.python.org/downloads/>. No Windows, marque
   **"Add python.exe to PATH"** na primeira tela do instalador.
3. **Ollama** (só para a conversa pelo LLM): <https://ollama.com/download>. Depois de instalar, abra um terminal e
   baixe o modelo (≈5 GB):
   ```bash
   ollama pull qwen2.5:7b
   ```
   Com uma GPU de 8 GB a resposta sai em poucos segundos; só com CPU também funciona, mas cada resposta pode
   levar de 20 a 60 segundos. Sem o Ollama, a aplicação abre igual e o paciente responde pelas regras.

Não é preciso o gazetteer UMLS nem chave de API: a aplicação lê os dados já processados que estão no repositório
(`project3/data/processed/app/`, ~16 MB).

### 2.2 Baixar o repositório

```bash
git clone https://github.com/JaocHatter/projeto-de-natural-language-processing---knowledge-graph.git
cd projeto-de-natural-language-processing---knowledge-graph
```

O Projeto 3 está na branch `main`. Se ela ainda não tiver a pasta `project3/app_web/`, use a branch do projeto:
`git checkout feat/projeto3-llm`.

### 2.3 Abrir a aplicação

Com o Ollama aberto (no Windows ele fica no canto da barra de tarefas), rode na pasta do repositório:

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File project3/app_web/abrir_app.ps1
```

**Linux / macOS:**
```bash
bash project3/app_web/abrir_app.sh
```

O script instala as duas dependências da aplicação (`streamlit` e `pandas`), aquece o modelo e abre o navegador
em <http://localhost:8501>. Para fechar, `Ctrl+C` no terminal.

### 2.4 Usar

1. Escolha um diagnóstico (ou sorteie) e a dificuldade, e comece o atendimento.
2. Na barra lateral, marque **"Conversa natural com o LLM (conferida pela ficha)"**.
3. Escreva ao paciente **em inglês** no campo "Converse com o paciente" (ex.: *"What brings you here today?"*,
   *"Do you have any abdominal pain?"*). Cada resposta do LLM é conferida pela ficha antes de aparecer; se for
   reprovada, o paciente responde pela regra.
4. Peça exames, proponha o diagnóstico e veja o feedback com o diferencial e o subgrafo.

### 2.5 Sem os scripts

```bash
pip install -r project3/app_web/requirements.txt
# para ligar o LLM (opcional):
#   Windows:     $env:CLINICAL_KG_LLM_URL="http://localhost:11434/v1"; $env:CLINICAL_KG_LLM_MODELO="qwen2.5:7b"
#   Linux/macOS: export CLINICAL_KG_LLM_URL=http://localhost:11434/v1 CLINICAL_KG_LLM_MODELO=qwen2.5:7b
python -m streamlit run project3/app_web/streamlit_app.py
```

### 2.6 Se algo der errado

| Problema | Solução |
|---|---|
| `python` não é reconhecido | Reinstale o Python marcando "Add python.exe to PATH", ou use `py` no lugar de `python`. |
| `streamlit` não é reconhecido | Use `python -m streamlit run ...` (os scripts já fazem isso). |
| O PowerShell bloqueia o script | Use exatamente o comando com `-ExecutionPolicy Bypass` acima. |
| A caixa "Conversa natural com o LLM" não aparece | O Ollama não estava aberto quando o script rodou: abra o Ollama e rode o script de novo. |
| `model "qwen2.5:7b" not found` | Rode `ollama pull qwen2.5:7b`. |
| A primeira resposta demora | É o modelo carregando na memória; as seguintes são rápidas. |
| `Port 8501 is already in use` | Já há uma aplicação aberta: feche-a, ou acrescente `--server.port 8502` ao comando. |
