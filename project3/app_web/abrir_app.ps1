# Abre o Paciente Virtual localmente, com a conversa pelo LLM do Ollama (qwen2.5:7b) se ele estiver aberto.
# Uso, na raiz do repositório:  powershell -ExecutionPolicy Bypass -File project3/app_web/abrir_app.ps1

$Aqui = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONUTF8 = "1"
$env:CLINICAL_KG_LLM_URL    = "http://localhost:11434/v1"
$env:CLINICAL_KG_LLM_MODELO = "qwen2.5:7b"

python -m pip install -q -r (Join-Path $Aqui "requirements.txt")

# aquece o modelo para a primeira resposta não demorar; sem Ollama, segue sem LLM
$ok = $false
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    try { ollama run qwen2.5:7b "ok" | Out-Null; $ok = ($LASTEXITCODE -eq 0) } catch { $ok = $false }
}
if (-not $ok) {
    Write-Host "Ollama/qwen2.5:7b indisponível (está aberto? rodou 'ollama pull qwen2.5:7b'?): o paciente vai responder pelas regras." -ForegroundColor Yellow
    Remove-Item Env:CLINICAL_KG_LLM_URL -ErrorAction SilentlyContinue
}

python -m streamlit run (Join-Path $Aqui "streamlit_app.py")
