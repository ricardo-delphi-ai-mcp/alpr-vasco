$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Criando ambiente Python 3.12..." -ForegroundColor Cyan
    uv venv .venv --python 3.12
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
}

Write-Host ""
Write-Host "  PlacaAI  ->  http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "  Ctrl+C para parar" -ForegroundColor DarkGray
Write-Host ""

Start-Job { Start-Sleep -Seconds 3; Start-Process "http://127.0.0.1:8000" } | Out-Null

.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
