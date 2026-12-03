# VASCO - inicia o dashboard e o tunel Cloudflare se ainda nao estiverem rodando.
$ErrorActionPreference = "SilentlyContinue"

$python = "C:\Users\Ryakko\alpr\.venv\Scripts\python.exe"
$appDir = "C:\Users\Ryakko\alpr"
$cloudflared = "C:\Users\Ryakko\cloudflared\cloudflared.exe"
$tunnelConfig = "C:\Users\Ryakko\.cloudflared\config.yml"
$log = Join-Path $appDir "startup.log"

function Write-Log($msg) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Add-Content -Path $log
}

# Dashboard (uvicorn) na porta 8000
$listening = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if (-not $listening) {
    Start-Process -FilePath $python `
        -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" `
        -WorkingDirectory $appDir -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $appDir "server.out.log") `
        -RedirectStandardError (Join-Path $appDir "server.err.log")
    Write-Log "Dashboard iniciado."
} else {
    Write-Log "Dashboard ja estava rodando."
}

# Tunel Cloudflare
$tunnel = Get-Process cloudflared -ErrorAction SilentlyContinue
if (-not $tunnel) {
    Start-Process -FilePath $cloudflared `
        -ArgumentList "tunnel", "--config", $tunnelConfig, "run", "alpr-vasco" `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $appDir "tunnel.out.log") `
        -RedirectStandardError (Join-Path $appDir "tunnel.err.log")
    Write-Log "Tunel Cloudflare iniciado."
} else {
    Write-Log "Tunel Cloudflare ja estava rodando."
}
