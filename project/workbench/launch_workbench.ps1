$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[INFO] Creating isolated uv virtual environment..." -ForegroundColor Cyan
    uv venv .venv
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
}
Write-Host "[INFO] Launching IS-RNA-Scout Native Desktop Workstation..." -ForegroundColor Green
& ".\.venv\Scripts\python.exe" "desktop_app.py"
