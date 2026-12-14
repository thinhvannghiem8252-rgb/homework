@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Creating isolated uv virtual environment...
    uv venv .venv
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "desktop_app.py"
) else (
    ".venv\Scripts\python.exe" "desktop_app.py"
)
