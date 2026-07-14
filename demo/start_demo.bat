@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

title Oncura Demo
echo.
echo  Oncura Demo (browser)
echo  =====================
echo  Research only - not for clinical use.
echo.

set "PY="
where py >nul 2>&1 && set "PY=py -3"
if not defined PY where python >nul 2>&1 && set "PY=python"

if not defined PY (
    echo  Python 3.8+ is not installed or not on PATH.
    echo  Install from https://www.python.org/downloads/
    start "" "https://www.python.org/downloads/"
    pause
    exit /b 1
)

if not exist "models\multimodal_real_tcga_random_forest.pkl" (
    echo  Missing model files. Clone the full repo (demo/models/).
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo  Creating local environment (first run only)...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo  Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo  Installing dependencies (first run may take a minute)...
.venv\Scripts\python.exe -m pip install -q --upgrade pip
.venv\Scripts\python.exe -m pip install -q -r requirements_streamlit.txt
if errorlevel 1 (
    echo  pip install failed.
    pause
    exit /b 1
)

echo.
echo  Open in your browser: http://localhost:8501
echo  Press Ctrl+C in this window to stop.
echo.

.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8501 --server.address localhost
pause
