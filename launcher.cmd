@echo off
rem Starts LlamaHerder on Windows without a console window. Installs PyQt5 and psutil the first time.
cd /d "%~dp0"
python -c "import sys; sys.exit(sys.version_info < (3, 10))" 2>nul
if errorlevel 1 (
    echo LlamaHerder needs Python 3.10 or newer: https://www.python.org/downloads/
    echo Tick "Add python.exe to PATH" in its installer, then start this again.
    pause
    exit /b 1
)
python -c "import PyQt5.QtWidgets, psutil" 2>nul
if errorlevel 1 (
    echo Installing PyQt5 and psutil...
    python -m pip install PyQt5 psutil
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
start "" pythonw llamaherder.py %*
