@echo off
rem Starts LlamaHerder on Windows without a console window. Needs Python 3.10+ with PyQt5 and psutil.
cd /d "%~dp0"
python -c "import PyQt5, psutil" 2>nul
if errorlevel 1 (
    echo LlamaHerder needs Python 3.10 or newer with PyQt5 and psutil:
    echo     python -m pip install PyQt5 psutil
    pause
    exit /b 1
)
start "" pythonw llamaherder.py %*
