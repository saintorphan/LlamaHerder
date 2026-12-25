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
rem PyQt5 5.15.12 crashes at random on Windows, even with an empty window, so another version replaces it.
python -c "import sys, psutil, PyQt5.QtWidgets; from PyQt5.QtCore import PYQT_VERSION_STR as v; sys.exit(v == '5.15.12')" 2>nul
if errorlevel 1 (
    echo Installing PyQt5 and psutil...
    python -m pip install PyQt5==5.15.11 psutil
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
start "" pythonw llamaherder.py %*
