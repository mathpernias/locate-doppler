@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=python
python --version >nul 2>nul || set PY=py
%PY% --version >nul 2>nul || (
  echo Python est introuvable. Installe-le depuis https://www.python.org/downloads/
  echo en cochant "Add python.exe to PATH", puis relance ce fichier.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Premiere utilisation : installation des composants, quelques minutes...
  %PY% -m venv .venv || (pause & exit /b 1)
)
".venv\Scripts\python.exe" -m pip install -q --upgrade pip
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt || (pause & exit /b 1)
echo.
echo L'application s'ouvre dans ton navigateur : http://localhost:8501
echo Ferme cette fenetre pour l'arreter.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
