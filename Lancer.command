#!/bin/sh
# Mac : double-clic dans le Finder (la premiere fois : clic droit > Ouvrir)
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Installe Python 3 : https://www.python.org/downloads/"; read -r _; exit 1; }
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt || { read -r _; exit 1; }
echo "L'application s'ouvre dans ton navigateur : http://localhost:8501 (ferme cette fenetre pour l'arreter)"
.venv/bin/python -m streamlit run app.py
