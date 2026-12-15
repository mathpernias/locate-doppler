#!/bin/sh
# Mac / Linux : ./lancer.sh
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Installe Python 3 : https://www.python.org/downloads/"; exit 1; }
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -m streamlit run app.py
