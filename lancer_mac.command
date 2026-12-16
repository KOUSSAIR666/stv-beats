#!/bin/bash
# STV-BEATS — installation (1re fois) puis lancement de l'interface. Double-clic ou : bash lancer_mac.command
cd "$(dirname "$0")" || exit 1
if [ ! -f .venv/.installe ]; then
  echo "[1/3] Création de l'environnement virtuel .venv"
  [ -d .venv ] || python3 -m venv .venv || { echo "Python 3.10+ requis : https://www.python.org/downloads/"; exit 1; }
  source .venv/bin/activate
  echo "[2/3] Installation des dépendances (quelques minutes, une seule fois)"
  python -m pip install --upgrade pip
  pip install -r requirements.txt || exit 1
  echo "[3/3] Modèle spaCy anglais"
  python -m spacy download en_core_web_sm
  touch .venv/.installe
else
  source .venv/bin/activate
fi
(sleep 6; open http://localhost:8501) &
streamlit run app.py
