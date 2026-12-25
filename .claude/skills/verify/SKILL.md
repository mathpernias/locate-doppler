---
name: verify
description: Vérifie de bout en bout une modification du Localisateur Doppler (moteur, pipeline, interface). À utiliser après tout changement de code et avant de dire qu'une tâche est finie.
---

# Vérifier un changement

Préparer une fois : `python -m pip install -r requirements.txt -r requirements-dev.txt`

1. `ruff check --select E9,F .`
2. `python -m pytest -q -s` (environ 1 min, sans réseau). Le test de bout en bout affiche l'erreur de position.
3. Si `app.py` a changé : lancer `python -m streamlit run app.py --server.headless true`, ouvrir la page dans un
   navigateur, faire le parcours modifié et regarder une capture. `AppTest` ne voit pas la mise en page.
4. Si le moteur a changé : comparer l'erreur (m) et le temps avant/après sur la même machine. Pour une
   optimisation, `candidates.csv` doit rester identique ou l'écart doit être expliqué.

## Compte rendu

Donner les commandes lancées, l'erreur en mètres, le temps, et **ce qui n'a pas été testé**.
Les tests ne couvrent pas : le téléchargement adsb.lol (~4 Go par jour), yt-dlp, l'altitude Open-Meteo, ni un vrai
enregistrement. La démo est synthétique et propre : elle prouve que rien n'est cassé, pas que la détection est
meilleure sur du son réel.

Ne jamais élargir un seuil de test pour le faire passer.
