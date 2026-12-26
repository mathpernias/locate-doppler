# Localisateur Doppler

Le README décrit l'usage et la structure du code. Avant de changer le comportement, lire selon le sujet :
`docs/PRODUCT.md`, `docs/DESIGN.md`, `docs/SECURITY.md`.

- Après chaque changement, suivre le skill `verify`.
- `doppler_locate.py` n'importe ni `ensemble.py`, ni `pipeline.py`, ni `app.py` ; `ensemble.py` n'importe que
  `doppler_locate.py` ; `pipeline.py` n'importe pas Streamlit.
- Interface, messages et documentation en français. Respecter le style du fichier modifié.
- Garder Windows, macOS et Linux : `spawn` pour les processus, `os.path` pour les chemins.
- Ne pas lancer de téléchargement adsb.lol (~4 Go par jour) sans demander.
- Ne jamais commiter `donnees_adsb/`, `travaux/`, `reglages.json`, un enregistrement ou un fichier de cookies.
