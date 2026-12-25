# Modèle de menace

Application locale, un seul utilisateur, sur sa propre machine. Pas de compte, pas de base de données, pas de serveur.

## À protéger
- **Les enregistrements et les positions trouvées** (souvent un domicile) : ils ne quittent pas la machine, sauf les
  coordonnées des hypothèses, envoyées à Open-Meteo pour l'altitude (`--no-auto-elev` l'évite en ligne de commande).
- **Les cookies du navigateur** transmis à yt-dlp : jamais copiés, journalisés, affichés ni commités.

## Entrées non fiables
Fichier audio, lien vidéo et ses métadonnées, archives adsb.lol, CSV externe, noms de fichiers.
- `subprocess` avec une liste d'arguments, jamais `shell=True`.
- Lire les archives en flux ; ne pas utiliser `extractall`. Ni `pickle` ni `eval` sur des données reçues.
- Les noms venant de l'extérieur sont assainis avant de servir de chemin (voir `new_job`).
- La vérification TLS reste active, y compris lors des nouveaux essais de `http_open`.

## Hors périmètre
Choisir un fichier local par son chemin est une fonction, pas une faille : l'utilisateur est chez lui.
Cela suppose que l'app n'est **pas exposée au réseau**. Or `.streamlit/config.toml` ne fixe pas `server.address` :
Streamlit écoute alors sur toutes les interfaces. Ajouter `address = "localhost"` ferme cet accès.
