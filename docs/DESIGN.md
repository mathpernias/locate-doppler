# Principes de conception

- **Trois couches** : moteur (`doppler_locate.py`, utilisable seul), enchaînement (`pipeline.py`), interface (`app.py`).
- **L'écran suit l'ordre du travail** : fichier, passages, position. Les réglages restent dans la barre latérale,
  avec des valeurs par défaut qui conviennent au cas courant.
- **Toute attente longue montre sa progression** ; un téléchargement interrompu reprend.
- **Montrer la preuve** : spectrogramme, courbe ajustée, trajectoires et visée, pas seulement des coordonnées.
- **Un seuil se justifie** par une mesure ou un commentaire, pas par un seul enregistrement qui passe.
- **Performance** : mesurer d'abord, garder le résultat identique, puis comparer sur la démo.
