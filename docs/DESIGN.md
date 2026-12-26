# Principes de conception

- **Trois couches** : moteur (`doppler_locate.py` et `ensemble.py`, utilisables seuls), enchaînement (`pipeline.py`), interface (`app.py`).
- **L'écran suit l'ordre du travail** : fichier, passages, position. Les réglages restent dans la barre latérale,
  avec des valeurs par défaut qui conviennent au cas courant.
- **Toute attente longue montre sa progression** ; un téléchargement interrompu reprend.
- **Montrer la preuve** : spectrogramme, courbe ajustée, trajectoires et visée, pas seulement des coordonnées.
- **Un seuil se justifie** par une mesure ou un commentaire, pas par un seul enregistrement qui passe.
- **Performance** : mesurer d'abord, garder le résultat identique, puis comparer sur la démo.
- **La confiance se mesure** : le résultat est comparé à ce que la même recherche trouve à des heures impossibles.
  Un petit écart ou une grande marge ne suffisent pas (0,52 Hz et 0,58 Hz de marge obtenus sans le bon avion).
  Le hasard ne suffit pas non plus : à Montréal, un faux lieu (0,68 Hz) passait pour « élevé », car la vraie heure
  était hors de l'incertitude. L'heure du fichier et les passages non utilisés servent de contrôles indépendants.
- **Beaucoup de courbes faibles valent mieux que deux belles** : on ne demande pas à chaque courbe d'être juste, on pèse
  chaque accord par sa probabilité d'arriver par hasard, d'abord en général, puis au lieu même (la courbe glissée à
  d'autres moments). Compter simplement les accords place le polder près d'Amsterdam, où passent le plus d'avions.
- **L'heure des métadonnées se vérifie** : un fichier réenregistré ou coupé porte l'heure de la copie (26 min d'écart
  à Montréal). Elle n'est tenue pour exacte que si le nom du fichier la confirme ; sinon ±30 min.
