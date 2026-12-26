# Localisateur Doppler

![Le lieu retrouvé à 50 m près, avec le vol réel de l'avion](docs/apercu-polder.png)

Dépose un enregistrement audio : l'application retrouve où il a été fait en écoutant les avions
à hélice qui passent (effet Doppler) et en les comparant aux trajets réels des avions ce jour-là.

*Exemple : « Dutch polder Gelderse Waarden » de klankbeeld (freesound.org, CC BY 4.0), lieu retrouvé avec une
heure connue à ±15 min.*

## Installation (une seule fois)

1. Installe **Python 3.11 ou plus récent** depuis https://www.python.org/downloads/
   en cochant **« Add python.exe to PATH »** pendant l'installation.
2. Décompresse ce dossier où tu veux, sur un disque avec **au moins 10 Go libres**.

## Utilisation

1. Double-clique sur **`Lancer.bat`** (Windows) ou **`Lancer.command`** (Mac ; la première fois, clic droit
   puis **Ouvrir** pour passer l'avertissement de macOS). Linux : `./lancer.sh`.
   La première fois, l'installation des composants prend quelques minutes.
2. L'application s'ouvre dans ton navigateur (http://localhost:8501).
3. Dans la barre de gauche, choisis la **zone de recherche**, le **fuseau horaire** et la **température** au sol
   ce jour-là. Zone et fuseau sont retenus pour la prochaine fois.
4. **1 · L'enregistrement** : dépose ton fichier (mp3, m4a, wav, mp4…), puis vérifie la date, l'heure et son
   incertitude.
5. **2 · Les passages d'avions** : clique sur **Chercher les passages** (moins d'une minute par heure de son). Toutes les
   courbes trouvées sont cochées : laisse-les, sauf celles qui viennent à coup sûr d'autre chose. Clique sur un passage
   pour voir sa raie de près et l'écouter, seule et amplifiée.
6. **3 · Le lieu** : clique sur **📍 Localiser**. Les trajets du jour sont téléchargés au besoin (environ 4 Go par
   jour, une seule fois). Tu obtiens les coordonnées, l'heure réelle de début, une **confiance expliquée**, la carte
   du vol des avions, et la **preuve** : la courbe entendue et celle calculée depuis le vol réel.

## Comment le lieu est trouvé

- **Toutes les courbes** (par défaut) : l'app relève même les courbes très faibles, jets compris, et cherche le lieu et
  l'heure qui en expliquent le plus à la fois. Près d'un grand aéroport, presque toute courbe trouve un avion qui lui va :
  chaque accord compte donc selon qu'il serait **surprenant par hasard**. Une courbe fausse ou mal suivie ne pèse presque
  rien, et la position finale n'utilise que les courbes expliquées.
- **Quelques passages choisis** (volet Recherche) : compare un à quatre beaux passages au vol réel de chaque avion. Un
  avion qui **tourne** laisse une courbe avec des bosses, presque unique : un seul passage peut suffire. À essayer quand
  l'enregistrement est court et donne moins de quatre courbes.
- **En ligne droite** (ancienne méthode, volet Recherche) : suppose un vol rectiligne à vitesse constante. Plus
  rapide, mais se trompe dès que l'avion tourne.

Avec « Toutes les courbes », la **confiance** dépend de l'avance du premier lieu sur le deuxième, choisi parmi des milliers :
il montre ce que donne le hasard. Mesures sur des enregistrements dont le lieu est connu, **sans aucune aide** (courbes
trouvées et choisies par l'app) :

| Enregistrement | Heure connue à | Erreur | Avance | Confiance | Avant |
|---|---|---|---|---|---|
| Montréal, 1 h 10, avions à 4 km et plus | ±30 min | 200 m avec la bonne température (370 m mesurés avant le dernier réglage, à 15 °C au lieu de 0) | 14 | élevée | 31 km |
| Polder néerlandais, 1 h | ±15 min | 117 m | 14 | élevée | 500 m |
| Oyster Bay, 1 h, zone de 1 200 × 1 500 km | ±15 min | 24 m | 6,5 | moyenne | 80 m |
| Dunes de Loon op Zand, 1 h, deux avions utiles seulement | ±15 min | **non trouvé** (48 km) | 1 | faible | |
| Montréal et polder à des heures fausses | | | 4 au plus | faible | |

Les seuils ont été choisis sur les trois premiers : attends-toi à moins bien sur d'autres. Les dunes, testées après coup,
montrent la limite : sans 4 ou 5 avions différents, le lieu ne sort pas, et l'app le dit.

Un avion qui n'émet pas sa position est localisé par triangulation, à 70 m près en moyenne : sa trajectoire est redressée
avant la comparaison, sans toucher aux vrais virages.

Avec « Quelques passages choisis », la confiance vient surtout du **test du hasard** : la même recherche est refaite à des heures où l'enregistrement
n'a pas pu avoir lieu. Si elle y trouve un accord aussi bon, le lieu proposé peut être une coïncidence et l'app
l'annonce comme une simple piste. Deux autres contrôles peuvent la baisser :

- **l'heure du fichier** : si le nom (« 16 h 55 ») confirme l'heure des métadonnées, elle est utilisée à la seconde près.
  Un lieu qui exige plus de 20 s de décalage n'est qu'une piste. Sans cette confirmation, l'app propose ±30 min : un
  fichier copié ou coupé porte souvent l'heure de la copie ;
- **les passages non utilisés** : au vrai lieu, d'autres passages s'expliquent en général aussi par un avion réel.

Mesures sur deux enregistrements dont le lieu est connu, heure à ±15 min :

| Cas | Lieu trouvé | Écart | Hasard | Confiance |
|---|---|---|---|---|
| Polder, avion qui tourne, 1 passage | à 50 m | 0,39 Hz | 1,09 Hz | élevée |
| Polder, 2 passages (P02 + P03) | à 30 m | 0,60 Hz | 1,58 Hz | élevée |
| Oyster Bay, 2 avions en ligne droite | à 80 m | 0,45 Hz | 0,59 Hz | élevée (confirmée par le bruit des autres avions) |
| Oyster Bay, 1 avion en ligne droite | faux | 0,19 Hz | 0,17 Hz | faible |
| Polder, bon avion retiré des données | faux | 1,34 Hz | 1,09 Hz | faible |

Les réglages ont été choisis sur ces deux mêmes enregistrements : attends-toi à moins bien sur d'autres.

## Depuis une vidéo en ligne

Choisis **▶️ Lien vidéo**, colle le lien (YouTube, Twitch, Vimeo, X, Facebook, archive.org, ou lien direct
vers un fichier .mp3/.mp4 : tous les sites gérés par yt-dlp) et indique le début et la fin de l'extrait (formats acceptés :
`1:02:03`, `62:03`, `3723`, `1h02m03s`, `1h30`, `90m`). Un `&t=…` dans le lien sert de début. Seule la
piste audio est téléchargée, en entier et une seule fois : c'est bien plus rapide que de ne lire que
l'extrait, et changer les bornes ne retélécharge rien. L'extrait est ensuite coupé sans perte. Pour la
rediffusion d'un direct (webcam YouTube, Twitch), l'heure de début est remplie automatiquement, à une ou deux minutes près.
Pour une vidéo ordinaire, la date de mise en ligne est seulement proposée : vérifie le vrai jour.

Si le site demande d'être connecté ou de « prouver qu'on n'est pas un robot », choisis ton navigateur dans
**Cookies du navigateur** (Firefox de préférence ; Chrome et Edge doivent être fermés). N'utilise que des vidéos
publiques (webcams, défis) ou les tiennes.

## Si la détection automatique se trompe

Les bourdonnements de machines ou les voitures peuvent créer de faux « passages ». À l'étape 2 :

- le **spectrogramme complet** montre tout l'enregistrement, une ligne par tranche d'environ 10 min (bleu : passages
  utilisés, blanc : les autres) ;
- un bon passage est une raie qui descend sur 1 à 3 min, suivie par le trait sans sauter sur une autre ;
- pour ajouter une courbe oubliée, active **Choisir la fenêtre à la main**, encadre une seule courbe (la plus basse
  s'il y a des harmoniques), puis clique sur **Ajouter la courbe de cette fenêtre** : elle rejoint le tableau.

## Bon à savoir

- Il faut idéalement **5 courbes d'avions ou plus**, même faibles : en pratique 1 à 2 h d'enregistrement, dehors.
  Un seul passage suffit si l'avion a tourné ; sinon, il ne donne que des pistes.
- **Température** : indique celle du jour au sol. Le moteur en déduit la vitesse du son le long du trajet,
  en tenant compte de l'air plus froid en altitude (−6,5 °C par km) : un avion à 5 km est entendu à travers
  un air ~16 °C plus froid, ce qui change sa vitesse apparente d'environ 3 %.
- Les traces d'un jour sont publiées par adsb.lol **le lendemain** : un enregistrement fait aujourd'hui
  ne peut être analysé que demain.
- Connaître l'heure, même à ±30 min près, réduit beaucoup les fausses pistes.
- **Rapide** : chaque jour d'archive est converti une seule fois pour toute la grande région (Amérique du
  Nord, Europe ou monde), en parallèle sur les cœurs du processeur, dans un cache compact (Parquet, ~1 Go par
  jour pour l'Amérique du Nord) rangé par heure. Une nouvelle zone ou une autre heure se lit ensuite en quelques
  secondes. La détection et l'affinage utilisent aussi plusieurs cœurs (réglage « Cœurs utilisés »).
- **Rien n'est téléchargé deux fois** : une archive déjà présente (cache `donnees_adsb/`, ou dossier indiqué
  dans « Dossier où tu as déjà des archives adsb.lol ») est réutilisée, même hors ligne. Un téléchargement
  interrompu reprend où il s'est arrêté. Les traces déjà converties sont réutilisées si elles couvrent la zone
  et la période demandées : changer l'incertitude sur l'heure ne relance pas la conversion.
- Le cache des traces se vide depuis la barre de gauche. Les analyses sont gardées dans `travaux/`.
- Utilise l'application sur tes propres enregistrements ou des défis publics.

## Vérifier sur un enregistrement dont on connaît le lieu

Après une localisation, ouvre l'onglet **Je connais le vrai lieu** et colle les vraies coordonnées. L'app donne l'erreur en km et, pour chaque passage, les avions ADS-B qui l'expliquent vus
du vrai point. Elle dit si l'erreur vient des données (avion entendu absent de l'ADS-B, fréquent en
Europe pour les petits avions), des passages choisis ou de la recherche.

## Dates couvertes

adsb.lol ne publie des archives qu'à partir de 2023. Pour une date plus ancienne, l'app prévient dès la
saisie de la date. Exporte alors les traces d'une autre source en CSV (OpenSky Network : accès chercheur
gratuit sur demande ; ADS-B Exchange : payant, échantillons gratuits le 1er de chaque mois) et indique le
fichier dans **Fichier de traces externe** (barre de gauche).

## Sources de données

- Traces des avions : adsb.lol, archives quotidiennes sur GitHub (licence ODbL).
- Altitude du sol : API d'élévation Open-Meteo (Copernicus DEM, 90 m).
- Méthode : reconstitution de la vidéo de colsto
  « I discovered a sound that leaks your exact location » (novembre 2026).

## Structure du code

| Fichier | Rôle |
|---|---|
| `app.py` | Interface (Streamlit) : dépôt du fichier, réglages, affichage des résultats |
| `pipeline.py` | Enchaînement sans interface : infos audio, téléchargement et conversion adsb.lol, détection, localisation |
| `ensemble.py` | Recherche d'ensemble : courbes faibles, surprise de chaque accord, choix du lieu (`python ensemble.py -h`) |
| `doppler_locate.py` | Moteur : spectrogramme, modèle Doppler, détection, recherche et classement des positions. Utilisable seul en ligne de commande (`python doppler_locate.py -h`) |

Rejouer la recherche par trajectoire : `python doppler_locate.py trajectoire -h`.
Tester le moteur sans données réelles : `python doppler_locate.py demo`, puis
`python doppler_locate.py auto demo_audio.wav --tracks demo_tracks.csv --start 2026-09-08T14:03:00Z --start-uncert 300`.
