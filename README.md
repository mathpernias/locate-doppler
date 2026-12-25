# Localisateur Doppler

![Aperçu du résultat sur l'enregistrement d'Oyster Bay](docs/apercu-oyster-bay.png)

Dépose un enregistrement audio : l'application retrouve où il a été fait en écoutant les avions
à hélice qui passent (effet Doppler) et en les comparant aux traces ADS-B publiques du jour.

## Installation (une seule fois)

1. Installe **Python 3.11 ou plus récent** depuis https://www.python.org/downloads/
   en cochant **« Add python.exe to PATH »** pendant l'installation.
2. Décompresse ce dossier où tu veux, sur un disque avec **au moins 10 Go libres**.

## Utilisation

1. Double-clique sur **`Lancer.bat`** (Windows) ou **`Lancer.command`** (Mac ; la première fois, clic droit
   puis **Ouvrir** pour passer l'avertissement de macOS). Linux : `./lancer.sh`.
   La première fois, l'installation des composants prend quelques minutes.
2. L'application s'ouvre dans ton navigateur (http://localhost:8501).
3. Dans la barre de gauche, choisis la **zone de recherche** et le **fuseau horaire**.
4. **Dépose ton fichier** (mp3, m4a, wav, mp4…).
   - Si le fichier contient l'heure d'enregistrement (iPhone, etc.), l'analyse démarre toute seule.
   - Sinon, indique la date (et l'heure si tu la connais), puis clique sur **Lancer l'analyse complète**.
5. L'application détecte les passages d'avions dans l'audio, puis télécharge et convertit les traces
   adsb.lol du jour (environ 4 Go par jour, gardées en cache).
6. **Elle s'arrête pour que tu vérifies les passages** : elle propose les plus crédibles (vitesse d'avion,
   distance d'au moins 300 m, vraie courbe en S) et marque les autres avec la raison du doute. Contrôle-les
   avec le zoom, ajoute les vraies courbes à la main si besoin, puis clique sur **📍 Localiser**.
7. Résultat : coordonnées, heure de début, niveau de confiance, lien Google Maps, et une **carte des
   trajectoires ADS-B** des avions utilisés (position au plus près, ligne de visée, vitesse, altitude).

Dans la section des passages, **🔊 Écouter un passage** fait entendre l'extrait original et une version où
seule la raie de l'avion (et ses harmoniques) est gardée en suivant la courbe Doppler, puis amplifiée.
La fenêtre de zoom s'écoute aussi (5 min maximum).
   Un même avion n'est jamais utilisé pour deux passages (sauf option dans la barre de gauche).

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

Les bourdonnements de machines ou les voitures peuvent créer de faux « passages ».
Dans la section **2. Passages d'avions** :

- la **vue d'ensemble** montre tout l'enregistrement, une ligne par tranche de 10 min. Les passages
  détectés sont surlignés (bleu : utilisés, gris : non utilisés) ;
- repère les vraies courbes en S qui descendent sur 1 à 3 minutes ;
- avec le **zoom** (curseurs de temps et de fréquences, ou « Aller au passage »), encadre une seule courbe,
  la plus basse s'il y a des harmoniques, puis clique sur **Ajouter la courbe de cette fenêtre comme passage** ;
- garde au moins 2 passages d'avions volant dans des directions différentes, puis clique sur
  **📍 Localiser**.

## Bon à savoir

- Il faut idéalement **2 passages d'avions à hélice** bien audibles : en pratique 1 à 2 h d'enregistrement.
  Un seul passage donne une liste de lieux possibles, et seulement si l'heure est connue à quelques minutes près.
- **Température** : indique celle du jour au sol. Le moteur en déduit la vitesse du son le long du trajet,
  en tenant compte de l'air plus froid en altitude (−6,5 °C par km) : un avion à 5 km est entendu à travers
  un air ~16 °C plus froid, ce qui change sa vitesse apparente d'environ 3 %.
- **Vitesse possible** (tableau des passages) : plage de vitesses pour lesquelles la courbe colle encore.
  Une courbe courte ou bruitée laisse une plage large (⚠) : la localisation teste alors chaque avion à sa vraie
  vitesse ADS-B, avec la distance qui lui correspond, mais un tel passage départage mal les lieux.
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

Après une localisation, active **🎯 Vérifier une position connue** sous le résultat et colle les vraies
coordonnées. L'app donne l'erreur en km et, pour chaque passage, les avions ADS-B qui l'expliquent vus
du vrai point. Elle dit si l'erreur vient des données (avion entendu absent de l'ADS-B, fréquent en
Europe pour les petits avions), des passages choisis ou de la recherche, et quoi changer : cocher
« Autoriser le même avion » (avion qui fait des allers-retours) ou passer les **tolérances** en « larges »
(courbe dont la vitesse a été mal mesurée).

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
| `doppler_locate.py` | Moteur : spectrogramme, modèle Doppler, détection, recherche et classement des positions. Utilisable seul en ligne de commande (`python doppler_locate.py -h`) |

Tester le moteur sans données réelles : `python doppler_locate.py demo`, puis
`python doppler_locate.py auto demo_audio.wav --tracks demo_tracks.csv --start 2026-09-08T14:03:00Z --start-uncert 300`.
