"""Bout en bout : audio + traces synthétiques -> position. La vérité terrain vient de `cmd_demo`."""
import csv
import datetime as dt
import math
import os
import subprocess
import sys

import numpy as np

import doppler_locate as D

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VRAI_LAT, VRAI_LON = 45.4000, -72.7000
VRAI_DEBUT = dt.datetime(2026, 9, 8, 14, 0, tzinfo=dt.timezone.utc)
ERREUR_MAX_M = 100       # obtenu : ~15 m
ERREUR_MAX_S = 2


def lancer(dossier, *args):
    r = subprocess.run([sys.executable, os.path.join(RACINE, "doppler_locate.py"), *args], cwd=dossier,
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def test_retrouve_la_position_cachee(tmp_path):
    lancer(tmp_path, "demo")
    # heure donnée volontairement fausse de 3 min ; --no-auto-elev : aucun accès réseau
    lancer(tmp_path, "auto", "demo_audio.wav", "--tracks", "demo_tracks.csv", "--start", "2026-09-08T14:03:00Z",
           "--start-uncert", "300", "--no-auto-elev")
    with open(tmp_path / "candidates.csv", encoding="utf-8") as fh:
        top = next(csv.DictReader(fh))
    x, y = D.to_enu(float(top["lat"]), float(top["lon"]), VRAI_LAT, VRAI_LON)
    erreur_m = math.hypot(x, y)
    erreur_s = abs((dt.datetime.fromisoformat(top["start_utc"]) - VRAI_DEBUT).total_seconds())
    print(f"erreur : {erreur_m:.0f} m, {erreur_s:.1f} s ; avions : {top['aircraft']}")
    assert erreur_m < ERREUR_MAX_M
    assert erreur_s <= ERREUR_MAX_S
    assert "CGPCA" in top["aircraft"] and "CFKAB" in top["aircraft"]   # les vrais avions, pas des leurres


def test_ajustement_retrouve_les_parametres():
    c = D.speed_of_sound(15)
    t = np.arange(0, 300, 0.5)
    vrai = (98.0, 100.0, 2000.0, 150.0)
    f = D.doppler_model(t, *vrai, c) + np.random.default_rng(0).normal(0, 0.2, len(t))
    p, rms = D.fit_pass(t, f, c)
    assert np.allclose(p, vrai, rtol=0.03)
    assert rms < 0.3


def test_vitesse_du_son():
    """Valeur physique absolue : la démo utilise la même fonction que le moteur, elle ne verrait pas l'erreur."""
    assert abs(D.speed_of_sound(0) - 331.3) < 0.5
    assert abs(D.speed_of_sound(15) - 340.3) < 0.5
