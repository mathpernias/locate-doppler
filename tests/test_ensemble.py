"""Recherche d'ensemble : courbes faibles, courbes fausses, choix du lieu (données synthétiques, sans réseau)."""
import datetime as dt

import numpy as np
import pandas as pd

import doppler_locate as D
import ensemble as E
import pipeline as P
from test_trajectoire import LAT, LON, T0, _csv_avion, _passage, _raie


def _spectre(courbes, duree=600, bruit=2.5, seed=0):
    """Spectrogramme blanchi (1 s, 0,5 Hz) : bruit et raies fines d'amplitude donnée en dB."""
    f, t = np.arange(0, 700, 0.5), np.arange(duree) + 0.5
    Z = np.random.default_rng(seed).normal(0, bruit, (len(t), len(f))).astype(np.float32)
    for a, b, f0, f1, amp in courbes:
        m = (t >= a) & (t < b)
        Z[m] += amp * np.exp(-((f[None] - np.interp(t[m], [a, b], [f0, f1])[:, None]) / 0.7) ** 2)
    return t, f, Z


def test_courbe_faible_trouvee_et_bourdon_ignore():
    """Une raie de 5 dB dans un bruit de 2,5 dB est trouvée ; un ronflement fixe trois fois plus fort ne l'est pas."""
    r = E.weak_curves(_spectre([(200, 290, 120, 85, 5.0), (0, 600, 150, 150, 15.0)]))
    assert len(r) == 1
    t, f, _ = r[0]
    assert t[0] < 215 and t[-1] > 275
    assert np.abs(f - np.interp(t, [200, 290], [120, 85])).mean() < 1.5


def test_bruit_seul_sans_courbe():
    assert E.weak_curves(_spectre([], seed=3)) == []


def test_harmoniques_comptees_une_fois():
    t = np.arange(100.0, 160.0)
    f = np.linspace(110, 85, 60)
    w = E.source_weights([(t, f), (t, 2 * f), (t + 200, f), (t, np.linspace(90, 86, 60))])
    assert w.tolist() == [0.5, 0.5, 1.0, 1.0]


def test_lieu_malgre_des_courbes_fausses(tmp_path):
    """Six avions réels entendus et trois courbes sans avion, heure à ±5 min : le lieu sort premier et la position finale
    n'est pas tirée par les fausses."""
    noms = ["aaaaa%d" % k for k in range(6)]
    vols = [_csv_avion(n, 25 + 55 * k, 3500 * np.cos(2 * k), 3500 * np.sin(2 * k), [], v=70 + 12 * k, alt=800 + 250 * k,
                       debut=-900.0 + 260 * k, n=2600) for k, n in enumerate(noms)]
    # _csv_avion place l'avion au plus près à t = 300 s : on décale chaque vol pour étaler les passages
    for k, v in enumerate(vols):
        v["time"] += 170 * k
    bruit = [_csv_avion(f"bbbbb{k}", 47 * k, 9000 * np.cos(k), 9000 * np.sin(k), [], n=3600) for k in range(6)]
    csv = tmp_path / "avions.csv"
    pd.concat([*vols, *bruit]).to_csv(csv, index=False)
    pistes = {p.icao: p for p in D.load_tracks(str(csv))}
    fichiers = []
    for k, n in enumerate(noms):
        t = np.arange(260.0, 345.0) + 170 * k
        fichiers.append(_passage(tmp_path / f"courbe_{k + 1:02d}.json", t, _raie(pistes[n], t, 80.0 + 9 * k, seed=k)))
    for k, (a, f0, f1) in enumerate(((150, 140, 95), (640, 100, 88), (1000, 170, 110)), 7):
        t = np.arange(a, a + 60.0)
        fichiers.append(_passage(tmp_path / f"courbe_{k:02d}.json", t, np.linspace(f0, f1, 60) + 4 * np.sin(t / 9)))
    debut = dt.datetime.fromtimestamp(T0 + 100, dt.timezone.utc).isoformat()
    res, png = P.locate_ensemble(fichiers, str(csv), debut, 300, str(tmp_path), box=(51.3, 4.6, 52.1, 5.8), auto_elev=False)
    top = res.iloc[0]
    erreur = float(np.hypot(*D.to_enu(top.lat, top.lon, LAT, LON)))
    print(f"\nerreur : {erreur:.0f} m, {top.expliquees}/{top.courbes} courbes, avance "
          f"{top.score - P.distinct_places(res)[1].score:.1f}")
    assert erreur < 150
    assert top.expliquees >= 5
    assert abs((pd.Timestamp(top.start_utc) - pd.Timestamp(T0, unit="s", tz="UTC")).total_seconds()) < 3


def _piste(x, y, t):
    la, lo = D.from_enu(x, y, LAT, LON)
    return D.Track("aaaaaa", pd.DataFrame(dict(t=T0 + t, lat=la, lon=lo, alt=500.0, gs=np.nan, trk=np.nan)))


def test_trace_triangulee_redressee():
    """Positions par triangulation (70 m de bruit, un point toutes les 8 s) : l'erreur baisse, virage compris."""
    t = np.arange(0.0, 600.0, 8.0)
    cap = np.radians(np.interp(t, [250, 350], [40, 130]))
    x, y = np.cumsum(62 * 8 * np.sin(cap)), np.cumsum(62 * 8 * np.cos(cap))
    b = np.random.default_rng(0).normal(0, 55, (2, len(t)))
    p = _piste(x + b[0], y + b[1], t)
    assert E.straighten(p)
    u, v = D.to_enu(p.lat, p.lon, LAT, LON)
    m = slice(4, -4)
    avant, apres = np.hypot(*b)[m], np.hypot(u - x, v - y)[m]
    assert np.median(apres) < 0.65 * np.median(avant)
    assert apres.max() < avant.max()
    def erreur_vitesse(a, b):                                   # c'est elle qui fausse la courbe Doppler
        return np.median(np.hypot(np.gradient(a, t) - np.gradient(x, t), np.gradient(b, t) - np.gradient(y, t))[m])
    assert erreur_vitesse(u, v) < 0.5 * erreur_vitesse(x + b[0], y + b[1])


def test_trace_gps_intacte():
    """Une trace précise ne doit pas changer d'un mètre, même dans un virage serré (3° par seconde)."""
    t = np.arange(0.0, 400.0, 4.0)
    cap = np.radians(np.interp(t, [150, 210], [0, 180]))
    x, y = np.cumsum(60 * 4 * np.sin(cap)), np.cumsum(60 * 4 * np.cos(cap))
    b = np.random.default_rng(0).normal(0, 5, (2, len(t)))
    p = _piste(x + b[0], y + b[1], t)
    avant = p.lat.copy()
    assert not E.straighten(p)
    assert (p.lat == avant).all()


def test_avion_ecole_en_virage_intact():
    """Trace GPS peu dense (un point toutes les 10 s) d'un avion qui enchaîne les virages : ce n'est pas du bruit."""
    t = np.arange(0.0, 900.0, 10.0)
    cap = np.radians(np.cumsum(np.where((t // 120) % 2 == 0, 18.0, -12.0)))
    x, y = np.cumsum(50 * 10 * np.sin(cap)), np.cumsum(50 * 10 * np.cos(cap))
    p = _piste(x, y, t)
    avant = p.lat.copy()
    assert not E.straighten(p)
    assert (p.lat == avant).all()


def _lieux(*lignes):
    return pd.DataFrame([dict(rank_score=-s, residual_hz=0.6, lat=la, lon=5.0, score=s, expliquees=n, courbes=10,
                              start_utc="2026-12-16T21:29:06+00:00") for s, la, n in lignes])


def test_confiance_ensemble():
    """Avances mesurées : 15 et 14 (Montréal, polder), 6,5 (Oyster Bay), 4 au plus par hasard."""
    assert P.confidence(_lieux((58.5, 45.5, 10), (43.6, 46.0, 5)), method="ensemble")[0] == "élevée"
    assert P.confidence(_lieux((60.3, 40.9, 6), (53.8, 40.3, 4)), method="ensemble")[0] == "moyenne"
    assert P.confidence(_lieux((41.5, 45.3, 5), (37.5, 45.5, 7)), method="ensemble")[0] == "faible"
    assert P.confidence(_lieux((45.0, 51.3, 10)), method="ensemble")[0] == "faible"
    # une horloge fiable qui contredit le lieu l'emporte
    assert P.confidence(_lieux((58.5, 45.5, 10), (43.6, 46.0, 5)), method="ensemble",
                        clock="2026-12-16T21:54:58+00:00")[0] == "faible"
