"""Suivi de raie, recherche par trajectoire et niveau de confiance (données synthétiques, sans réseau)."""
import datetime as dt
import json

import numpy as np
import pandas as pd

import doppler_locate as D
import pipeline as P

C15 = D.speed_of_sound(15)
LAT, LON = 51.70, 5.20
T0 = 1_742_475_600.0


def _csv_avion(icao, cap0, x0, y0, virages, v=80.0, alt=750.0, n=2400, debut=-900.0):
    """Trace d'un avion à vitesse constante ; virages : [(début, fin, taux en °/s)]."""
    t = np.arange(n, dtype=float) + debut
    taux = np.zeros(n)
    for a, b, w in virages:
        taux[(t >= a) & (t < b)] = w
    cap = np.radians(cap0 + np.cumsum(taux))
    x, y = np.cumsum(v * np.sin(cap)), np.cumsum(v * np.cos(cap))
    i = int(np.argmin(np.abs(t - 300)))                      # position (x0, y0) à t = 300 s
    la, lo = D.from_enu(x - x[i] + x0, y - y[i] + y0, LAT, LON)
    s = slice(None, None, 5)
    return pd.DataFrame(dict(time=T0 + t[s], icao24=icao, callsign=icao.upper(), type="PA31", lat=la[s], lon=lo[s],
                             geoaltitude=alt, baroaltitude=np.nan, velocity=v, heading=np.degrees(cap[s]) % 360))


def _raie(piste, t, f0, bruit=0.4, seed=0):
    g = D.traj_doppler(piste, T0 + t[0], len(t), LAT, LON, np.zeros(1), np.zeros(1), 0.0, C15)[0]
    return f0 * g + np.random.default_rng(seed).normal(0, bruit, len(t))


def _passage(chemin, t, f):
    r = dict(f0_hz=float(np.median(f)), v_ms=80.0, d_slant_m=3000.0, t_cpa_emit_s=float(t.mean()),
             t_cpa_rx_s=float(t.mean()), rms_hz=0.4, c_ms=C15, duration_s=600.0, t=t.tolist(), f=f.tolist(),
             raie_t=t.tolist(), raie_f=f.tolist())
    json.dump(r, open(chemin, "w"))
    return str(chemin)


def test_un_avion_qui_tourne_suffit(tmp_path):
    """Un seul passage, avec virage, heure à ±5 min : le lieu sort premier, parmi d'autres avions."""
    vrai = _csv_avion("aaaaaa", 10, 2500, 0, [(320, 380, -1.6)])
    leurres = [_csv_avion(f"bbbbb{k}", 40 * k, 9000 * np.cos(k), 9000 * np.sin(k), []) for k in range(5)]
    csv = tmp_path / "avions.csv"
    pd.concat([vrai, *leurres]).to_csv(csv, index=False)
    piste = next(p for p in D.load_tracks(str(csv)) if p.icao == "aaaaaa")
    t = np.arange(230.0, 460.0)
    p = _passage(tmp_path / "pass_01.json", t, _raie(piste, t, 111.0))
    debut = dt.datetime.fromtimestamp(T0 + 120, dt.timezone.utc).isoformat()      # heure fausse de 2 min
    a = D.build_parser().parse_args(["trajectoire", p, "--tracks", str(csv), "--start", debut, "--start-uncert", "300",
                                     "--no-auto-elev", "-o", str(tmp_path / "c.csv")])
    a.fn(a)
    top = pd.read_csv(tmp_path / "c.csv").iloc[0]
    erreur = float(np.hypot(*D.to_enu(top.lat, top.lon, LAT, LON)))
    print(f"erreur : {erreur:.0f} m, écart {top.residual_hz:.2f} Hz")
    assert "aaaaaa" in top.aircraft
    assert erreur < 200


def test_suivi_de_raie_ne_saute_pas_sur_la_voisine():
    """Deux raies : celle du passage, et une voisine deux fois plus forte qui la frôle. Le suivi garde la sienne."""
    f = np.arange(0, 700, 0.5)
    t = np.arange(0, 300, 0.25)
    c = D.doppler_model(t, 110.0, 80.0, 2000.0, 140.0, C15)
    voisine = np.interp(t, [0, 300], [92.0, 74.0])
    L = np.random.default_rng(1).normal(0, 2, (len(f), len(t))).astype(np.float32)
    L += 9 * np.exp(-((f[:, None] - c) / 0.8) ** 2) + 18 * np.exp(-((f[:, None] - voisine) / 0.8) ** 2)
    m = (t > 100) & (t < 180)
    ev = dict(t=t[m].tolist(), f=c[m].tolist(), t_cpa_rx_s=145.0)
    r = D.follow_ridge(D.whiten_spectrogram(f, t, L), ev)
    assert r is not None
    assert r[0][-1] - r[0][0] > 150
    assert np.mean(np.abs(r[1] - np.interp(r[0], t, c)) < 2) > 0.95


def _res(*lignes):
    return pd.DataFrame([dict(rank_score=s, residual_hz=s, lat=la, lon=5.0, broadband_z=z, near_aircraft=n)
                         for s, la, z, n in lignes])


def test_confiance():
    """Valeurs mesurées sur les deux enregistrements au lieu connu."""
    polder = _res((0.39, 51.7, 0, 0), (1.46, 53.0, 0, 0))
    assert P.confidence(polder, [1.11, 1.09], 1)[0] == "élevée"
    sans_le_bon_avion = _res((1.34, 53.0, 0, 0), (1.46, 51.0, 0, 0))
    assert P.confidence(sans_le_bon_avion, [1.11, 1.09], 1)[0] == "faible"
    # très bon accord et grande marge, mais le hasard fait aussi bien : surtout pas « élevée »
    assert P.confidence(_res((0.52, 45.0, 0, 0), (1.10, 42.0, 0, 0)), [0.59, 0.55], 2)[0] != "élevée"
    # sans test du hasard, jamais « élevée »
    assert P.confidence(polder, [], 1)[0] != "élevée"


def test_confiance_horloge_et_autres_passages():
    """Montréal, 16/12/2026 : faux lieu à 80 km, deux Dash 8 à 0,68 Hz (la vraie heure était hors de l'incertitude).
    Il demandait 49 s de décalage et n'expliquait pas les autres passages."""
    faux = _res((0.68, 45.29, 0, 0), (1.58, 45.38, 0, 0)).assign(start_utc="2026-12-16T21:55:47+00:00")
    hasard, heure = [2.71, 1.71], "2026-12-16T21:54:58+00:00"
    assert P.confidence(faux, hasard)[0] == "élevée"
    niveau, raisons = P.confidence(faux, hasard, clock=heure)
    assert niveau == "faible" and any("49 s" in r for r in raisons)
    assert P.confidence(faux, hasard, clock="2026-12-16T21:55:40+00:00")[0] == "élevée"
    assert P.confidence(faux, hasard, others=[dict(explique=False)])[0] == "moyenne"
    assert P.confidence(faux, hasard, others=[dict(explique=False), dict(explique=True)])[0] == "élevée"


def test_heure_exacte_du_fichier():
    info = dict(duration=4230.0, created_utc=pd.Timestamp("2026-12-16T23:05:28Z"), name_time=(16, 55))
    assert P.file_clock(info, "America/Toronto") == pd.Timestamp("2026-12-16T21:54:58Z")
    assert P.file_clock(info | dict(name_time=(15, 0)), "America/Toronto") is None      # le nom contredit
    assert P.file_clock(info | dict(name_time=None), "America/Toronto") is None         # rien ne confirme


def test_heures_impossibles():
    jour = [dt.date(2025, 3, 20)]
    c = P.D.parse_time("2025-03-20T13:00:00Z")
    sh = P.decoy_shifts(c, 900, 3600, jour)
    assert len(sh) == 2 and all(abs(s) >= 2 * 900 + 3600 for s in sh)   # aucun recouvrement avec la vraie période
    assert P.decoy_shifts(c, 41400, 3600, jour) == []                  # heure inconnue : pas de place


def test_heure_lue_dans_le_nom(tmp_path):
    """Le téléphone écrit « 16 h 55 » ; un envoi peut remplacer les espaces par « _ », et l'app renomme le fichier."""
    for nom in ("16 déc. à 16 h 55.m4a", "16_déc._à_16_h_55.m4a", "16_d_c.___16_h_55.m4a"):
        (tmp_path / nom).write_bytes(b"")
        assert P.audio_info(str(tmp_path / nom))["name_time"] == (16, 55)
    (tmp_path / "audio.m4a").write_bytes(b"")
    assert P.audio_info(str(tmp_path / "audio.m4a"), "16 déc. à 16 h 55.m4a")["name_time"] == (16, 55)
