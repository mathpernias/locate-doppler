"""Vitesse du son selon l'altitude et profil de vitesse d'un passage."""
import types

import numpy as np
import pandas as pd

import doppler_locate as D

C15 = D.speed_of_sound(15)


def test_vitesse_du_son_sur_le_trajet():
    assert abs(D.path_sound_speed(C15, 0.0) - C15) < 1e-6
    # avion a 5 km : temperature moyenne du trajet 15 - 6,5 * 2,5 = -1,25 °C
    assert abs(D.path_sound_speed(C15, 5000.0) - D.speed_of_sound(-1.25)) < 0.05
    assert abs(D.ground_temp(C15) - 15) < 1e-6


def _courbe(v, d, t, bruit=0.15, seed=0):
    f = D.doppler_model(t, 120.0, v, d, 150.0, C15)
    return f + np.random.default_rng(seed).normal(0, bruit, len(t))


def test_profil_contient_la_vraie_vitesse():
    t = np.arange(0, 300, 0.5)
    f = _courbe(100.0, 2000.0, t)
    p, _ = D.fit_pass(t, f, C15)
    lo, hi = D.profile_range(D.speed_profile(t, f, C15, p))
    assert lo <= 100.0 <= hi
    assert hi / lo < 1.25          # courbe complete et propre : plage etroite


def test_courbe_courte_plage_large():
    """Seule la partie centrale (20 s) : vitesse et distance mal separees, la plage doit le dire."""
    t = np.arange(140, 160, 0.5)
    f = _courbe(100.0, 2000.0, t, bruit=0.3)
    p, _ = D.fit_pass(t, f, C15)
    lo, hi = D.profile_range(D.speed_profile(t, f, C15, p))
    assert lo <= 100.0 <= hi
    assert hi / lo > 1.4


def _trace(v, cap_deg, ecart_m, alt, tcpa, t0):
    """Trace rectiligne a vitesse v, passant a ecart_m (au sol) de l'observateur (45, -72) a tcpa."""
    h = np.radians(cap_deg)
    tt = np.arange(-600, 600, 5.0)
    x = ecart_m * np.cos(h) + v * tt * np.sin(h)
    y = -ecart_m * np.sin(h) + v * tt * np.cos(h)
    la, lo = D.from_enu(x, y, 45.0, -72.0)
    g = pd.DataFrame(dict(t=t0 + tcpa + tt, lat=la, lon=lo, alt=np.full(len(tt), alt), gs=np.full(len(tt), v),
                          trk=np.full(len(tt), cap_deg)))
    return D.Track("abc123", g)


def test_profil_ajoute_un_avion_dont_la_vitesse_est_mal_ajustee():
    """Passage ajuste a 75 kt alors que l'avion vole a 100 : hors de la tolerance de 15 %, mais le profil le
    rattrape et place l'hypothese pres du vrai lieu."""
    t0 = 1_000_000.0
    tr = _trace(100.0, 90.0, 1500.0, 800.0, 150.0, t0)
    t = np.arange(140, 160, 0.5)
    d_vrai = float(np.hypot(1500.0, 800.0)) * C15 / float(D.path_sound_speed(C15, 800.0))
    f = _courbe(100.0, d_vrai, t, bruit=0.3)
    p, _ = D.fit_pass(t, f, C15, p_init=(120.0, 75.0, d_vrai * 0.75, 150.0))
    ev = dict(f0_hz=p[0], v_ms=75.0, d_slant_m=d_vrai * 0.75, t_cpa_emit_s=p[3], c_ms=C15, t=t.tolist(),
              f=f.tolist())
    a = types.SimpleNamespace(start_uncert=60, offset_step=2, ground_elev=0.0, speed_tol=0.15, dist_tol=0.3,
                              use_profile=False)
    assert len(D.event_candidates(dict(ev), [tr], t0, a)["lat"]) == 0
    a.use_profile = True
    out = D.event_candidates(dict(ev), [tr], t0, a)
    assert len(out["lat"]) > 0
    x, y = D.to_enu(out["lat"], out["lon"], 45.0, -72.0)
    assert np.hypot(x, y).min() < 500
