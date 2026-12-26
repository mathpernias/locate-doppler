"""Localisation d'ensemble : releve toutes les courbes descendantes d'un enregistrement, meme faibles, et cherche le
lieu et l'heure qui en expliquent le plus a la fois. Couche moteur : n'importe que doppler_locate.

Pourquoi : a Montreal, deux courbes nettes donnaient un lieu faux de 31 km. Huit courbes, faibles pour la plupart et
dont certaines viennent de jets, designent le bon quartier. Mais une partie des courbes relevees n'est pas un avion, et
pres d'un grand aeroport presque toute courbe trouve un avion qui lui va. On ne compte donc pas les accords : on mesure
a quel point chacun serait surprenant par hasard. Une courbe fausse ou mal suivie ne pese alors presque rien."""
import argparse
import json
import os
import sys
import time

import numpy as np

import doppler_locate as D

Z_MIN = 10.0            # nettete minimale d'un segment. Au vrai lieu, 78 % des segments au-dessus de 10 ont un avion
                        # (37 % par hasard) ; entre 5 et 8, 20 a 25 % (autant que le hasard)
LEVEL_FLOOR = 0.35      # Hz : bruit du suivi de raie ; un ecart plus petit ne prouve rien de plus
NEAR = 1.4              # un avion est « proche » a moins de NEAR * rmax


# --------------------------------------------------------------------------- courbes faibles
def find_segments(white, win=30, hop=3, fmin=45.0, fmax=260.0, n_slopes=18, z_min=Z_MIN):
    """Segments descendants de `win` s : energie moyenne le long de droites f0 - s*t. Une raie invisible sur une seconde
    ressort sur trente. Renvoie [(z, instant du milieu, frequence, pente en Hz/s)], du plus net au moins net."""
    from scipy.ndimage import maximum_filter
    tt, ff, Z = white
    q = (ff >= fmin * 0.6) & (ff <= fmax * 1.5)
    F, E = ff[q], np.clip(Z[:, q], -4, 12).astype(np.float32)
    if len(E) < win + 10:
        return []
    hum = np.stack([np.median(E[max(0, i - 150): i + 150], 0) for i in range(0, len(E), 60)])
    E = E - np.maximum(np.repeat(hum, 60, 0)[: len(E)], 0)               # bourdonnements fixes
    df = F[1] - F[0]
    fc = np.arange(fmin, fmax, df)
    ic = np.round((fc - F[0]) / df).astype(int)
    slopes = np.geomspace(0.10, 2.6, n_slopes)
    start = np.arange(0, len(E) - win, hop)
    S = np.zeros((len(start), n_slopes, len(fc)), np.float32)
    for r in range(win):
        row = E[start + r]
        for j, s in enumerate(slopes):
            S[:, j] += row[:, np.clip(ic + int(round(-s * (r - win / 2 + 0.5) / df)), 0, len(F) - 1)]
    S /= win
    S /= 1.4826 * np.median(np.abs(S - np.median(S, axis=(0, 2), keepdims=True)), axis=(0, 2), keepdims=True) + 1e-9
    best, arg = S.max(1), S.argmax(1)
    i, j = np.nonzero((best == maximum_filter(best, size=(int(20 / hop) * 2 + 1, 17))) & (best > z_min))
    order = np.argsort(-best[i, j])
    return [(float(best[i[x], j[x]]), float(tt[0] + start[i[x]] + win / 2), float(fc[j[x]]), float(slopes[arg[i[x], j[x]]]))
            for x in order]


def weak_curves(white, z_min=Z_MIN, min_len=28, min_drop=0.05):
    """Courbes entieres a partir des segments : suivi dans les deux sens, puis partie descendante seulement.
    Renvoie [(t, f, z)] triees par instant, t en secondes entieres."""
    from scipy.ndimage import uniform_filter1d
    out = []
    for z, tm, f0, s in find_segments(white, z_min=z_min):
        if any(t[0] - 3 <= tm <= t[-1] + 3 and min(abs(np.interp(tm, t, f) / f0 - r) for r in
               (1, 2, 0.5, 1.5, 2 / 3, 3, 1 / 3)) < 0.05 for t, f, _ in out):
            continue                                                      # deja suivie, ou son harmonique
        tt = np.arange(tm - 15, tm + 15)
        r = D.follow_ridge(white, dict(t=tt, f=f0 - s * (tt - tm), t_cpa_rx_s=tm), span=120.0, harm=0.0, min_level=4.0)
        if r is None:
            continue
        t, f = np.asarray(r[0], float), np.asarray(r[1], float)
        g = np.arange(np.ceil(t[0]), t[-1])
        if len(g) < min_len or abs(np.interp(tm, t, f) / f0 - 1) > 0.05:
            continue
        h = np.interp(g, t, f)
        sm = uniform_filter1d(h, 5)
        down = np.zeros(len(g))
        down[8:-8] = (sm[:-16] - sm[16:]) / 16
        down[:8], down[-8:] = down[8], down[-9]
        ok = down > 0.03                                                  # Hz/s
        a = b = int(np.clip(tm - g[0], 0, len(g) - 1))
        if not ok[a]:
            continue
        while a > 0 and ok[a - 1]:
            a -= 1
        while b < len(g) - 1 and ok[b + 1]:
            b += 1
        if b - a + 1 >= min_len and h[a: b + 1].max() / h[a: b + 1].min() - 1 >= min_drop:
            out.append((g[a: b + 1], h[a: b + 1], z))
    return _join(sorted(out, key=lambda r: r[0][0]))


def _join(curves):
    """Recolle les morceaux d'une meme courbe (ils se recouvrent d'au moins 5 s a la meme hauteur)."""
    out = []
    for t, f, z in curves:
        for i, (u, h, y) in enumerate(out):
            g = np.arange(max(t[0], u[0]), min(t[-1], u[-1]) + 0.5)
            if len(g) >= 5 and np.abs(np.interp(g, t, f) / np.interp(g, u, h) - 1).mean() < 0.012:
                new = t > u[-1]
                out[i] = (np.concatenate([u, t[new]]), np.concatenate([h, f[new]]), max(y, z))
                break
        else:
            out.append((t, f, z))
    return out


def source_weights(ridges):
    """1/n pour n raies d'une meme source (harmoniques : rapport constant pendant 20 s ou plus). Sans cela, une helice
    bruyante compterait trois fois."""
    n = np.ones(len(ridges))
    for i, (t, f) in enumerate(ridges):
        for j, (u, h) in enumerate(ridges):
            g = np.arange(max(t[0], u[0]), min(t[-1], u[-1]) + 0.5)
            if i != j and len(g) >= 20:
                r = np.interp(g, t, f) / np.interp(g, u, h)
                n[i] += np.std(r) / np.mean(r) < 0.008
    return 1.0 / n


# --------------------------------------------------------------------------- traces imprecises
MLAT_HALF = 45.0        # s : demi-fenetre de la regression locale. Vitesse 2,5 fois plus precise qu'une trace brute ; plus
                        # large gagne encore en ligne droite, mais arrondirait un virage serre
MLAT_NOISE = 30.0       # m : en dessous, la trace vient d'un GPS et n'est pas touchee


def straighten(tr, half=MLAT_HALF, noise=MLAT_NOISE):
    """Redresse les parties bruitees d'une trace : regression locale quadratique (poids tricube) sur la position.
    Renvoie True si la trace a ete modifiee.

    Un avion qui n'emet pas sa position est localise par triangulation (« mlat ») : 70 m d'erreur en moyenne et jusqu'a
    240 m pour un P68 passe a 1 km du micro, dont la courbe s'ecartait alors de 2,2 Hz au vrai lieu, et de 1,0 Hz une
    fois la trace redressee. Le type de source n'est pas dans les traces converties : on le reconnait au bruit, qui saute
    d'un point a l'autre. Un virage serre s'ecarte lui aussi de la regression, mais toujours du meme cote : on n'y touche
    pas (a Oyster Bay, 114 traces sur 125 qui s'en ecartaient etaient des avions-ecoles en virage)."""
    t = tr.t
    n = len(t)
    if n < 12:
        return False
    la0, lo0 = float(np.median(tr.lat)), float(np.median(tr.lon))
    P = np.stack(D.to_enu(np.asarray(tr.lat, float), np.asarray(tr.lon, float), la0, lo0), 1)
    a, b = np.searchsorted(t, t - half), np.searchsorted(t, t + half, side="right")
    out = P.copy()
    for i in range(n):
        if b[i] - a[i] < 6:
            continue
        u = (t[a[i]: b[i]] - t[i]) / half
        if u[0] > -0.2 or u[-1] < 0.2:            # bout de trace : rien de l'autre cote pour s'appuyer
            continue
        w = ((1 - np.abs(u) ** 3) ** 3 + 1e-3)[:, None]
        M = np.stack([np.ones(len(u)), u, u * u], 1)
        out[i] = np.linalg.lstsq(M * w, P[a[i]: b[i]] * w, rcond=None)[0][0]
    r = P - out
    if np.median(np.hypot(*r.T)) < noise / 3:     # trace GPS ordinaire
        return False

    def around(v, k=15):
        return np.convolve(np.pad(v, k // 2, "edge"), np.ones(k) / k, "valid")
    size = (r ** 2).sum(1)
    follow = np.append((r[1:] * r[:-1]).sum(1), 0.0)             # positif si deux ecarts voisins vont du meme cote
    noisy = (np.sqrt(around(size)) > noise) & (around(follow) < 0.3 * around(size))
    if not noisy.any():
        return False
    mix = around(noisy.astype(float), 5)[:, None]                # passage progressif : pas de saut de vitesse
    tr.lat, tr.lon = D.from_enu(*(P + mix * (out - P)).T, la0, lo0)
    return True


# --------------------------------------------------------------------------- ce que donne le hasard
def _sel(t, n=40):
    return np.unique(np.linspace(0, len(t) - 1, min(len(t), n)).astype(int))


def global_null(tracks, ridges, weights, cfg, n_tracks=500, seed=0):
    """Pour chaque raie : ln(ecart) -> ln(probabilite) pour un avion, un lieu et une heure tires au hasard."""
    rng = np.random.default_rng(seed)
    rmax, c = cfg["rmax"] * NEAR, cfg["c"]
    lo = cfg["t_start"] - cfg["uncert"] + min(t[0] for t, _ in ridges)
    hi = cfg["t_start"] + cfg["uncert"] + max(t[-1] for t, _ in ridges)
    lev = [[] for _ in ridges]
    for k in rng.permutation(len(tracks))[:n_tracks]:
        tr = tracks[k]
        a, b = max(lo, tr.t[0] + 60), min(hi, tr.t[-1])
        if b - a < 60:
            continue
        a = rng.uniform(a, max(a + 1, b - 900))                           # au plus 15 min par avion
        n = int(min(b - a, 900))
        m = a + rng.uniform(0, n, 6)                                      # six lieux autour de sa route
        la, lo_ = np.interp(m, tr.t, tr.lat), np.interp(m, tr.t, tr.lon)
        x, y = D.to_enu(la, lo_, la[0], lo_[0])
        r, q = rmax * np.sqrt(rng.random(6)), rng.uniform(0, 2 * np.pi, 6)
        gx, gy = x + r * np.cos(q), y + r * np.sin(q)
        G = D.traj_doppler(tr, a, n, la[0], lo_[0], gx, gy, cfg["ground"], c)
        px, py = D.to_enu(np.interp(a + np.arange(n), tr.t, tr.lat), np.interp(a + np.arange(n), tr.t, tr.lon), la[0], lo_[0])
        near = np.hypot(gx[:, None] - px, gy[:, None] - py) < rmax
        for e, (t, f) in enumerate(ridges):
            s = _sel(t)
            ix = np.round(t[s] - t[0]).astype(int)
            if n <= ix[-1] + 1:
                continue
            st = rng.integers(0, n - ix[-1], 12)
            v = D._fit_level(G[:, st[:, None] + ix], f[s], 0.9, cfg["holes"])
            lev[e].append(np.where(np.isfinite(v), v, 99.0)[near[:, st + ix[-1] // 2]])
    out = []
    g = np.geomspace(LEVEL_FLOOR, 30, 40)
    for e in range(len(ridges)):
        v = np.sort(np.concatenate(lev[e])) if lev[e] else np.array([99.0])
        cnt = np.searchsorted(v, g)
        p = (cnt + 0.5) / (len(v) + 1)
        i0 = int(np.argmax(cnt >= 15)) if (cnt >= 15).any() else len(g) - 1
        p[:i0] = p[i0] * (g[:i0] / g[i0]) ** 2                            # queue trop rare : loi de puissance
        out.append((np.log(g), np.log(np.maximum.accumulate(p)), float(weights[e])))
    return out


def local_evidence(tracks, ridges, weights, r, cfg, step=6, tail=0.08):
    """Test du hasard sur place : chaque raie est glissee a tous les autres moments de l'enregistrement, au meme lieu.
    Renvoie (somme des surprises, ecarts, probabilites, avions). Compense le trafic local, tres dense pres de New York."""
    lat, lon, z0, c = r["lat"], r["lon"], np.zeros(1), cfg["c"]
    lo, hi = min(t[0] for t, _ in ridges), max(t[-1] for t, _ in ridges)
    t0, n = cfg["t_start"] + r["offset"] + lo - 6, int(hi - lo) + 14
    te, G, who = np.arange(t0, t0 + n, 10.0), [], []
    with np.errstate(invalid="ignore"):
        for k in r["pool"]:
            tr = tracks[k]
            x, y = D.to_enu(np.interp(te, tr.t, tr.lat, left=np.nan, right=np.nan),
                            np.interp(te, tr.t, tr.lon, left=np.nan, right=np.nan), lat, lon)
            d = np.hypot(x, y) < cfg["rmax"] * NEAR
            if d.any():
                g = D.traj_doppler(tr, t0, n, lat, lon, z0, z0, r["ground"], c)[0]
                G.append(np.where(np.interp(np.arange(n), te - t0, d.astype(float)) > 0.5, g, np.nan))
                who.append(k)
    lev, pr, ids = [], [], []
    for t, f in ridges:
        s = _sel(t)
        ix = np.round(t[s] - t[0]).astype(int)
        last, me = n - ix[-1] - 1, int(round(t[0] - lo + 6))
        if not G or last < 60:
            lev, pr, ids = lev + [99.0], pr + [1.0], ids + [None]
            continue

        def levels(starts):
            v = np.stack([D._fit_level(g[starts[:, None] + ix], f[s], 0.9, cfg["holes"]) for g in G])
            return np.where(np.isfinite(v), v, 99.0)

        here = levels(np.clip(np.arange(me - 3, me + 4), 0, last))
        st = np.arange(0, last, step)
        far = levels(st[np.abs(st - me) > 45]).min(0)
        far = np.sort(np.minimum(far, np.roll(far, 1)))                   # meme liberte de quelques secondes
        v = max(float(here.min()), LEVEL_FLOOR)
        q = max(float(far[int(tail * len(far))]), LEVEL_FLOOR)
        p = float(np.mean(far <= v)) if v >= q else tail * (v / q) ** 2
        lev.append(float(here.min()))
        pr.append(float(np.clip(p, 1e-4, 1.0)))
        ids.append(who[int(here.min(1).argmin())])
    return float(-(np.asarray(weights) * np.log(pr)).sum()), lev, pr, ids


# --------------------------------------------------------------------------- recherche
def _wide(job):
    """Classement plus large que _traj_prescore : lieu et heure se compensent, le vrai lieu peut etre a 2 km."""
    v, lat, lon, off, e0, k0 = job
    g = D._TJ["cfg"]
    ax = np.arange(-2400, 2401, 800.0)
    X, Y = (q.ravel() for q in np.meshgrid(ax, ax))
    offs = off + np.arange(-12, 13, 3.0)
    tot, _, _ = D._traj_joint(lat, lon, X, Y, offs, D._traj_near(lat, lon, off, e0, k0), g["ground"], 24, 0.9)
    i, j = np.unravel_index(int(tot.argmin()), tot.shape)
    la, lo = D.from_enu(X[i], Y[i], lat, lon)
    return float(tot[i, j]), float(la), float(lo), float(offs[j]), e0, k0


def _spread(cands, n, km=1.2, sec=10):
    """Les n meilleurs candidats, sans doublons voisins."""
    out = []
    for r in sorted(cands):
        if all(abs(r[3] - q[3]) > sec or np.hypot(*D.to_enu(r[1], r[2], q[1], q[2])) > km * 1000 for q in out):
            out.append(r)
        if len(out) == n:
            break
    return out


def polish(tracks, ridges, weights, r, cfg, max_level=1.3, cap=1.5):
    """Position finale : moindres carres sur les seules raies expliquees, heure au quart de seconde. Une raie mal suivie
    ne tire donc plus le point."""
    use = [e for e, k in enumerate(r["tracks"]) if k is not None and r["levels"][e] <= max_level and r["probas"][e] < 0.3]
    if len(use) < 2:
        return r
    la, lo, off = r["lat"], r["lon"], r["offset"]
    for half, step, d_off, s_off in ((1500, 150, 6, 1.0), (300, 50, 2, 0.5), (75, 15, 0.75, 0.25)):
        ax = np.arange(-half, half + 1, step, dtype=float)
        X, Y = (q.ravel() for q in np.meshgrid(ax, ax))
        offs = off + np.arange(-d_off, d_off + 0.01, s_off)
        tot = np.zeros((len(X), len(offs)))
        for e in use:
            t, f = ridges[e]
            s = _sel(t, 80)
            q0 = cfg["t_start"] + offs[0] + t[0] - 1
            G = D.traj_doppler(tracks[r["tracks"][e]], q0, int(t[-1] - t[0] + offs[-1] - offs[0]) + 4, la, lo, X, Y,
                               r["ground"], cfg["c"])
            for j, b in enumerate(offs):
                p = cfg["t_start"] + b + t[s] - q0
                i = p.astype(int)
                v = D._fit_level(G[:, i] * (1 - p + i) + G[:, i + 1] * (p - i), f[s], 0.9, cfg["holes"])
                tot[:, j] += weights[e] * len(t) * np.minimum(np.where(np.isfinite(v), v, 9.0), cap) ** 2
        i, j = np.unravel_index(int(tot.argmin()), tot.shape)
        la, lo = (float(v) for v in D.from_enu(X[i], Y[i], la, lo))
        off = float(offs[j])
    return dict(r, lat=la, lon=lo, offset=off)


def search(tracks, ridges, cfg, workers=1, seeds=4, n_wide=1200, n_refine=100, say=lambda p, t: None, elevations=None):
    """Recherche complete ; lieux tries du meilleur au moins bon (cle score : plus haut = mieux)."""
    weights = source_weights(ridges)
    cfg = dict(cfg, null=global_null(tracks, ridges, weights, cfg))
    info = [np.log(1 + np.std(f) / 0.5) * w for (_, f), w in zip(ridges, weights)]
    first = [int(e) for e in np.argsort(info)[::-1][:seeds]]               # les raies qui varient le plus guident la recherche
    props = [k for k, tr in enumerate(tracks) if not tr.type or tr.type.upper() in D.PROP_TYPES]
    jobs = [(e, k) for k in props for e in first]
    D._traj_init(tracks, ridges, cfg)
    pool = None
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=D._traj_init,
                                   initargs=(tracks, ridges, cfg))

    def run(fn, items, lo, hi, txt, chunk):
        out = []
        for n, r in enumerate(pool.map(fn, items, chunksize=chunk) if pool else map(fn, items), 1):
            out.append(r)
            if n % 25 == 0 or n == len(items):
                say(lo + (hi - lo) * n / len(items), f"{txt} ({n}/{len(items)})")
        return out
    clock = [time.time()]

    def lap(txt):
        clock.append(time.time())
        print(f"  {txt} : {clock[-1] - clock[-2]:.0f} s", flush=True)
    try:
        rough = [q for r in run(D._traj_coarse, jobs, 0.0, 0.55, "comparaison aux trajectoires", 4) for q in r]
        lap(f"{len(jobs)} comparaisons, {len(rough)} hypotheses")
        rough = _spread(run(D._traj_prescore, rough, 0.55, 0.65, "croisement des courbes", 32), n_wide)
        lap("croisement")
        rough = _spread(run(_wide, rough, 0.65, 0.85, "croisement elargi", 8), n_refine)
        lap("croisement elargi")
        elev = elevations([r[1] for r in rough], [r[2] for r in rough]) if elevations and rough else None
        rough = [(*r, float(elev[i]) if elev is not None else cfg["ground"]) for i, r in enumerate(rough)]
        res = [r for r in run(D._traj_refine, rough, 0.85, 0.97, "affinage", 2) if any(k is not None for k in r["tracks"])]
        lap("affinage")
    finally:
        if pool:
            pool.shutdown()
    pos, out = D._TJ["pos"], []
    for r in sorted(res, key=lambda r: r["score_hz"]):
        if any(abs(r["offset"] - q["offset"]) < 30 and np.hypot(*D.to_enu(r["lat"], r["lon"], q["lat"], q["lon"])) < 500
               for q in out):
            continue
        with np.errstate(invalid="ignore"):
            near = np.hypot(*D.to_enu(pos[0], pos[1], r["lat"], r["lon"])) < cfg["rmax"] * NEAR
        r["pool"] = np.flatnonzero(near.any(1)).tolist()
        r["global"] = -r.pop("score_hz")
        r["local"], r["levels"], r["probas"], r["tracks"] = local_evidence(tracks, ridges, weights, r, cfg)
        r["score"] = r["local"] + 0.5 * r["global"]
        out.append(r)
    lap("test du hasard sur place")
    out.sort(key=lambda r: -r["score"])
    return [polish(tracks, ridges, weights, r, cfg) for r in out[:10]] + out[10:]


# --------------------------------------------------------------------------- ligne de commande
def cmd_courbes(a):
    """Releve les courbes d'un enregistrement et les ecrit au format des passages (courbe_01.json…)."""
    c = D.speed_of_sound(a.temp_c)
    x, sr = D.load_audio(a.audio, 4000)
    curves = weak_curves(D.whiten_spectrogram(*D.compute_spectrogram(x, sr, 1.0, 0.25, fmax=1400)), z_min=a.z_min)
    curves.sort(key=lambda r: r[0][int(np.argmin(np.gradient(r[1])))])       # ordre du tableau de l'interface
    os.makedirs(a.outdir, exist_ok=True)
    print(f"{len(curves)} courbe(s) descendante(s) :")
    for n, (t, f, z) in enumerate(curves, 1):
        i = int(np.argmin(np.gradient(f)))
        r = dict(f0_hz=float(f[i]), v_ms=80.0, d_slant_m=3000.0, t_cpa_emit_s=float(t[i]), rms_hz=0.0)
        try:                                      # ajustement en ligne droite : indicatif, sert aux extraits sonores
            (f0, v, d, tc), rms = D.fit_pass(t, f, c)
            r = dict(f0_hz=float(f0), v_ms=float(v), d_slant_m=float(d), t_cpa_emit_s=float(tc), rms_hz=float(rms))
        except (RuntimeError, ValueError):
            pass
        r.update(v_kt=r["v_ms"] / D.KT, t_cpa_rx_s=float(t[i]), c_ms=c, temp_c=a.temp_c, duration_s=len(x) / sr,
                 n_points=len(t), z=z, contrast_db=z, quality=z, courbe=True, t=t.tolist(), f=f.tolist(),
                 raie_t=t.tolist(), raie_f=f.tolist())
        json.dump(r, open(os.path.join(a.outdir, f"courbe_{n:02d}.json"), "w"), indent=1)
        print(f"  C{n:02d}  {int(t[0]) // 60}:{int(t[0]) % 60:02d}  {len(t)} s  {f[0]:.0f} a {f[-1]:.0f} Hz  nettete {z:.0f}")


def cmd_lieu(a):
    import pandas as pd

    def say(frac, txt):
        if a.progress:
            print(f"@@PROGRESS {0.03 + 0.95 * frac:.3f} {txt[0].upper() + txt[1:]}", flush=True)
    clock = time.time()
    events = [json.load(open(p)) for p in a.passes]
    ridges = [D.ridge_of(ev) for ev in events]
    t0, box = D.parse_time(a.start), [float(v) for v in a.bbox.split(",")]
    say(0.0, "lecture des traces")
    tracks = [tr for tr in D.load_tracks(
        a.tracks, t0 - a.start_uncert + min(t[0] for t, _ in ridges) - 120,
        t0 + a.start_uncert + max(t[-1] for t, _ in ridges) + 60, (box[0] - 0.2, box[1] - 0.3, box[2] + 0.2, box[3] + 0.3),
        None, a.geoid_n, max_alt=a.max_dist * 1.2) if len(tr.t) > 3]
    fixed = sum(straighten(tr) for tr in tracks)
    print(f"{len(ridges)} courbes, {len(tracks)} avions ({fixed} trajectoires imprecises redressees), "
          f"heure a ±{a.start_uncert / 60:.0f} min")
    if not tracks:
        sys.exit("Aucun avion dans la zone a cette heure : verifie la date, l'heure, le fuseau et la zone.")
    cfg = dict(c=D.speed_of_sound(a.temp_c), ground=float(a.ground_elev or 0.0), rmax=a.max_dist, step=1000.0, dt=4.0,
               bbox=box, uncert=float(round(a.start_uncert)), t_start=t0, max_hz=1.5, cap=9.0, holes=0.3)
    auto = a.ground_elev is None and not a.no_auto_elev
    res = search(tracks, ridges, cfg, a.workers, say=say, elevations=D.fetch_elevations if auto else None)
    weights = source_weights(ridges)
    rows = []
    for n, r in enumerate(res):
        if n < 10:                                # la position a bouge pendant l'affinage : ecarts relus au point final
            _, r["levels"], r["probas"], r["tracks"] = local_evidence(tracks, ridges, weights, r, cfg)
        ok = [k is not None and v <= 1.3 and p < 0.3 for k, v, p in zip(r["tracks"], r["levels"], r["probas"])]
        r["ok"] = ok
        lev = [v for v, o in zip(r["levels"], ok) if o]
        names = [f"{tracks[k].icao}/{tracks[k].callsign or '?'}/{tracks[k].type or '?'}" if o else "?"
                 for k, o in zip(r["tracks"], ok)]
        rows.append(dict(rank_score=-r["score"], residual_hz=float(np.sqrt(np.mean(np.square(lev)))) if lev else 9.0,
                         lat=r["lat"], lon=r["lon"], ground_elev_m=round(r["ground"], 1), broadband_z=0.0, near_aircraft=0,
                         start_utc=pd.Timestamp(t0 + r["offset"], unit="s", tz="UTC").isoformat(), aircraft=";".join(names),
                         unheard_closer="", ecarts=";".join(f"{v:.2f}" if o else "-" for v, o in zip(r["levels"], ok)),
                         score=r["score"], expliquees=sum(ok), courbes=len(ridges)))
    pd.DataFrame(rows).to_csv(a.output, index=False)
    print(f"temps total : {time.time() - clock:.0f} s\n\nMeilleurs lieux (score : plus haut = mieux) -> {a.output}")
    for r in rows[:8]:
        print(f"  {r['score']:5.1f}  {r['lat']:.5f},{r['lon']:.5f}  debut={r['start_utc']}  {r['expliquees']}/{r['courbes']} "
              f"courbes, {r['residual_hz']:.2f} Hz")
    if not res or not any(res[0]["ok"]):
        return
    best, evs, ks, nums = res[0], [], [], []
    for n, (ev, (t, f), k, o) in enumerate(zip(events, ridges, best["tracks"], best["ok"]), 1):
        if not o:
            continue
        x, y, z = (np.interp(t0 + best["offset"] + t, tracks[k].t, v)
                   for v in tracks[k].enu(best["lat"], best["lon"], best["ground"]))
        i = int(np.argmin(x ** 2 + y ** 2 + z ** 2))
        evs.append(dict(ev, t=t.tolist(), f=f.tolist(), c_ms=cfg["c"], t_cpa_emit_s=float(t[i]), raie_t=t.tolist()))
        ks.append(k)
        nums.append(n)
    top = dict(best, tracks=ks)
    D.plot_best(top, evs, tracks, t0, a)
    D.export_paths(top, evs, tracks, t0, a.output.rsplit(".", 1)[0] + "_traces.json", half=300.0, nums=nums)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("courbes", help="releve toutes les courbes descendantes")
    q.add_argument("audio")
    q.add_argument("--outdir", default="passages")
    q.add_argument("--temp-c", type=float, default=15)
    q.add_argument("--z-min", type=float, default=Z_MIN, help="nettete minimale (plus bas = plus de courbes, plus de fausses)")
    q.set_defaults(fn=cmd_courbes)
    q = s.add_parser("lieu", help="cherche le lieu qui explique le plus de courbes a la fois")
    q.add_argument("passes", nargs="+")
    q.add_argument("--tracks", required=True)
    q.add_argument("--start", required=True)
    q.add_argument("--start-uncert", type=float, default=900)
    q.add_argument("--bbox", required=True, help="lat_min,lon_min,lat_max,lon_max")
    q.add_argument("--temp-c", type=float, default=15)
    q.add_argument("--geoid-n", type=float, default=0.0)
    q.add_argument("--ground-elev", type=float, default=None)
    q.add_argument("--no-auto-elev", action="store_true")
    q.add_argument("--max-dist", type=float, default=12000)
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--progress", action="store_true")
    q.add_argument("-o", "--output", default="candidats.csv")
    q.set_defaults(fn=cmd_lieu)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.fn(args)
