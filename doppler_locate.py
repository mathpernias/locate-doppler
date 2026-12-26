#!/usr/bin/env python3
"""
doppler_locate.py - Geolocalisation d'un enregistrement audio par l'effet Doppler
des avions passant au-dessus (reconstitution de la methode de la video de colsto,
"I discovered a sound that leaks your exact location", nov. 2026).

Idee : un avion a helice emet une raie quasi pure (frequence de passage des pales,
~50-600 Hz). Au sol, la raie descend en frequence quand l'avion passe (Doppler).
La forme de la courbe donne la vitesse de l'avion, la distance minimale et l'instant
du point le plus proche. En croisant ces mesures avec les traces ADS-B
(Flightradar24, adsb.lol, OpenSky...), on retrouve les points du sol ou ces
courbes exactes auraient ete entendues.

Sous-commandes :
  spectro        spectrogramme PNG pour reperer les courbes Doppler a l'oeil
  extract        suit une crete (ridge) dans une fenetre temps/frequence -> CSV
  fit            ajuste le modele Doppler -> f0, vitesse, distance, instant CPA (JSON)
  detect         detecte et ajuste AUTOMATIQUEMENT tous les passages (remplace spectro/extract/fit)
  auto           detect + locate en une seule commande
  locate         croise les passages avec les traces ADS-B -> positions candidates
  tracks-adsblol convertit des traces readsb/adsb.lol (trace_full_*.json) en CSV
  demo           genere un jeu de test synthetique (audio + traces ADS-B)

Pipeline automatique (mp3/wav/mp4 acceptes directement si ffmpeg est installe) :
  python doppler_locate.py auto enregistrement.mp3 --tracks tracks.csv \
         --start 2026-09-08T14:00:00Z --start-uncert 1800

Pipeline manuel :
  ffmpeg -i video.mp4 -ac 1 -ar 8000 audio.wav
  python doppler_locate.py spectro audio.wav --fmin 40 --fmax 600 -o spectro.png
  python doppler_locate.py extract audio.wav --tmin 180 --tmax 440 --fmin 85 --fmax 115 -o pass1.csv
  python doppler_locate.py fit pass1.csv -o pass1.json
  (idem pour pass2)
  python doppler_locate.py locate pass1.json pass2.json --tracks tracks.csv \
         --start 2026-09-08T14:00:00Z --start-uncert 600

Dependances : numpy scipy pandas matplotlib  (optionnel : soundfile, folium)
A utiliser sur tes propres enregistrements ou des defis publics.
"""
import argparse
import glob
import gzip
import json
import math
import os
import sys
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy import ndimage, optimize, signal
from scipy.io import wavfile
from scipy.spatial import cKDTree

R_EARTH = 6371000.0
KT = 0.514444  # m/s par noeud
FT = 0.3048


def speed_of_sound(temp_c):
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)


LAPSE_K_PER_M = 0.0065     # gradient thermique de l'atmosphere standard : -6,5 °C par km


def ground_temp(c_ground):
    """Temperature au sol (°C) correspondant a la vitesse du son c_ground (inverse de speed_of_sound)."""
    return ((c_ground / 331.3) ** 2 - 1.0) * 273.15


def path_sound_speed(c_ground, h):
    """Vitesse du son moyenne sur le trajet sol -> avion a la hauteur h (m). Le son d'un avion a 5 km traverse
    un air ~16 °C plus froid en moyenne qu'au sol : c y est ~3 % plus faible. L'ignorer fait surestimer la
    vitesse ajustee (275 kt au lieu de 266 pour le PC-12 d'Oyster Bay a 5,5 km) et fausse les delais."""
    t_mean = ground_temp(c_ground) - LAPSE_K_PER_M * np.maximum(h, 0.0) / 2.0
    return 331.3 * np.sqrt(np.maximum(1.0 + t_mean / 273.15, 0.5))


def parse_time(s):
    ts = pd.Timestamp(s)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.timestamp()


# --------------------------------------------------------------------------- audio
def ffmpeg_exe():
    """ffmpeg du systeme, sinon celui fourni par le paquet pip imageio-ffmpeg."""
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg introuvable : pip install imageio-ffmpeg (ou installe ffmpeg)")


def load_audio(path, sr_out=4000):
    """Lit un WAV directement ; tout autre format (mp3, m4a, mp4...) via ffmpeg."""
    if not path.lower().endswith(".wav"):
        import subprocess
        raw = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr_out),
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
        return x - np.mean(x), sr_out
    try:
        import soundfile as sf
        x, sr = sf.read(path, always_2d=True)
        x = x.mean(axis=1)
    except ImportError:
        sr, x = wavfile.read(path)
        x = x.astype(np.float64)
        if x.ndim > 1:
            x = x.mean(axis=1)
    x = x - np.mean(x)
    if sr != sr_out:
        fr = Fraction(sr_out, sr).limit_denominator(1000)
        x = signal.resample_poly(x, fr.numerator, fr.denominator)
    return x, sr_out


def compute_spectrogram(x, sr, win_s=1.0, hop_s=0.25, notch=(), fmax=None, pad=2):
    """STFT par blocs (memoire bornee meme pour des heures d'audio), coupee a fmax."""
    nper = int(round(win_s * sr))
    hop = int(round(hop_s * sr))
    nfft = pad * nper
    w = np.hanning(nper).astype(np.float32)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    kmax = len(f) if fmax is None else min(len(f), int(np.searchsorted(f, fmax * 1.05)) + 2)
    f = f[:kmax]
    x = np.asarray(x, dtype=np.float32)
    nfr = 1 + (len(x) - nper) // hop
    L = np.empty((kmax, nfr), dtype=np.float32)
    for s in range(0, nfr, 256):
        e = min(nfr, s + 256)
        idx = (np.arange(s, e) * hop)[:, None] + np.arange(nper)[None, :]
        S = np.fft.rfft(x[idx] * w, n=nfft, axis=1)[:, :kmax]
        L[:, s:e] = (10 * np.log10(np.abs(S) ** 2 + 1e-12)).T
    t = (np.arange(nfr) * hop + nper / 2) / sr
    # normalisation par frequence : retire les bourdonnements stationnaires
    L -= np.median(L, axis=1, keepdims=True)
    for fn in notch:
        m = np.abs(f - fn) < 1.5
        L[m, :] = np.minimum(L[m, :], 0)
    return f, t, L


def cmd_spectro(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, sr = load_audio(a.audio, a.sr)
    f, t, L = compute_spectrogram(x, sr, a.win, a.hop, a.notch, fmax=a.fmax)
    fi = (f >= a.fmin) & (f <= a.fmax)
    ti = (t >= (a.tmin or 0)) & (t <= (a.tmax or t[-1]))
    dur = t[ti][-1] - t[ti][0]
    fig, ax = plt.subplots(figsize=(min(60, max(12, dur / 60)), 6))
    ax.pcolormesh(t[ti], f[fi], L[np.ix_(fi, ti)], shading="auto", cmap="magma",
                  vmin=0, vmax=np.percentile(L[np.ix_(fi, ti)], 99.7))
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("frequence (Hz)")
    ax.set_title(f"{os.path.basename(a.audio)} - cherche des courbes en S descendantes")
    fig.tight_layout()
    fig.savefig(a.output, dpi=110)
    print(f"spectrogramme -> {a.output}  (resolution {f[1]-f[0]:.2f} Hz, {t[1]-t[0]:.2f} s)")


# --------------------------------------------------------------------------- ridge
def track_ridge(f, t, L, fmin, fmax, tmin, tmax, max_slope, penalty):
    fi = (f >= fmin) & (f <= fmax)
    ti = (t >= tmin) & (t <= tmax)
    E = L[np.ix_(fi, ti)]
    ff, tt = f[fi], t[ti]
    df, dt = ff[1] - ff[0], tt[1] - tt[0]
    k = max(1, int(math.ceil(max_slope * dt / df)))
    F, T = E.shape
    idx = np.arange(F)
    acc = E[:, 0].copy()
    back = np.zeros((F, T), dtype=np.int32)
    for j in range(1, T):
        best = np.full(F, -np.inf)
        arg = np.zeros(F, dtype=np.int32)
        for s in range(-k, k + 1):
            sh = np.full(F, -np.inf)
            if s >= 0:
                sh[s:] = acc[:F - s] - penalty * abs(s)
            else:
                sh[:F + s] = acc[-s:] - penalty * abs(s)
            m = sh > best
            best[m] = sh[m]
            arg[m] = (idx - s)[m]
        acc = best + E[:, j]
        back[:, j] = arg
    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmax(acc))
    for j in range(T - 1, 0, -1):
        path[j - 1] = back[path[j], j]
    # interpolation parabolique du pic
    fout = np.empty(T)
    snr = np.empty(T)
    for j, i in enumerate(path):
        y0 = E[i, j]
        snr[j] = y0
        if 0 < i < F - 1:
            ym, yp = E[i - 1, j], E[i + 1, j]
            den = ym - 2 * y0 + yp
            d = 0.5 * (ym - yp) / den if den < 0 else 0.0
            fout[j] = ff[i] + np.clip(d, -0.5, 0.5) * df
        else:
            fout[j] = ff[i]
    return tt, fout, snr


def cmd_extract(a):
    x, sr = load_audio(a.audio, a.sr)
    f, t, L = compute_spectrogram(x, sr, a.win, a.hop, a.notch, fmax=a.fmax)
    tt, ff, snr = track_ridge(f, t, L, a.fmin, a.fmax, a.tmin, a.tmax, a.max_slope, a.penalty)
    keep = snr >= a.min_db
    df = pd.DataFrame({"t": tt, "f": ff, "snr_db": snr, "keep": keep})
    df.attrs["duration"] = len(x) / sr
    df.to_csv(a.output, index=False)
    with open(a.output + ".meta.json", "w") as fh:
        json.dump({"audio": a.audio, "duration": len(x) / sr}, fh)
    print(f"{keep.sum()}/{len(keep)} points gardes (snr >= {a.min_db} dB) -> {a.output}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fi = (f >= a.fmin) & (f <= a.fmax)
        ti = (t >= a.tmin) & (t <= a.tmax)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.pcolormesh(t[ti], f[fi], L[np.ix_(fi, ti)], shading="auto", cmap="magma", vmin=0)
        ax.plot(tt[keep], ff[keep], "c.", ms=3)
        ax.set_xlabel("temps (s)")
        ax.set_ylabel("Hz")
        fig.tight_layout()
        fig.savefig(a.output.rsplit(".", 1)[0] + "_ridge.png", dpi=110)


# --------------------------------------------------------------------------- fit
def doppler_model(tr, f0, v, d, tc, c, n_iter=12):
    """Trajectoire rectiligne a vitesse v, distance oblique minimale d,
    instant d'EMISSION au point le plus proche tc. tr = instants de reception."""
    te = tr - d / c
    for _ in range(n_iter):  # retard de propagation (point fixe, contractant car v<c)
        r = np.hypot(d, v * (te - tc))
        te = tr - r / c
    x = v * (te - tc)
    r = np.hypot(d, x)
    return f0 / (1.0 + (v / c) * x / r)


def fit_pass(t, f, c, p_init=None):
    fs = ndimage.median_filter(f, 9, mode="nearest")
    fmax, fmin = np.percentile(fs, 97), np.percentile(fs, 3)
    beta = np.clip((fmax - fmin) / (fmax + fmin), 0.05, 0.6)
    v0 = beta * c
    f00 = 2 * fmax * fmin / (fmax + fmin)
    slope = np.gradient(ndimage.uniform_filter1d(fs, 9), t)
    i = int(np.argmin(slope))
    best = None
    d_guess = -f00 * v0 ** 2 / (c * slope[i]) if slope[i] < 0 else 2000.0
    starts = [[f00, v0, d0, t[i] - d0 / c]
              for d0 in sorted({float(np.clip(d_guess, 100, 20000)), 300.0, 1000.0, 3000.0, 8000.0})]
    if p_init is not None:
        starts.insert(0, list(p_init))
        f00 = p_init[0]
    for p0 in starts:
        lo = [0.5 * f00, 15.0, 30.0, t.min() - 600]
        hi = [2.0 * f00, 320.0, 40000.0, t.max() + 600]
        p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        try:
            r = optimize.least_squares(lambda p: doppler_model(t, *p, c) - f, p0,
                                       bounds=(lo, hi), loss="soft_l1", f_scale=0.5)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    res = doppler_model(t, *p, c) - f
    return p, float(np.sqrt(np.mean(res ** 2)))


def speed_profile(t, f, c, p, n=31, lo=0.5, hi=2.0):
    """Profil de l'ajustement en vitesse : pour chaque vitesse fixee (de 0,5 a 2 fois la vitesse ajustee),
    meilleurs f0, distance et instant, et l'ecart obtenu. Une courbe courte ou bruitee laisse une large plage
    de vitesses compatibles ; la recherche teste alors chaque avion a SA vitesse, avec la distance qui va avec.
    Renvoie un dict de tableaux v, f0, d, tc, rms et le seuil d'ecart acceptable."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    f0, v0, d0, tc0 = (float(q) for q in p)
    vs = np.unique(np.clip(np.append(v0 * np.geomspace(lo, hi, n), v0), 20.0, 330.0))
    i0 = int(np.argmin(np.abs(vs - v0)))
    out = np.full((len(vs), 4), np.nan)
    lb = np.array([0.5 * f0, 30.0, t.min() - 900])
    ub = np.array([2.0 * f0, 40000.0, t.max() + 900])

    def fit_at(v, s):
        s = np.clip(s, lb + 1e-6, ub - 1e-6)
        r = optimize.least_squares(lambda q: doppler_model(t, q[0], v, q[1], q[2], c) - f, s, bounds=(lb, ub),
                                   loss="soft_l1", f_scale=0.5)
        return r.x, float(np.sqrt(np.mean((doppler_model(t, r.x[0], v, r.x[1], r.x[2], c) - f) ** 2)))

    for idx in (range(i0, len(vs)), range(i0 - 1, -1, -1)):      # par continuation depuis l'ajustement
        prev_v, prev = v0, np.array([f0, d0, tc0])
        for i in idx:
            v = vs[i]
            x, rms = min((fit_at(v, s) for s in (prev, np.array([prev[0], prev[1] * v / prev_v, prev[2]]))),
                         key=lambda z: z[1])
            out[i] = [rms, *x]
            prev_v, prev = v, x
    rmin = float(np.nanmin(out[:, 0]))
    return dict(v=vs, rms=out[:, 0], f0=out[:, 1], d=out[:, 2], tc=out[:, 3],
                seuil=rmin + max(0.3, 0.35 * rmin), pas=(hi / lo) ** (1.0 / (n - 1)))


def profile_range(prof):
    """Plage de vitesses (m/s) dont l'ecart reste sous le seuil."""
    ok = prof["rms"] <= prof["seuil"]
    if not ok.any():
        return np.nan, np.nan
    half = np.sqrt(prof.get("pas", 1.0))          # entre deux points de la grille, on ne sait pas : demi-pas
    return float(prof["v"][ok].min() / half), float(prof["v"][ok].max() * half)


def speed_range_kt(r):
    """Plage de vitesses (kt) compatibles avec la courbe d'un passage (dict de passage)."""
    try:
        lo, hi = profile_range(ev_profile(dict(r, c_ms=r.get("c_ms") or speed_of_sound(r.get("temp_c", 15)))))
    except Exception:  # noqa: BLE001
        return None
    return [round(lo / KT), round(hi / KT)] if np.isfinite(lo) else None


def ev_profile(ev):
    """Profil d'un passage (calcule une fois et garde en memoire)."""
    if "_prof" not in ev:
        p = (ev["f0_hz"], ev["v_ms"], ev["d_slant_m"], ev["t_cpa_emit_s"])
        ev["_prof"] = speed_profile(ev["t"], ev["f"], ev["c_ms"], p)
    return ev["_prof"]


def cmd_fit(a):
    c = speed_of_sound(a.temp_c)
    df = pd.read_csv(a.ridge)
    df = df[df["keep"]] if "keep" in df else df
    t, f = df["t"].to_numpy(), df["f"].to_numpy()
    meta = {}
    if os.path.exists(a.ridge + ".meta.json"):
        meta = json.load(open(a.ridge + ".meta.json"))
    (f0, v, d, tc), rms = fit_pass(t, f, c)
    # retire les points aberrants (saut sur une harmonique, bruit) puis re-ajuste
    res = np.abs(doppler_model(t, f0, v, d, tc, c) - f)
    thr = max(a.outlier_hz, 4 * 1.4826 * np.median(res))
    good = res < thr
    print(f"{(~good).sum()} points aberrants retires (> {thr:.2f} Hz)")
    t, f = t[good], f[good]
    (f0, v, d, tc), rms = fit_pass(t, f, c)
    out = dict(f0_hz=f0, v_ms=v, v_kt=v / KT, d_slant_m=d, t_cpa_emit_s=tc,
               t_cpa_rx_s=tc + d / c, rms_hz=rms, c_ms=c, temp_c=a.temp_c,
               duration_s=meta.get("duration", float(t.max())),
               t=t.tolist(), f=f.tolist())
    out["v_plage_kt"] = speed_range_kt(out)
    json.dump(out, open(a.output, "w"), indent=1)
    print(f"f0={f0:.2f} Hz  vitesse={v:.1f} m/s ({v/KT:.0f} kt)  distance min={d:.0f} m  "
          f"CPA recu a t={tc + d/c:.1f} s  residu={rms:.2f} Hz  -> {a.output}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, f, ".", ms=3, label="mesure")
    tm = np.linspace(t.min(), t.max(), 500)
    ax.plot(tm, doppler_model(tm, f0, v, d, tc, c), "r-", label="modele")
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("Hz")
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.output.rsplit(".", 1)[0] + "_fit.png", dpi=110)


# --------------------------------------------------------------------------- detection automatique
def detect_candidates(f, t, L, c, a):
    """Filtre adapte par gabarits Doppler. En frequence logarithmique, la forme d'une
    courbe ne depend que de beta=v/c et tau=d/v : f0 n'est qu'un decalage vertical.
    Chaque gabarit est donc correle a tout le spectrogramme d'un coup par FFT 2D."""
    import scipy.fft as sfft
    ds = max(1, int(round(a.det_hop / (t[1] - t[0]))))
    T2 = L.shape[1] // ds
    Ld = L[:, :T2 * ds].reshape(L.shape[0], T2, ds).mean(axis=2)
    td = t[:T2 * ds].reshape(T2, ds).mean(axis=1)
    hop = td[1] - td[0]
    lstep = a.log_step
    lf = np.arange(np.log(a.fmin), np.log(a.fmax), lstep)
    fi = np.clip(np.interp(np.exp(lf), f, np.arange(len(f))), 0, len(f) - 1.001)
    i0 = np.floor(fi).astype(int)
    w = (fi - i0)[:, None]
    E = Ld[i0] * (1 - w) + Ld[i0 + 1] * w
    E = E - np.median(E, axis=0, keepdims=True)    # retire les bruits large bande (vent, voitures, chocs)
    E = E / (1.4826 * np.median(np.abs(E), axis=1, keepdims=True) + 1e-6)
    E = ndimage.gaussian_filter1d(np.clip(E, -2, 5), 1.0, axis=0)
    E = (E - E.mean()).astype(np.float32)

    templates = []
    for b in np.arange(a.beta_min, a.beta_max + 1e-9, a.beta_step):
        for tau in np.geomspace(a.tau_min, a.tau_max, a.n_tau):
            v, d = b * c, tau * b * c
            span = float(np.clip(3.5 * tau, 25, 150))
            kk = np.arange(-int(span / hop), int(span / hop) + 1)
            g = doppler_model(kk * hop, 1.0, v, d, -d / c, c)
            dl = np.round(np.log(g) / lstep).astype(int)
            templates.append((float(b), float(tau), kk, dl))
    F, T = E.shape
    H = max(dl.max() - dl.min() + 1 for *_, dl in templates)
    W = max(len(kk) for _, _, kk, _ in templates)
    P, Q = sfft.next_fast_len(F + H), sfft.next_fast_len(T + W)
    FE = sfft.rfft2(E, s=(P, Q), workers=-1)
    Zbest = np.full((F, T), -np.inf, dtype=np.float32)
    Tbest = np.zeros((F, T), dtype=np.int16)
    for n, (b, tau, kk, dl) in enumerate(templates):
        Tm = np.zeros((P, Q), dtype=np.float32)
        Tm[dl % P, kk % Q] = 1.0
        S = sfft.irfft2(FE * np.conj(sfft.rfft2(Tm, workers=-1)), s=(P, Q), workers=-1)[:F, :T] / len(kk)
        med = np.median(S)
        Z = (S - med) / (1.4826 * np.median(np.abs(S - med)) + 1e-9)
        m = Z > Zbest
        Zbest[m] = Z[m]
        Tbest[m] = n
    mx = ndimage.maximum_filter(Zbest, size=(max(3, int(0.08 / lstep)), max(3, int(a.min_sep / hop))))
    pk = np.argwhere((Zbest == mx) & (Zbest > a.z_thresh))
    pk = pk[np.argsort(-Zbest[pk[:, 0], pk[:, 1]])][: a.max_candidates]
    dets = []
    for i, j in pk:
        b, tau, _, _ = templates[Tbest[i, j]]
        dets.append(dict(z=float(Zbest[i, j]), f0=float(np.exp(lf[i])), beta=b, tau=tau, t_rx=float(td[j])))
    return dets, (lf, td, Zbest)


def guided_extract(f, t, L, fn, tmin, tmax, tol):
    """Suit la crete dans un couloir etroit autour d'une courbe predite (evite les harmoniques)."""
    ti = np.where((t >= tmin) & (t <= tmax))[0]
    fp = fn(t[ti])
    df = f[1] - f[0]
    lo = np.clip(np.floor(fp * (1 - tol) / df).astype(int), 1, len(f) - 2)
    hi = np.clip(np.ceil(fp * (1 + tol) / df).astype(int), 1, len(f) - 2)
    ff = np.full(len(ti), np.nan)
    snr = np.full(len(ti), -np.inf)
    for n, j in enumerate(ti):
        if hi[n] <= lo[n]:
            continue
        i = lo[n] + int(np.argmax(L[lo[n]:hi[n] + 1, j]))
        y0, ym, yp = L[i, j], L[i - 1, j], L[i + 1, j]
        den = ym - 2 * y0 + yp
        dd = 0.5 * (ym - yp) / den if den < 0 else 0.0
        ff[n] = f[i] + np.clip(dd, -0.5, 0.5) * df
        snr[n] = y0
    return t[ti], ff, snr


def refine_detection(det, f, t, L, c, a, dur):
    v = det["beta"] * c
    d = det["tau"] * v
    p = np.array([det["f0"], v, d, det["t_rx"] - d / c])
    half = float(np.clip(5 * det["tau"], 40, 200))
    tmin, tmax = max(0.0, det["t_rx"] - half), min(dur, det["t_rx"] + half)
    for tol in (0.04, 0.02, 0.012):
        tt, ff, snr = guided_extract(f, t, L, lambda q: doppler_model(q, *p, c), tmin, tmax, tol)
        keep = snr >= a.min_db
        if keep.sum() < a.min_points:
            return None
        p, _ = fit_pass(tt[keep], ff[keep], c, p_init=p)
        res = np.abs(doppler_model(tt, *p, c) - ff)
        good = keep & (res < max(a.outlier_hz, 4 * 1.4826 * np.median(res[keep])))
        if good.sum() < a.min_points:
            return None
        p, rms = fit_pass(tt[good], ff[good], c, p_init=p)
    f0, v, d, tc = p
    beta = v / c
    span = ff[good].max() - ff[good].min()
    if rms > a.max_rms or span < 0.3 * (f0 / (1 - beta) - f0 / (1 + beta)):
        return None
    return dict(f0_hz=f0, v_ms=v, v_kt=v / KT, d_slant_m=d, t_cpa_emit_s=tc, t_cpa_rx_s=tc + d / c,
                rms_hz=rms, n_points=int(good.sum()), z=det["z"], c_ms=c, duration_s=dur,
                t=tt[good].tolist(), f=ff[good].tolist())


def _curve_vals(r, f, t, L, scale=1.0, tt=None):
    tt = np.asarray(r["t"]) if tt is None else tt
    fm = doppler_model(tt, r["f0_hz"], r["v_ms"], r["d_slant_m"], r["t_cpa_emit_s"], r["c_ms"]) * scale
    j = np.clip(np.searchsorted(t, tt), 0, len(t) - 1)
    i = np.clip(np.round(fm / (f[1] - f[0])).astype(int), 0, len(f) - 1)
    return L[i, j]


def curve_contrast(r, f, t, L):
    """Energie mediane (dB) sur la courbe moins celle de courbes temoins decalees en frequence."""
    on = np.median(_curve_vals(r, f, t, L))
    off = np.mean([np.median(_curve_vals(r, f, t, L, 1 + s)) for s in (-0.08, -0.06, -0.04, 0.04, 0.06, 0.08)])
    return float(on - off)


def mask_pass(r, f, t, L):
    tt = np.asarray(r["t"])
    tw = t[(t >= tt.min() - 30) & (t <= tt.max() + 30)]
    j = np.searchsorted(t, tw)
    fm = doppler_model(tw, r["f0_hz"], r["v_ms"], r["d_slant_m"], r["t_cpa_emit_s"], r["c_ms"])
    for ratio in (1 / 3, 1 / 2, 2 / 3, 1, 3 / 2, 2, 5 / 2, 3, 4, 5):
        lo = np.floor(fm * ratio * 0.975 / (f[1] - f[0])).astype(int)
        hi = np.ceil(fm * ratio * 1.025 / (f[1] - f[0])).astype(int)
        for jj, a0, b0 in zip(j, lo, hi):
            if a0 < len(f):
                L[a0:min(b0 + 1, len(f)), jj] = np.minimum(L[a0:min(b0 + 1, len(f)), jj], 0)


def energy_scores(Lm, f, t, c, beta, tau, tc_rx, f0s, K=1.5, step=2):
    """Score d'une courbe Doppler : energie le long de sa partie EN PENTE (|t - CPA| <= K tau),
    moins l'energie de courbes temoins decalees de +-5 % en frequence, fois sqrt(nombre de trames).
    Un bourdonnement plat ou en escalier ne peut pas imiter la partie centrale d'une courbe en S.
    Lm : spectrogramme deja passe au maximum glissant sur 3 bins de frequence (voir energy_search)."""
    v = beta * c
    d = tau * v
    jj = np.arange(np.searchsorted(t, tc_rx - K * tau), np.searchsorted(t, tc_rx + K * tau), step)
    jj = jj[(jj >= 0) & (jj < len(t))]
    if len(jj) < 6:
        return np.full(len(f0s), -1e9)
    g = doppler_model(t[jj], 1.0, v, d, tc_rx - d / c, c)
    df = f[1] - f[0]

    def en(scale):
        fi = np.clip(np.round(np.outer(f0s * scale, g) / df).astype(int), 1, len(f) - 2)
        return Lm[fi, jj].mean(axis=1)

    return (en(1.0) - 0.5 * (en(0.95) + en(1.05))) * np.sqrt(len(jj))


def energy_search(Lc, f, t, c, tc0, f0c, beta_min=0.12, beta_max=0.5):
    """Recherche grossiere puis fine de (vitesse, distance, instant, f0) maximisant energy_scores."""
    Lm = ndimage.maximum_filter1d(Lc, 3, axis=0, mode="nearest")   # calcule une fois, relu ~60 000 fois
    def grid(betas, taus, tcs, f0s):
        best = (-1e9, None)
        for b in betas:
            for ta in taus:
                for tc in tcs:
                    sc = energy_scores(Lm, f, t, c, b, ta, tc, f0s)
                    i = int(np.argmax(sc))
                    if sc[i] > best[0]:
                        best = (float(sc[i]), (b, ta, tc, f0s[i]))
        return best
    s, (b, ta, tc, f0) = grid(np.arange(beta_min, beta_max + 1e-9, 0.03), np.geomspace(4, 80, 10),
                              np.arange(tc0 - 15, tc0 + 15.1, 3),
                              f0c * np.exp(np.arange(np.log(0.6), np.log(1.6), 0.015)))
    s, (b, ta, tc, f0) = grid(np.arange(max(beta_min, b - 0.03), min(beta_max, b + 0.03) + 1e-9, 0.006),
                              ta * np.geomspace(0.8, 1.25, 7), np.arange(tc - 3, tc + 3.01, 0.5),
                              f0 * np.exp(np.arange(-0.03, 0.0301, 0.003)))
    return s, b, ta, tc, f0


_ES = {}


def _es_init(path, f, t, c):
    _ES.update(Lc=np.load(path, mmap_mode="r"), f=f, t=t, c=c)


def _es_job(job):
    return energy_search(_ES["Lc"], _ES["f"], _ES["t"], _ES["c"], *job)


def energy_searches(L, f, t, c, seeds, workers=1):
    """energy_search pour chaque groupe de candidats, en parallele si workers > 1 (le spectrogramme
    est partage via un fichier temporaire lu en memoire projetee, sans copie par processus)."""
    Lc = np.clip(L, -3, 15).astype(np.float32)
    jobs = [(float(d["t_rx"]), float(d["f0"])) for d in seeds]
    if workers <= 1 or len(jobs) < 3:
        return [energy_search(Lc, f, t, c, *j) for j in jobs]
    import multiprocessing as mp
    import shutil
    import tempfile
    from concurrent.futures import ProcessPoolExecutor
    tmp = tempfile.mkdtemp(prefix="doppler_")
    path = os.path.join(tmp, "spectre.npy")
    np.save(path, Lc)
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_es_init,
                                 initargs=(path, f, t, c)) as ex:
            return list(ex.map(_es_job, jobs))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def polish_pass(f, t, L, c, beta, tau, tc_rx, f0, dur, min_db=3.0, outlier_hz=1.0):
    """Ajustement final par moindres carres sur les points suivis pres de la partie centrale."""
    v = beta * c
    d = tau * v
    p = np.array([f0, v, d, tc_rx - d / c])
    g = tt = ff = None
    rms = np.inf
    for tol in (0.025, 0.015, 0.01):
        tq, tcr = p[2] / p[1], p[3] + p[2] / c
        tt, ff, snr = guided_extract(f, t, L, lambda q: doppler_model(q, *p, c),
                                     max(0.0, tcr - 1.5 * tq), min(dur, tcr + 1.5 * tq), tol)
        k = snr >= min_db
        if k.sum() < 15:
            return None
        p, _ = fit_pass(tt[k], ff[k], c, p_init=p)
        res = np.abs(doppler_model(tt, *p, c) - ff)
        g = k & (res < max(outlier_hz, 3 * 1.4826 * np.median(res[k])))
        if g.sum() < 15:
            return None
        p, rms = fit_pass(tt[g], ff[g], c, p_init=p)
    return p, rms, tt[g], ff[g]


def cmd_detect(a):
    c = speed_of_sound(a.temp_c)
    x, sr = load_audio(a.audio, a.sr)
    dur = len(x) / sr
    print(f"audio : {dur/60:.1f} min ; spectrogramme...")
    f, t, L = compute_spectrogram(x, sr, a.win, a.hop, a.notch, fmax=a.fmax * 1.6)
    print("recherche des courbes Doppler (filtre adapte)...")
    dets, _ = detect_candidates(f, t, L, c, a)
    print(f"{len(dets)} candidats bruts ; recherche fine par groupe d'instants...")
    # un seul ajustement par groupe de candidats proches dans le temps (meme evenement), du plus
    # fort au plus faible ; chaque passage accepte est efface du spectrogramme avec ses harmoniques
    Lw = L.copy()
    kept, seeds = [], []
    for det in sorted(dets, key=lambda d: -d["z"]):
        if not any(abs(det["t_rx"] - s0["t_rx"]) < 40 for s0 in seeds):
            seeds.append(det)
    # la recherche (le plus long) est independante d'un groupe a l'autre : on la repartit sur les coeurs
    searches = energy_searches(L, f, t, c, seeds, max(1, int(getattr(a, "workers", 1) or 1)))
    for det, (score, b, ta, tc, f0) in zip(seeds, searches):
        out = polish_pass(f, t, Lw, c, b, ta, tc, f0, dur, a.min_db, a.outlier_hz)
        if out is None:
            continue
        (f0, v, d, tce), rms, tt, ff = out
        if len(tt) < a.min_points or rms > a.max_rms:
            continue
        r = dict(f0_hz=f0, v_ms=v, v_kt=v / KT, d_slant_m=d, t_cpa_emit_s=tce, t_cpa_rx_s=tce + d / c,
                 rms_hz=rms, n_points=int(len(tt)), z=det["z"], c_ms=c, duration_s=dur,
                 t=tt.tolist(), f=ff.tolist())
        r["contrast_db"] = curve_contrast(r, f, t, Lw)
        if r["contrast_db"] < a.min_contrast:
            continue
        r["energy_score"] = float(score)
        r["v_plage_kt"] = speed_range_kt(r)
        # un vrai avion a helice donne une raie nette (fort contraste) bien decrite par le modele
        r["quality"] = r["contrast_db"] - 3.0 * rms
        kept.append(r)
        mask_pass(r, f, t, Lw)
    kept.sort(key=lambda r: r["t_cpa_rx_s"])
    if kept:
        print("suivi des raies (virages compris)...")
        add_ridges(kept, whiten_spectrogram(*compute_spectrogram(x, sr, 1.0, 0.25, fmax=1400)))
    os.makedirs(a.outdir, exist_ok=True)
    paths = []
    print(f"\n{len(kept)} passage(s) d'avion detecte(s) :")
    for n, r in enumerate(kept, 1):
        r["temp_c"] = a.temp_c
        pth = os.path.join(a.outdir, f"pass_{n:02d}.json")
        json.dump(r, open(pth, "w"), indent=1)
        paths.append(pth)
        print(f"  P{n:02d}  CPA t={r['t_cpa_rx_s']:7.1f} s  f0={r['f0_hz']:6.1f} Hz  v={r['v_ms']:5.1f} m/s "
              f"({r['v_kt']:3.0f} kt)  d={r['d_slant_m']:6.0f} m  residu={r['rms_hz']:.2f} Hz  "
              f"contraste={r['contrast_db']:.1f} dB  -> {pth}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fi = (f >= a.fmin) & (f <= a.fmax)
    fig, ax = plt.subplots(figsize=(min(60, max(12, dur / 60)), 6))
    ax.pcolormesh(t, f[fi], L[fi], shading="auto", cmap="magma", vmin=0,
                  vmax=np.percentile(L[fi], 99.7))
    for n, r in enumerate(kept, 1):
        tm = np.asarray(r["t"])
        ax.plot(tm, doppler_model(tm, r["f0_hz"], r["v_ms"], r["d_slant_m"], r["t_cpa_emit_s"], c), "c--", lw=0.8, alpha=0.7)
        ax.text(r["t_cpa_rx_s"], r["f0_hz"] * 1.08, f"P{n:02d}", color="c", fontsize=9)
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("Hz")
    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "detections.png"), dpi=110)
    print(f"apercu -> {os.path.join(a.outdir, 'detections.png')}")
    return paths, kept


def cmd_auto(a):
    paths, kept = cmd_detect(a)
    if not (a.tracks and a.start):
        print("\n(ajoute --tracks et --start pour enchainer sur la localisation)")
        return
    if len(paths) == 0:
        sys.exit("aucun passage detecte : baisse --z-thresh ou verifie l'audio")
    order = sorted(range(len(kept)), key=lambda i: -kept[i]["quality"])[: a.use]
    a.passes = [paths[i] for i in sorted(order)]
    if len(a.passes) < 2:
        print("! un seul passage : il restera une ambiguite miroir")
    print(f"\nlocalisation avec {', '.join(os.path.basename(p) for p in a.passes)}\n")
    cmd_locate(a)


# --------------------------------------------------------------------------- traces ADS-B
def _pick(cols, *names):
    for n in names:
        if n in cols:
            return n
    return None


def merge_altitudes(out, geoid_n=0.0):
    """Altitude finale (m, ~ niveau de la mer) : GPS quand elle existe ; sinon barometrique
    corrigee de l'ecart baro-GPS observe (par avion, sinon mediane de tous les avions :
    cet ecart vient surtout de la meteo du jour, commune a la region)."""
    both = out["geo"].notna() & out["baro"].notna()
    has_geo = out["geo"].notna().any()
    off = (out["geo"] - out["baro"])[both]
    per = off.groupby(out.loc[both, "icao"]).median()
    glob = float(per.median()) if len(per) else 0.0
    corr = out["icao"].map(per).fillna(glob)
    alt = out["geo"].where(out["geo"].notna(), out["baro"] + corr)
    if has_geo:
        alt = alt - geoid_n            # hauteur ellipsoidale -> altitude (meme reference que le relief)
    n = len(out)
    if n:
        print(f"altitude : {100 * out['geo'].notna().mean():.0f} % des points avec GPS"
              + (f", ecart baro-GPS median {-glob:+.0f} m (corrige)" if len(per) else "")
              + (f", ondulation du geoide {geoid_n:+.0f} m" if has_geo and geoid_n else "")
              + ("" if has_geo else " -> barometrique seule (non corrigee)"))
    out = out.assign(alt=alt)
    return out.dropna(subset=["alt"])


# avions a helice et helicopteres (codes OACI) : ce sont eux qui emettent une raie tonale nette
PROP_TYPES = set("""PC12 PC6T PC7 PC9 PC21 B350 B190 BE20 BE30 BE9L BE9T BE10 BE99 BE19 BE23 BE24 BE33 BE35 BE36
BE55 BE58 BE60 BE76 BE77 BE95 C208 C425 C441 C406 C404 C402 C414 C421 C340 C310 C303 C150 C152 C162 C170 C172
C175 C177 C180 C182 C185 C195 C205 C206 C207 C210 C72R C77R C82R P210 T206 T210 DHC2 DHC3 DH2T DH3T DHC6 DHC7
DH8A DH8B DH8C DH8D AT43 AT45 AT72 AT73 AT75 AT76 AT3T AT5T AT6T AT8T SF34 SW4 E120 JS31 JS32 JS41 D328 F27 F50
SB20 P180 PAY1 PAY2 PAY3 PAY4 PA42 PA31 PA34 PA44 PA23 PA27 PA30 PA32 PA46 P46T PA28 P28A P28B P28R P28T PA24
PA18 PA22 PA20 PA38 TBM7 TBM8 TBM9 M600 MU2 AC90 AC95 AC11 AC50 AC6L AC68 KODI EPIC C27J C130 CN35 C212 BN2P
BN2T TRIS GA8 SR20 SR22 S22T DA40 DA42 DA62 DA20 M20P M20T RV6 RV7 RV8 RV10 RV14 AA5 AA1 LA4 COL3 COL4 LNC2 LNC4
CH7A CH7B AEST T6 T34 G2CA AN26 AN28 L188 E110 C337 P68 BE18 DC3 C46 S2T CL2T CL415 TEX2 PC24X
R22 R44 R66 B06 B06T B407 B412 B429 B430 B505 EC20 EC25 EC30 EC35 EC45 EC55 EC75 EC130 AS50 AS55 AS65 AS32 A109
A119 A139 A169 A189 S76 S92 H60 UH1 H500 MD52 MD60 B47G EN28 EN48 H269 S300 BK17""".split())


def track_files(path):
    """Fichiers de traces designes par --tracks : un CSV, un .parquet, un dossier de .parquet,
    ou une liste (.lst, un chemin par ligne) preparee par l'application."""
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True))
    if path.endswith(".lst"):
        return [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    return [path]


def iter_track_chunks(path, t0=None, t1=None, bbox=None):
    """Blocs de traces (DataFrame). Les Parquet ne sont lus que sur la fenetre et la zone demandees."""
    for f in track_files(path):
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq
            flt = []
            if t0 is not None:
                flt += [("time", ">=", float(t0)), ("time", "<=", float(t1))]
            if bbox:
                flt += [("lat", ">=", float(min(bbox[0], bbox[2]))), ("lat", "<=", float(max(bbox[0], bbox[2]))),
                        ("lon", ">=", float(min(bbox[1], bbox[3]))), ("lon", "<=", float(max(bbox[1], bbox[3])))]
            df = pq.read_table(f, filters=flt or None).to_pandas()
            if len(df):
                yield df
        else:
            yield from pd.read_csv(f, chunksize=2_000_000, low_memory=False)


def load_tracks(path, t0=None, t1=None, bbox=None, types=None, geoid_n=0.0, gs_range=None, max_alt=None):
    """Lecture par blocs (fichiers de plusieurs Go) avec filtres appliques au vol :
    fenetre temporelle, zone, types, et si fournis vitesse sol (m/s) et altitude max (m)."""
    parts, meta, index = [], {}, {}
    for df in iter_track_chunks(path, t0, t1, bbox):
        out = _norm_chunk(df, set(df.columns), path)
        if t0 is not None:
            out = out[(out.t >= t0) & (out.t <= t1)]
        if bbox:
            la1, lo1, la2, lo2 = bbox
            out = out[(out.lat >= min(la1, la2)) & (out.lat <= max(la1, la2)) &
                      (out.lon >= min(lo1, lo2)) & (out.lon <= max(lo1, lo2))]
        if gs_range:
            out = out[out.gs.isna() | ((out.gs >= gs_range[0]) & (out.gs <= gs_range[1]))]
        if max_alt:
            low = np.fmin(out.geo.to_numpy(), out.baro.to_numpy())
            out = out[np.isnan(low) | (low <= max_alt)]
        if types == "props":   # types inconnus gardes (souvent des petits avions)
            ty = out["type"].fillna("").str.upper()
            out = out[ty.isin(PROP_TYPES) | ty.isin(["", "NAN"])]
        elif types:
            out = out[out["type"].str.upper().isin([x.upper() for x in types])]
        # compaction memoire : un code entier par avion, indicatif/type gardes une seule fois
        for icao, cs, ty in zip(out["icao"], out["callsign"], out["type"]):
            m = meta.setdefault(icao, ["", ""])
            if not m[0] and isinstance(cs, str) and cs and cs.lower() != "nan":
                m[0] = cs
            if not m[1] and isinstance(ty, str) and ty and ty.lower() != "nan":
                m[1] = ty
        codes = out["icao"].map(lambda k: index.setdefault(k, len(index))).astype(np.int32)
        parts.append(pd.DataFrame({"t": out["t"].to_numpy(), "code": codes.to_numpy(),
                                   **{c: out[c].to_numpy(np.float32) for c in ("lat", "lon", "geo", "baro", "gs", "trk")}}))
    out = pd.concat(parts, ignore_index=True)
    del parts
    names = {v: k for k, v in index.items()}
    out["icao"] = out["code"].map(names)
    return _finish_tracks(out, meta, geoid_n)


def _norm_chunk(df, cols, path):
    ct = _pick(cols, "time", "timestamp", "t", "ts")
    ci = _pick(cols, "icao24", "icao", "hex", "aircraft_id", "fr24_id")
    cla, clo = _pick(cols, "lat", "latitude"), _pick(cols, "lon", "lng", "longitude")
    if not all([ct, ci, cla, clo]):
        sys.exit(f"colonnes introuvables dans {path} : besoin de time, icao24, lat, lon")
    if np.issubdtype(df[ct].dtype, np.number):
        tt = df[ct].astype(float).to_numpy()
        if np.nanmedian(tt) > 1e12:
            tt = tt / 1000.0
    else:
        tt = pd.to_datetime(df[ct], utc=True).astype("int64").to_numpy() / 1e9
    out = pd.DataFrame({"t": tt, "icao": df[ci].astype(str).str.lower(),
                        "lat": df[cla].astype(float), "lon": df[clo].astype(float)})
    # altitude : GPS/geometrique (ellipsoide WGS84) en priorite, barometrique en secours
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    if (c := _pick(cols, "alt_geom_m", "geoaltitude", "geo_altitude")):
        out["geo"] = num(c)
    elif (c := _pick(cols, "alt_geom_ft", "alt_geom")):
        out["geo"] = num(c) * FT
    else:
        out["geo"] = np.nan
    if (c := _pick(cols, "alt_baro_m", "baroaltitude", "baro_altitude", "alt_m")):
        out["baro"] = num(c)
    elif (c := _pick(cols, "alt_baro_ft", "alt_ft", "altitude", "alt_baro")):
        out["baro"] = num(c) * FT
    else:
        out["baro"] = np.nan
    if out["geo"].isna().all() and out["baro"].isna().all():
        sys.exit("colonne d'altitude introuvable (alt_geom_ft, geoaltitude, alt_baro_ft, baroaltitude, alt_ft...)")
    # vitesse sol
    if (c := _pick(cols, "gs_ms", "velocity")):
        out["gs"] = pd.to_numeric(df[c], errors="coerce")
    elif (c := _pick(cols, "gs_kt", "gs", "ground_speed", "groundspeed", "speed")):
        out["gs"] = pd.to_numeric(df[c], errors="coerce") * KT
    else:
        out["gs"] = np.nan
    c = _pick(cols, "track_deg", "track", "true_track", "heading", "direction")
    out["trk"] = pd.to_numeric(df[c], errors="coerce") if c else np.nan
    c = _pick(cols, "callsign", "flight")
    out["callsign"] = df[c].fillna("").astype(str).str.strip() if c else ""
    c = _pick(cols, "type", "aircraft_type", "typecode", "t")
    out["type"] = df[c].fillna("").astype(str) if (c and c != ct) else ""
    return out.dropna(subset=["t", "lat", "lon"])


def _finish_tracks(out, meta, geoid_n):
    out = merge_altitudes(out, geoid_n)
    tracks = []
    for icao, g in out.groupby("icao"):
        g = g.sort_values("t").drop_duplicates("t")
        if len(g) >= 3:
            tr = Track(icao, g)
            tr.callsign, tr.type = meta.get(icao, ["", ""])
            tracks.append(tr)
    return tracks


class Track:
    def __init__(self, icao, g):
        self.icao = icao
        self.callsign, self.type = "", ""
        self.t = g["t"].to_numpy(float)
        self.lat = g["lat"].to_numpy(float)
        self.lon = g["lon"].to_numpy(float)
        self.alt = g["alt"].to_numpy(float)
        # vitesse/cap : ADS-B si dispo, sinon derive des positions
        x, y = to_enu(self.lat, self.lon, self.lat[0], self.lon[0])
        vx_d, vy_d = np.gradient(x, self.t), np.gradient(y, self.t)
        gs = np.array(g["gs"], dtype=float)
        trk = np.array(g["trk"], dtype=float)
        bad = ~np.isfinite(gs) | ~np.isfinite(trk)
        gs[bad] = np.hypot(vx_d, vy_d)[bad]
        trk[bad] = np.degrees(np.arctan2(vx_d, vy_d))[bad] % 360
        self.gs = gs
        self.trk_u = np.degrees(np.unwrap(np.radians(trk)))
        self.vz = np.gradient(self.alt, self.t)

    def valid(self, tq, max_gap=90.0):
        tq = np.asarray(tq)
        n = len(self.t)
        i = np.clip(np.searchsorted(self.t, tq, side="right"), 1, n - 1)
        return (tq >= self.t[0]) & (tq <= self.t[-1]) & (self.t[i] - self.t[i - 1] <= max_gap)

    def state(self, tq):
        ip = lambda y: np.interp(tq, self.t, y)
        return ip(self.lat), ip(self.lon), ip(self.alt), ip(self.gs), ip(self.trk_u) % 360

    def enu(self, lat0, lon0, ground):
        x, y = to_enu(self.lat, self.lon, lat0, lon0)
        return x, y, self.alt - ground


def to_enu(lat, lon, lat0, lon0):
    x = R_EARTH * np.cos(np.radians(lat0)) * np.radians(np.asarray(lon) - lon0)
    y = R_EARTH * np.radians(np.asarray(lat) - lat0)
    return x, y


def from_enu(x, y, lat0, lon0):
    lat = lat0 + np.degrees(np.asarray(y) / R_EARTH)
    lon = lon0 + np.degrees(np.asarray(x) / (R_EARTH * np.cos(np.radians(lat0))))
    return lat, lon


def latlon_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[R_EARTH * np.cos(la) * np.cos(lo), R_EARTH * np.cos(la) * np.sin(lo), R_EARTH * np.sin(la)]


# --------------------------------------------------------------------------- locate
def predict_rms(ev, tr, Ox, Oy, t_abs, lat0, lon0, ground, c, max_pts=80):
    """RMS (Hz) entre la courbe mesuree et la courbe predite pour chaque observateur."""
    t = np.asarray(ev["t"])
    f = np.asarray(ev["f"])
    if len(t) > max_pts:
        sel = np.linspace(0, len(t) - 1, max_pts).astype(int)
        t, f = t[sel], f[sel]
    px, py, pz = tr.enu(lat0, lon0, ground)
    trk = np.radians(tr.trk_u)
    vx_t, vy_t = tr.gs * np.sin(trk), tr.gs * np.cos(trk)
    t_abs = np.atleast_1d(np.asarray(t_abs, dtype=float))
    tq = t_abs[:, None] + t[None, :]              # (1 ou N, M) instants de reception
    Ox, Oy = Ox[:, None], Oy[:, None]             # (N,1)
    ip = lambda tt, y: np.interp(tt, tr.t, y)
    te = np.broadcast_to(tq, (Ox.shape[0], len(t))).copy()
    ce = c
    for it in range(8):
        dx, dy, dz = Ox - ip(te, px), Oy - ip(te, py), -ip(te, pz)
        if it == 0:         # la hauteur varie peu pendant le trajet du son : calculee une fois
            ce = path_sound_speed(c, -dz)
        te = tq - np.sqrt(dx * dx + dy * dy + dz * dz) / ce
    dx, dy, dz = Ox - ip(te, px), Oy - ip(te, py), -ip(te, pz)
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    vr = (ip(te, vx_t) * dx + ip(te, vy_t) * dy + ip(te, tr.vz) * dz) / r  # >0 : s'approche
    g = ce / (ce - vr)
    f0 = (g * f).sum(1) / (g * g).sum(1)
    rms = np.sqrt(np.mean((f[None, :] - f0[:, None] * g) ** 2, axis=1))
    ok = tr.valid(te).mean(axis=1) > 0.8
    return np.where(ok, rms, np.inf), f0


def refine(cand, events, tracks, t_start, a):
    lat0, lon0, off0, ks = cand["lat"], cand["lon"], cand["offset"], cand["tracks"]
    ground = cand.get("ground", 0.0)
    c = events[0]["c_ms"]

    def total(Ox, Oy, off):
        acc = np.zeros(len(Ox))
        for ev, k in zip(events, ks):
            rms, _ = predict_rms(ev, tracks[k], Ox, Oy, t_start + off, lat0, lon0, ground, c)
            acc += rms ** 2
        return np.sqrt(acc / len(events))

    best = (np.inf, 0, 0, off0)
    # passe grossiere
    g = np.arange(-a.refine_km * 1000, a.refine_km * 1000 + 1, a.refine_step)
    X, Y = np.meshgrid(g, g)
    X, Y = X.ravel(), Y.ravel()
    step_t = 3.0
    for off in off0 + np.array([-2 * step_t, -step_t, 0, step_t, 2 * step_t]):   # le pre-classement peut decaler l heure de 4 s
        s = total(X, Y, off)
        i = int(np.argmin(s))
        if s[i] < best[0]:
            best = (s[i], X[i], Y[i], off)
    # passe fine (position + decalage temporel)
    g = np.arange(-2 * a.refine_step, 2 * a.refine_step + 1, a.refine_step / 8)
    X, Y = np.meshgrid(g, g)
    X, Y = X.ravel() + best[1], Y.ravel() + best[2]
    off_c = best[3]
    for off in off_c + np.arange(-step_t, step_t + 0.01, 1.0):
        s = total(X, Y, off)
        i = int(np.argmin(s))
        if s[i] < best[0]:
            best = (s[i], X[i], Y[i], off)
    la, lo = from_enu(best[1], best[2], lat0, lon0)
    return dict(score_hz=float(best[0]), lat=float(la), lon=float(lo), offset=float(best[3]), tracks=ks,
                ground=float(ground))


class NearIndex:
    """Positions de tous les avions echantillonnees toutes les 60 s, triees par temps : permet de
    trouver en une operation vectorisee les avions passes pres d'un lieu pendant une periode."""

    def __init__(self, tracks, step=60.0):
        ts, la, lo, ks = [], [], [], []
        for k, tr in enumerate(tracks):
            tq = np.append(np.arange(tr.t[0], tr.t[-1], step), tr.t[-1])
            ts.append(tq)
            la.append(np.interp(tq, tr.t, tr.lat))
            lo.append(np.interp(tq, tr.t, tr.lon))
            ks.append(np.full(len(tq), k, dtype=np.int32))
        ts = np.concatenate(ts) if ts else np.zeros(0)
        order = np.argsort(ts)
        self.t, self.step = ts[order], step
        self.lat = np.concatenate(la)[order] if la else ts
        self.lon = np.concatenate(lo)[order] if lo else ts
        self.k = np.concatenate(ks)[order] if ks else ts.astype(np.int32)

    def near(self, t0, t1, lat, lon, radius_m):
        i0, i1 = np.searchsorted(self.t, [t0 - self.step, t1 + self.step])
        dlat = (radius_m + 300.0 * self.step) / 111200.0     # un avion parcourt jusqu'a ~300 m/s
        dlon = dlat / max(0.2, math.cos(math.radians(lat)))
        m = (np.abs(self.lat[i0:i1] - lat) < dlat) & (np.abs(self.lon[i0:i1] - lon) < dlon)
        return np.unique(self.k[i0:i1][m])


def silence_check(res, events, tracks, t_start, a, near=None):
    """Avions plus proches que les passages detectes mais absents de l'audio."""
    dur = max(ev["duration_s"] for ev in events)
    dmin_ev = min(ev["d_slant_m"] for ev in events)
    t0 = t_start + res["offset"]
    tq = np.arange(t0, t0 + dur, 5.0)
    used = {tracks[k].icao for k in res["tracks"]}
    loud = []
    subset = tracks if near is None else [tracks[k] for k in
                                          near.near(t0, t0 + dur, res["lat"], res["lon"], dmin_ev * a.silence_factor)]
    for tr in subset:
        if tr.icao in used:
            continue
        m = tr.valid(tq)
        if not m.any():
            continue
        x, y, z = tr.enu(res["lat"], res["lon"], res["ground"])
        px, py, pz = (np.interp(tq[m], tr.t, q) for q in (x, y, z))
        dmin = np.sqrt(px ** 2 + py ** 2 + pz ** 2).min()
        if dmin < dmin_ev * a.silence_factor:
            d_all = np.sqrt(px ** 2 + py ** 2 + pz ** 2)
            t_rec = tq[m][int(np.argmin(d_all))] - t0          # moment du plus pres, en temps de l'enregistrement
            if any(abs(t_rec - h) < 60 for h in getattr(a, "heard_t", [])):
                continue                                        # on l'entend : un autre passage detecte a ce moment
            loud.append(f"{tr.icao}/{tr.callsign or '?'}@{dmin:.0f}m")
    return loud


def _ssl_contexts():
    """Contextes TLS a essayer dans l'ordre : Python par defaut, magasin de certificats du
    systeme (truststore : marche derriere un proxy d'entreprise), puis certifi a jour."""
    import ssl
    ctxs = [None]
    try:
        import truststore
        ctxs.append(truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
    except Exception:
        pass
    try:
        import certifi
        ctxs.append(ssl.create_default_context(cafile=certifi.where()))
    except Exception:
        pass
    return ctxs


def http_open(req, timeout=30):
    """urllib.request.urlopen qui reessaie avec d'autres certificats en cas d'erreur TLS."""
    import ssl
    import urllib.error
    import urllib.request
    last = None
    for ctx in _ssl_contexts():
        try:
            return urllib.request.urlopen(req, timeout=timeout, context=ctx)
        except urllib.error.URLError as e:
            if isinstance(e.reason, ssl.SSLError):
                last = e
                continue
            raise
    raise urllib.error.URLError(
        f"{last.reason} -- verifie l'heure de ton PC ; sur un reseau d'entreprise, "
        "essaie depuis un autre reseau ou fais `pip install --upgrade certifi truststore`")


def fetch_elevations(lats, lons):
    """Altitude du sol (m) via l'API Open-Meteo (Copernicus DEM GLO-90, 90 m). None si hors ligne."""
    out = []
    for i in range(0, len(lats), 100):
        la = ",".join(f"{v:.5f}" for v in lats[i:i + 100])
        lo = ",".join(f"{v:.5f}" for v in lons[i:i + 100])
        url = f"https://api.open-meteo.com/v1/elevation?latitude={la}&longitude={lo}"
        for attempt in range(3):
            try:
                with http_open(url, timeout=20) as r:
                    out += json.load(r)["elevation"]
                break
            except Exception as e:
                if attempt < 2 and "429" in str(e):   # limite de debit : on patiente puis on reessaie
                    import time
                    time.sleep(5 * (attempt + 1))
                    continue
                print(f"! altitude du sol indisponible ({e}) : sol = 0 m (ou passe --ground-elev)")
                return None
    return np.array(out, dtype=float)


def event_candidates(ev, tracks, t_start, a):
    """Pour chaque avion et chaque instant ou sa vitesse colle au passage, les 2 points du sol
    (de part et d'autre de sa route) a la bonne distance, avec l'heure de debut correspondante."""
    c, d, v, tce = ev["c_ms"], ev["d_slant_m"], ev["v_ms"], ev["t_cpa_emit_s"]
    prof = ev_profile(ev) if getattr(a, "use_profile", True) else None
    if prof is not None:
        okp = prof["rms"] <= prof["seuil"]
        pv, pd_, ptc = prof["v"][okp], prof["d"][okp], prof["tc"][okp]
        v_lo = min(v * (1 - a.speed_tol), pv.min() if okp.any() else v)
        v_hi = max(v * (1 + a.speed_tol), pv.max() if okp.any() else v)
        tc_lo, tc_hi = min(tce, *(ptc if okp.any() else [tce])), max(tce, *(ptc if okp.any() else [tce]))
    else:
        okp = np.zeros(0, bool)
        v_lo, v_hi, tc_lo, tc_hi = v * (1 - a.speed_tol), v * (1 + a.speed_tol), tce, tce
    # fenetre elargie au profil, par multiples du pas : la grille reste ancree sur l'instant ajuste
    ext_lo = np.ceil(max(tce - tc_lo, 0.0) / a.offset_step) * a.offset_step
    ext_hi = np.ceil(max(tc_hi - tce, 0.0) / a.offset_step) * a.offset_step
    lo_t, hi_t = t_start - a.start_uncert + tce - ext_lo, t_start + a.start_uncert + tce + ext_hi
    g0 = a.ground_elev or 0.0
    out = {"lat": [], "lon": [], "off": [], "k": []}
    for k, tr in enumerate(tracks):
        t0, t1 = max(tr.t[0], lo_t), min(tr.t[-1], hi_t)
        # vitesse « apparente » : celle que l'ajustement (a c du sol) donnerait pour cet avion
        if t1 < t0 or not np.any((tr.gs * 1.06 > v_lo) & (tr.gs * 0.94 < v_hi)):
            continue
        te = np.arange(t0, t1 + a.offset_step / 2, a.offset_step)
        lat, lon, alt, gs, trk = tr.state(te)
        h = alt - g0
        ce = path_sound_speed(c, h)
        v_app = gs * c / ce
        near_fit = np.abs(v_app - v) < a.speed_tol * v              # regle d'origine
        d_app = np.full(len(te), d)
        tc_use = np.full(len(te), tce)
        if okp.any():                                                # avion compatible avec le profil
            # le profil ne fait qu'AJOUTER les avions que la regle d'origine rejette (vitesse mal ajustee) ;
            # ceux qu'elle accepte gardent exactement les hypotheses d'avant
            in_prof = (v_app >= pv.min()) & (v_app <= pv.max()) & ~near_fit
            d_app = np.where(in_prof, np.interp(v_app, pv, pd_), d_app)
            tc_use = np.where(in_prof, np.interp(v_app, pv, ptc), tc_use)
        else:
            in_prof = np.zeros(len(te), bool)
        d_true = d_app * ce / c                                     # distance reelle (le fit l'a vue a c du sol)
        m = tr.valid(te) & (near_fit | in_prof) & (h < d_true * (1 + a.dist_tol)) & (h > -50)
        # l'instant de passage depend de la vitesse : on ne garde que les echantillons ou l'avion est au plus pres
        m &= (te >= t_start - a.start_uncert + tc_use) & (te <= t_start + a.start_uncert + tc_use)
        if not m.any():
            continue
        s = np.sqrt(np.maximum(d_true[m] ** 2 - h[m] ** 2, 0.0))
        for side in (90.0, -90.0):
            b = np.radians(trk[m] + side)
            out["lat"].append(lat[m] + np.degrees(s * np.cos(b) / R_EARTH))
            out["lon"].append(lon[m] + np.degrees(s * np.sin(b) / (R_EARTH * np.cos(np.radians(lat[m])))))
            off = te[m] - tc_use[m] - t_start
            # meme grille que la regle d'origine (pas de offset_step) : l'affinage avance par pas de 1 s
            out["off"].append(np.where(in_prof[m], np.round(off / a.offset_step) * a.offset_step, off))
            out["k"].append(np.full(int(m.sum()), k))
    return {key: (np.concatenate(v_) if v_ else np.array([])) for key, v_ in out.items()}


def broadband_envelope(path, sr=4000):
    """Niveau large bande (300-1800 Hz) de l'audio, en dB relatifs, toutes les 0,5 s."""
    x, sr = load_audio(path, sr)
    f, t, L = compute_spectrogram(x, sr, 1.0, 0.5, fmax=1900)
    env = np.median(L[(f > 300) & (f < 1800)], axis=0)
    return t, np.convolve(env, np.ones(9) / 9, "same")


def broadband_check(results, a, t_start, dur, c):
    """Controle independant des raies : les avions (jets compris) passes pres du candidat
    doivent coincider avec des bouffees de bruit large bande dans l'audio. Renvoie un score z
    (ecart au niveau obtenu en decalant les passages au hasard dans le temps)."""
    t_env, env = broadband_envelope(a.audio)
    boxes = [(r["lat"] - 0.06, r["lat"] + 0.06, r["lon"] - 0.08, r["lon"] + 0.08,
              t_start + r["offset"] - 120, t_start + r["offset"] + dur + 120) for r in results]
    parts = []
    lat_lo = min(b[0] for b in boxes)
    lat_hi = max(b[1] for b in boxes)
    lon_lo = min(b[2] for b in boxes)
    lon_hi = max(b[3] for b in boxes)
    for df in iter_track_chunks(a.tracks, min(b[4] for b in boxes), max(b[5] for b in boxes),
                                (lat_lo, lon_lo, lat_hi, lon_hi)):
        out = _norm_chunk(df, set(df.columns), a.tracks)
        m = np.zeros(len(out), bool)
        for la1, la2, lo1, lo2, t1, t2 in boxes:
            m |= (out.lat.between(la1, la2) & out.lon.between(lo1, lo2) & out.t.between(t1, t2)).to_numpy()
        parts.append(out[m])
    near = pd.concat(parts)
    near["alt"] = near["geo"].fillna(near["baro"])
    rng = np.random.default_rng(0)
    for r in results:
        t0 = t_start + r["offset"]
        g = near[near.t.between(t0 - 120, t0 + dur + 120) & ~near.icao.isin(r.get("icaos", []))]
        x, y = to_enu(g.lat.to_numpy(), g.lon.to_numpy(), r["lat"], r["lon"])
        sl = np.sqrt(x ** 2 + y ** 2 + (g.alt.to_numpy() - r["ground"]) ** 2)
        g = g.assign(sl=sl)
        arr = [row.t - t0 + row.sl / c for _, row in g.loc[g.groupby("icao").sl.idxmin()].iterrows()
               if row.sl < a.bb_radius] if len(g) else []
        arr = [v for v in arr if 0 <= v <= dur]
        if len(arr) < a.bb_min:          # trop peu d'avions pour un test significatif
            r["bb_z"], r["bb_n"] = 0.0, 0
            continue
        def level(times):
            m = np.zeros(len(t_env), bool)
            for tj in times:
                m |= np.abs(t_env - tj) < 15
            return env[m].mean()
        ctrl = [level([(v + sh) % dur for v in arr]) for sh in rng.uniform(60, dur - 60, 200)]
        r["bb_z"] = float((level(arr) - np.mean(ctrl)) / (np.std(ctrl) + 1e-6))
        r["bb_n"] = len(arr)


def prescore(cands, events, tracks, t_start, half=1200, step=600, dts=(-4.0, 0.0, 4.0), max_pts=30):
    """Classement rapide des hypotheses. Le point d'une hypothese brute est souvent decale d'1 a 2 km
    du vrai lieu : on teste donc une petite grille (5 x 5 points espaces de 600 m, 3 decalages d'heure)
    autour de chacune, et on garde son meilleur point comme depart de l'affinage.
    Calcul groupe par avion et par case de ~20 km pour rester vectorise."""
    print(f"pre-classement de {len(cands)} hypotheses (grille de {2 * half / 1000:.1f} km autour de chacune)...")
    c = events[0]["c_ms"]
    g = np.arange(-half, half + 1, step)
    GX, GY = np.meshgrid(g, g)
    GX, GY = GX.ravel(), GY.ravel()
    DT = np.asarray(dts, dtype=float)
    nG, nT = len(GX), len(DT)
    lat = np.array([r["lat"] for r in cands])
    lon = np.array([r["lon"] for r in cands])
    off = np.array([r["offset"] for r in cands])
    S = np.zeros((len(cands), nG * nT))
    for e, ev in enumerate(events):
        ks = np.array([r["tracks"][e] for r in cands])
        key = pd.DataFrame({"k": ks, "a": np.round(lat * 5), "b": np.round(lon * 5)})
        for _, idx in key.groupby(["k", "a", "b"]).indices.items():
            lat0, lon0 = lat[idx[0]], lon[idx[0]]
            x, y = to_enu(lat[idx], lon[idx], lat0, lon0)
            shape = (len(idx), nG, nT)
            ox = np.broadcast_to(np.asarray(x)[:, None, None] + GX[None, :, None], shape).ravel()
            oy = np.broadcast_to(np.asarray(y)[:, None, None] + GY[None, :, None], shape).ravel()
            ot = np.broadcast_to(off[idx][:, None, None] + DT[None, None, :], shape).ravel()
            rms, _ = predict_rms(ev, tracks[ks[idx[0]]], ox, oy, t_start + ot, lat0, lon0, 0.0, c, max_pts=max_pts)
            S[idx] += (rms ** 2).reshape(len(idx), nG * nT)
    best_i = S.argmin(axis=1)
    best = S[np.arange(len(cands)), best_i]
    out = []
    for i in np.argsort(best):
        if not np.isfinite(best[i]):
            continue
        r = dict(cands[i])
        gi, ti = divmod(int(best_i[i]), nT)
        r["lat"], r["lon"] = from_enu(GX[gi], GY[gi], lat[i], lon[i])
        r["lat"], r["lon"] = float(r["lat"]), float(r["lon"])
        r["offset"] = float(off[i] + DT[ti])
        out.append(r)
    return out


_RW = {}


def cmd_check(a):
    """Diagnostic sur une position connue : quels avions ADS-B expliquent chaque passage vu de ce point,
    et quel ecart des courbes on obtiendrait si la localisation avait trouve ce point."""
    events = [json.load(open(p)) for p in a.passes]
    c = speed_of_sound(a.temp_c)
    for ev in events:
        ev["c_ms"] = c
    t_start = parse_time(a.start)
    dur = max(ev["duration_s"] for ev in events)
    lat0, lon0 = a.lat, a.lon
    box = (lat0 - 0.6, lon0 - 0.9, lat0 + 0.6, lon0 + 0.9)
    tracks = load_tracks(a.tracks, t_start - a.start_uncert - 900, t_start + a.start_uncert + dur + 900,
                         box, None, a.geoid_n)
    print(f"{len(tracks)} avions ADS-B à moins de ~65 km pendant l'enregistrement")
    ground = a.ground_elev
    if ground is None:
        try:
            ground = float(fetch_elevations([lat0], [lon0])[0])
        except Exception:  # noqa: BLE001
            ground = 0.0
    offs = np.arange(-a.start_uncert, a.start_uncert + 0.01, 2.0)
    Z = np.zeros(len(offs))
    M = []          # (passage, avion, decalage) -> ecart (Hz)
    for ev in events:
        rt, rf = ridge_of(ev)                  # raie complete, virages compris
        ev = dict(ev, t=rt.tolist(), f=rf.tolist())
        M.append(np.vstack([predict_rms(ev, tr, Z, Z, t_start + offs, lat0, lon0, ground, c)[0] for tr in tracks])
                 if tracks else np.full((0, len(offs)), np.inf))
    out = dict(lat=lat0, lon=lon0, ground=ground, passes=[], near=[])
    # meilleure combinaison (avions distincts) au meme decalage
    best = (np.inf, None, None)
    if tracks:
        for j in range(len(offs)):
            cols = [m[:, j] for m in M]
            used, tot = [], 0.0
            for col in cols:
                order = np.argsort(col)
                k = next((int(i) for i in order if int(i) not in used), None)
                if k is None or not np.isfinite(col[k]):
                    tot = np.inf
                    break
                used.append(k)
                tot += col[k] ** 2
            tot = np.sqrt(tot / len(cols))
            if tot < best[0]:
                best = (tot, j, used)
    out["score_hz"] = float(best[0])
    if best[1] is not None:
        out["offset_s"] = float(offs[best[1]])
        out["start_utc"] = str(pd.Timestamp(t_start + offs[best[1]], unit="s", tz="UTC"))
    for n, (ev, m, path) in enumerate(zip(events, M, a.passes), 1):
        lo_p, hi_p = profile_range(ev_profile(ev))
        bests = m.min(axis=1) if len(m) else np.array([])
        rows = []
        for k in np.argsort(bests)[:5]:
            if not np.isfinite(bests[k]):
                break
            tr = tracks[k]
            j = int(np.argmin(m[k]))
            # ce que la recherche aurait vu : vitesse et distance de l'avion au plus pres, comparees a la mesure
            te = t_start + offs[j] + ev["t_cpa_emit_s"]
            la, lo, alt, gs, _ = tr.state(np.array([te]))
            x, y = to_enu(la, lo, lat0, lon0)
            slant = float(np.sqrt(x[0] ** 2 + y[0] ** 2 + (alt[0] - ground) ** 2))
            rows.append(dict(icao=tr.icao, indicatif=tr.callsign, type=tr.type, helice=tr.type in PROP_TYPES,
                             ecart_hz=round(float(bests[k]), 2), decalage_s=float(offs[j]),
                             utilise=bool(best[2] and best[2][n - 1] == k),
                             vitesse_kt=round(float(gs[0]) * 1.944), distance_m=round(slant),
                             # vitesse « apparente » (a c du sol, comme l'ajustement) comparee a la mesure
                             ecart_vitesse=round(float(gs[0] * c / path_sound_speed(c, alt[0] - ground) / ev["v_ms"]
                                                       - 1), 3),
                             dans_profil=bool(lo_p <= gs[0] * c / path_sound_speed(c, alt[0] - ground) <= hi_p),
                             # la recherche place le point a sqrt(d^2-h^2) de la route : erreur de position induite
                             ecart_position_m=round(abs(float(np.sqrt(max(ev["d_slant_m"] ** 2 - (alt[0] - ground) ** 2,
                                                                          0.0))) - float(np.hypot(x[0], y[0])))),
                             hauteur_m=round(float(alt[0] - ground))))
        gap = rows[1]["ecart_hz"] - rows[0]["ecart_hz"] if len(rows) > 1 else float("inf")
        out["passes"].append(dict(passage=n, nom=os.path.splitext(os.path.basename(path))[0], net=round(gap, 2),
                                  t_cpa_s=ev["t_cpa_rx_s"] if "t_cpa_rx_s" in ev else ev["t_cpa_emit_s"],
                                  v_kt=round(ev["v_ms"] * 1.944), d_m=round(ev["d_slant_m"]), avions=rows))
    # avions passes pres du point pendant l'enregistrement
    tq = np.arange(t_start - a.start_uncert, t_start + a.start_uncert + dur, 5.0)
    for tr in tracks:
        ok = tr.valid(tq)
        if not ok.any():
            continue
        la, lo, alt, gs, _ = tr.state(tq[ok])
        x, y = to_enu(la, lo, lat0, lon0)
        hd = np.hypot(x, y)
        i = int(np.argmin(hd))
        if hd[i] < a.near_km * 1000:
            out["near"].append(dict(icao=tr.icao, indicatif=tr.callsign, type=tr.type, helice=tr.type in PROP_TYPES,
                                    moment_s=round(float(tq[ok][i] - t_start)), distance_sol_km=round(hd[i] / 1000, 1),
                                    hauteur_m=round(float(alt[i] - ground)), vitesse_kt=round(float(gs[i]) * 1.944)))
    out["near"].sort(key=lambda r: r["moment_s"])
    print(f"\npoint vérifié {lat0:.5f},{lon0:.5f} (sol {ground:.0f} m) : écart des courbes {out['score_hz']:.2f} Hz"
          + (f", début {out['start_utc']}" if "start_utc" in out else ""))
    for p in out["passes"]:
        print(f"passage {p['passage']} ({p['v_kt']} kt, {p['d_m']} m) :")
        for r in p["avions"]:
            print(f"   {r['ecart_hz']:6.2f} Hz  {r['icao']} {r['indicatif'] or '-':8s} {r['type'] or '?':5s}"
                  f"{' hélice' if r['helice'] else ''}  décalage {r['decalage_s']:+.0f} s{'  <- retenu' if r['utilise'] else ''}")
    print(f"avions ADS-B passés à moins de {a.near_km:g} km : {len(out['near'])}")
    for r in out["near"]:
        print(f"   t={r['moment_s']:5d} s  {r['icao']} {r['indicatif'] or '-':8s} {r['type'] or '?':5s} "
              f"{r['distance_sol_km']:5.1f} km  {r['hauteur_m']:6d} m  {r['vitesse_kt']} kt")
    if a.output:
        json.dump(out, open(a.output, "w"), indent=1, default=str)


def _refine_init(events, t_start, a):
    _RW.update(events=events, t_start=t_start, a=a)


def _refine_job(job):
    cnd, trs = job
    return refine(cnd, _RW["events"], trs, _RW["t_start"], _RW["a"])


def cmd_locate(a):
    import time as _time
    _clock = [_time.time()]
    timings = []

    def lap(label):
        now = _time.time()
        timings.append((label, now - _clock[0]))
        _clock[0] = now
    events = [json.load(open(p)) for p in a.passes]
    c = speed_of_sound(a.temp_c)
    for ev in events:
        if abs(ev["c_ms"] - c) > 0.5:
            print(f"! attention : le fit a utilise c={ev['c_ms']:.1f} m/s, locate utilise {c:.1f}")
        ev["c_ms"] = c
    t_start = parse_time(a.start)
    dur = max(ev["duration_s"] for ev in events)
    a.heard_t = [ev["t_cpa_rx_s"] for ev in events]
    for hp in getattr(a, "heard", []) or []:
        try:
            a.heard_t.append(float(json.load(open(hp))["t_cpa_rx_s"]))
        except Exception:  # noqa: BLE001
            pass
    bbox = [float(v) for v in a.bbox.split(",")] if a.bbox else None
    types = "props" if a.props_only else (a.types.split(",") if a.types else None)
    vs = [ev["v_ms"] for ev in events]
    gs_range = (min(vs) * (1 - a.speed_tol) * 0.85, max(vs) * (1 + a.speed_tol) * 1.15)
    max_alt = max(ev["d_slant_m"] for ev in events) * (1 + a.dist_tol) + 4000   # marge relief
    print(f"lecture des traces (vitesse {gs_range[0]:.0f}-{gs_range[1]:.0f} m/s, altitude < {max_alt:.0f} m)...")
    tracks = load_tracks(a.tracks, t_start - a.start_uncert - 900,
                         t_start + a.start_uncert + dur + 900, bbox, types, a.geoid_n,
                         gs_range=None if a.no_prefilter else gs_range, max_alt=None if a.no_prefilter else max_alt)
    lap("lecture des traces")
    print(f"{len(tracks)} avions dans la fenetre temporelle")
    if not tracks:
        sys.exit("aucune trace : verifie --start, --bbox et le fichier de traces")

    # toutes les (position, heure de debut) compatibles avec chaque passage, sur toute la plage horaire
    per_ev = [event_candidates(ev, tracks, t_start, a) for ev in events]
    for n, p in enumerate(per_ev, 1):
        print(f"passage {n} : {len(p['off'])} positions/heures compatibles")
    raw = []
    if all(len(p["off"]) for p in per_ev):
        if len(events) == 1:
            p = per_ev[0]
            raw = [dict(lat=p["lat"][i], lon=p["lon"][i], offset=float(p["off"][i]), tracks=[int(p["k"][i])],
                        spread=0.0) for i in range(len(p["off"]))]
        else:
            # appariement : meme heure de debut (+-time_tol) ET meme lieu (+-match_radius)
            scale = a.match_radius / a.time_tol
            P0 = per_ev[0]
            X0 = np.c_[latlon_xyz(P0["lat"], P0["lon"]), P0["off"] * scale]
            ok = np.ones(len(X0), bool)
            match = []
            for p in per_ev[1:]:
                tree = cKDTree(np.c_[latlon_xyz(p["lat"], p["lon"]), p["off"] * scale])
                dist, j = tree.query(X0, distance_upper_bound=a.match_radius * 1.42)
                ok &= np.isfinite(dist)
                match.append((p, j, dist))
            for i in np.where(ok)[0]:
                lats = [P0["lat"][i]] + [p["lat"][j[i]] for p, j, _ in match]
                lons = [P0["lon"][i]] + [p["lon"][j[i]] for p, j, _ in match]
                offs = [P0["off"][i]] + [p["off"][j[i]] for p, j, _ in match]
                raw.append(dict(lat=float(np.mean(lats)), lon=float(np.mean(lons)), offset=float(np.mean(offs)),
                                tracks=[int(P0["k"][i])] + [int(p["k"][j[i]]) for p, j, _ in match],
                                spread=float(max(dd[i] for _, _, dd in match))))
    if len(events) > 1 and not a.allow_same_aircraft:
        n0 = len(raw)
        raw = [r for r in raw if len(set(r["tracks"])) == len(r["tracks"])]
        if n0 - len(raw):
            print(f"{n0 - len(raw)} hypotheses ecartees : le meme avion pour deux passages")
    lap("hypotheses")
    print(f"{len(raw)} hypotheses brutes (avion(s) + decalage temporel)")
    if not raw:
        sys.exit("aucune hypothese : elargis --speed-tol, --dist-tol, --match-radius ou --start-uncert")

    # deduplication : meme avions + meme zone (~500 m) + meme decalage (~1 min)
    raw.sort(key=lambda r: r["spread"])
    seen, cands = set(), []
    for r in raw:
        key = (tuple(r["tracks"]), round(r["lat"] * 200), round(r["lon"] * 200), round(r["offset"] / 60))
        if key not in seen:
            seen.add(key)
            cands.append(r)
    if len(cands) > a.max_refine:
        cands = prescore(cands, events, tracks, t_start)[: a.max_refine]
    auto_elev = a.ground_elev is None and not a.no_auto_elev
    elev = fetch_elevations([r["lat"] for r in cands], [r["lon"] for r in cands]) if auto_elev else None
    for i, r in enumerate(cands):
        r["ground"] = float(elev[i]) if elev is not None else float(a.ground_elev or 0.0)
    if elev is not None:
        print(f"altitude du sol des hypotheses : {elev.min():.0f} a {elev.max():.0f} m")
    print(f"affinage de {len(cands)} hypotheses sur la forme complete des courbes...")

    lap("pre-classement")
    results = []
    workers = max(1, int(getattr(a, "workers", 1) or 1))
    if workers > 1 and len(cands) > 2 * workers:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        jobs = [(cnd, {k: tracks[k] for k in cnd["tracks"]}) for cnd in cands]
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_refine_init,
                                 initargs=(events, t_start, a)) as ex:
            for n, res in enumerate(ex.map(_refine_job, jobs, chunksize=4)):
                if np.isfinite(res["score_hz"]):
                    results.append(res)
                if (n + 1) % 25 == 0:
                    print(f"  {n+1}/{len(cands)}")
    else:
        for n, cnd in enumerate(cands):
            res = refine(cnd, events, tracks, t_start, a)
            if np.isfinite(res["score_hz"]):
                results.append(res)
            if (n + 1) % 25 == 0:
                print(f"  {n+1}/{len(cands)}")
    lap(f"affinage ({workers} processus)")
    if elev is not None and results:
        # la position affinee peut avoir bouge de quelques km : on reverifie l'altitude
        results.sort(key=lambda r: r["score_hz"])
        top = results[:20]
        e2 = fetch_elevations([r["lat"] for r in top], [r["lon"] for r in top])
        if e2 is not None:
            for i, r in enumerate(top):
                if abs(e2[i] - r["ground"]) > 10:
                    r2 = refine(dict(lat=r["lat"], lon=r["lon"], offset=r["offset"], tracks=r["tracks"],
                                     ground=float(e2[i])), events, tracks, t_start, a)
                    if np.isfinite(r2["score_hz"]):
                        results[i] = r2
    lap("altitude du sol")
    near = NearIndex(tracks)
    for res in results:
        res["unheard"] = silence_check(res, events, tracks, t_start, a, near)
        res["rank_score"] = res["score_hz"] + a.silence_penalty * len(res["unheard"])
        res["bb_z"], res["bb_n"] = 0.0, 0
    results.sort(key=lambda r: r["rank_score"])
    if getattr(a, "audio", None) and results:
        # on garde un seul representant par zone (~2 km) avant le controle large bande
        top, seen = [], set()
        for r in results:
            key = (round(r["lat"] * 50), round(r["lon"] * 50), round(r["offset"] / 300))
            if key not in seen:
                seen.add(key)
                top.append(r)
            if len(top) >= a.bb_top:
                break
        print(f"controle du bruit large bande (avions proches vs bouffees de bruit) sur {len(top)} zones...")
        for r in top:   # les avions de l'hypothese sont deja expliques par les raies : on les exclut
            r["icaos"] = [tracks[k].icao for k in r["tracks"]]
        lap("regle du silence")
        broadband_check(top, a, t_start, dur, events[0]["c_ms"])
        lap("bruit des jets")
        for r in top:
            r["rank_score"] -= a.bb_weight * max(r["bb_z"], 0.0)
        results.sort(key=lambda r: r["rank_score"])

    rows = []
    for r in results:
        rows.append(dict(rank_score=r["rank_score"], residual_hz=r["score_hz"], lat=r["lat"], lon=r["lon"],
                         ground_elev_m=round(r["ground"], 1), broadband_z=round(r["bb_z"], 2),
                         near_aircraft=r["bb_n"],
                         start_utc=pd.Timestamp(t_start + r["offset"], unit="s", tz="UTC").isoformat(),
                         aircraft=";".join(f"{tracks[k].icao}/{tracks[k].callsign or '?'}/{tracks[k].type or '?'}"
                                           for k in r["tracks"]),
                         unheard_closer=";".join(r["unheard"])))
    pd.DataFrame(rows).to_csv(a.output, index=False)
    print("temps : " + ", ".join(f"{k} {v:.0f} s" for k, v in timings))
    print(f"\nTop {min(a.top, len(rows))} (residu RMS en Hz, plus bas = mieux) -> {a.output}")
    for r in rows[: a.top]:
        print(f"  {r['rank_score']:6.3f}  {r['lat']:.5f},{r['lon']:.5f}  sol={r['ground_elev_m']:.0f} m  debut={r['start_utc']}  "
              f"{r['aircraft']}" + (f"  [bruit large bande z={r['broadband_z']:+.1f}, {r['near_aircraft']} avions]" if r['near_aircraft'] else "") + (f"  [!non entendus: {r['unheard_closer']}]" if r["unheard_closer"] else ""))
    if results:
        plot_best(results[0], events, tracks, t_start, a)
        export_paths(results[0], events, tracks, t_start, a.output.rsplit(".", 1)[0] + "_traces.json")
        try:
            import folium
            m = folium.Map(location=[results[0]["lat"], results[0]["lon"]], zoom_start=12)
            for i, r in enumerate(results[: a.top]):
                folium.Marker([r["lat"], r["lon"]], tooltip=f"#{i+1} {r['rank_score']:.3f} Hz").add_to(m)
            m.save(a.output.rsplit(".", 1)[0] + "_map.html")
        except ImportError:
            pass


def export_paths(res, events, tracks, t_start, out_json, half=240.0, nums=None):
    """Trajectoires ADS-B des avions retenus autour de leur passage (+-4 min), pour la carte finale."""
    t0 = t_start + res["offset"]
    avions = []
    for n, (ev, k) in enumerate(zip(events, res["tracks"]), 1):
        tr = tracks[k]
        tce = t0 + ev["t_cpa_emit_s"]
        tq = np.arange(max(tr.t[0], tce - half), min(tr.t[-1], tce + half) + 0.1, 5.0)
        ok = tr.valid(tq)
        lat, lon, alt, gs, trk = tr.state(tq)
        la_c, lo_c, al_c, gs_c, tk_c = tr.state(np.array([tce]))
        avions.append(dict(passage=nums[n - 1] if nums else n, icao=tr.icao, indicatif=tr.callsign, type=tr.type,
                           chemin=[[float(o), float(a_)] for o, a_, v in zip(lon, lat, ok) if v],
                           cpa=[float(lo_c[0]), float(la_c[0])], altitude_cpa_m=float(al_c[0] - res["ground"]),
                           vitesse_kt=float(gs_c[0] / KT), cap_deg=float(tk_c[0]),
                           heure_cpa_utc=pd.Timestamp(tce, unit="s", tz="UTC").isoformat()))
    json.dump(dict(lieu=[res["lon"], res["lat"]], debut_utc=pd.Timestamp(t0, unit="s", tz="UTC").isoformat(),
                   avions=avions), open(out_json, "w"), indent=1)


def plot_best(res, events, tracks, t_start, a):
    """Une vignette par passage : ce qu'on entend (points) et ce que predit le vol reel vu du lieu (ligne)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    c = events[0]["c_ms"]
    n = len(events)
    ncol = min(n, 3)
    nrow = int(math.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(max(9, 5.2 * ncol), 3.6 * nrow), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    z0 = np.zeros(1)
    for ax, ev, k in zip(axs.ravel(), events, res["tracks"]):
        tr = tracks[k]
        t, f = np.asarray(ev["t"], float), np.asarray(ev["f"], float)
        off = t_start + res["offset"]
        rms, f0 = predict_rms(ev, tr, z0, z0, off, res["lat"], res["lon"], res["ground"], c, max_pts=10 ** 6)
        g = traj_doppler(tr, off + t.min(), int(t.max() - t.min()) + 1, res["lat"], res["lon"], z0, z0, res["ground"], c)[0]
        if ev.get("raie_t"):                      # meme calcul que la recherche : f0 et ecart sur toute la raie
            h = np.interp(t - t.min(), np.arange(len(g)), g)
            ok = np.isfinite(h)
            f0 = [(h[ok] * f[ok]).sum() / (h[ok] ** 2).sum()]
            rms = [np.sqrt(((f0[0] * h[ok] - f[ok]) ** 2).mean())]
        ax.plot(t, f, "o", ms=2.6, color="#0089be", alpha=0.55, label="entendu")
        ax.plot(t.min() + np.arange(len(g)), f0[0] * g, "-", lw=1.8, color="#d62728", label="calculé depuis le vol réel")
        ax.set_title(f"{tr.callsign or tr.icao} ({tr.type or '?'})  ·  écart {rms[0]:.2f} Hz", fontsize=11)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v) // 60}:{int(v) % 60:02d}"))
        ax.set_ylabel("Hz")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(a.output.rsplit(".", 1)[0] + "_best.png", dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- recherche par trajectoire
# L'ajustement classique suppose un avion en ligne droite a vitesse constante. Un avion qui tourne (photo
# aerienne, ecole de pilotage) laisse une courbe avec des bosses : l'ajustement donne alors une vitesse fausse et
# la bonne hypothese n'est jamais creee. Ici, on suit la raie entiere, virages compris, et on la compare
# directement a la trajectoire ADS-B de chaque avion, vue d'une grille de lieux possibles.
RIDGE_STEP = 0.25          # pas en frequence du suivi (Hz)
RIDGE_MIN_S = 25           # duree minimale d'une raie exploitable (s)


def whiten_spectrogram(f, t, L, fmax=1400.0):
    """Spectrogramme moyenne sur 1 s, moins la mediane des frequences voisines (+-15 Hz) : une bouffee de vent
    ou un jet, qui monte partout a la fois, disparait ; une raie fine reste. Renvoie (temps, freq, Z[temps, freq])."""
    from scipy.ndimage import median_filter
    q = f <= fmax
    n = max(1, int(round(1.0 / (t[1] - t[0]))))
    m = len(t) // n * n
    Z = np.asarray(L[q][:, :m], dtype=np.float32).reshape(int(q.sum()), -1, n).mean(2).T
    w = int(round(30 / (f[1] - f[0]))) | 1
    return t[:m].reshape(-1, n).mean(1), f[q], Z - median_filter(Z, size=(1, w), mode="nearest")


def follow_ridge(white, ev, span=240.0, max_slope=3.0, penalty=8.0, harm=0.5, min_level=6.0, horizon=20, commit=8,
                 max_gap=3):
    """Suit la raie d'un passage detecte dans les deux sens a partir de ses 10 s les plus nettes.
    Programmation dynamique sur (frequence, pente) : changer de pente coute cher. Le chemin est decide par morceaux
    de `commit` s en ne regardant que `horizon` s devant : sur un horizon long, le suivi quitterait une raie faible
    pour une voisine plus forte. Il s'arrete quand la raie disparait plus de `max_gap` s.
    La 2e harmonique est ajoutee pour departager deux raies proches. Renvoie (t, f) ou None.
    Reglages mesures sur 6 passages a trajectoire connue (Oyster Bay, polder neerlandais) : environ 1 Hz d'ecart
    quadratique ou moins, au moins 95 % des points a moins de 2 Hz de la vraie courbe. Un seuil ou un trou plus
    permissif allonge les raies mais finit par suivre une raie voisine (jusqu'a 9 Hz d'ecart)."""
    tt, ff, Z = white
    pt, pf = np.asarray(ev["t"], float), np.asarray(ev["f"], float)
    order = np.argsort(pt)
    pt, pf = pt[order], pf[order]
    dt = float(tt[1] - tt[0])
    F = np.arange(max(35.0, pf.min() * 0.6), min(pf.max() * 1.6, ff[-1] / 2), RIDGE_STEP)
    a, b = np.searchsorted(tt, [ev["t_cpa_rx_s"] - span, ev["t_cpa_rx_s"] + span])
    T = tt[a:b]
    if len(T) < RIDGE_MIN_S or len(F) < 40:
        return None
    E = np.stack([np.interp(F, ff, z) + harm * np.interp(2 * F, ff, z) for z in Z[a:b]])
    E = np.clip(E, -3.0, 15.0).astype(np.float32)
    fi = np.interp(T, pt, pf)
    lev = np.array([np.interp(x, F, e) for x, e in zip(fi, E)])
    lev[(T < pt[0]) | (T > pt[-1])] = -9.0
    i0 = int(np.convolve(lev, np.ones(10) / 10, "same").argmax())
    S = int(round(max_slope * dt / RIDGE_STEP))
    n_s, n_f = 2 * S + 1, len(F)
    turns = np.arange(-3, 4)

    def decode(rows, A):
        """Meilleur chemin sur `rows` depuis les scores A[pente, frequence] ; renvoie [(pente, frequence)]."""
        back = []
        for row in rows:
            pad = np.full((n_s + 6, n_f), -1e18, np.float32)
            pad[3:-3] = A
            cand = np.stack([pad[3 - d: 3 - d + n_s] - penalty * d * d for d in turns])
            arg = cand.argmax(0)
            best = np.take_along_axis(cand, arg[None], 0)[0]
            A = np.full_like(A, -1e18)
            for s in range(n_s):
                v = s - S
                if v >= 0:
                    A[s, v:] = best[s, :n_f - v]
                else:
                    A[s, :v] = best[s, -v:]
            A += row
            back.append(arg.astype(np.int8))
        s, j = np.unravel_index(int(A.argmax()), A.shape)
        path = []
        for arg in back[::-1]:
            path.append((int(s), int(j)))
            j0 = int(np.clip(j - (s - S), 0, n_f - 1))
            s, j = int(np.clip(s - turns[arg[s, j0]], 0, n_s - 1)), j0
        return path[::-1]

    def walk(rows):
        """Frequences suivies dans un sens, et nombre de secondes gardees."""
        A = np.full((n_s, n_f), -1e9, np.float32)
        A[:, np.abs(np.arange(n_f) - int(np.abs(F - fi[i0]).argmin())) <= 6] = 0.0
        out, n, last = [], 0, 0
        while n < len(rows):
            path = decode(rows[n: n + horizon], A)[:commit]
            out += [j for _, j in path]
            n += len(path)
            e = rows[np.arange(n), out]
            lv = np.convolve(np.pad(e, 2, "edge"), np.ones(5) / 5, "valid")
            good = np.flatnonzero(lv > min_level)
            last = int(good[-1]) + 1 if len(good) else 0
            if n - last > max_gap:
                break
            A = np.full((n_s, n_f), -1e9, np.float32)
            A[path[-1]] = 0.0
        return out[:last]

    fw, bw = walk(E[i0:]), walk(E[:i0][::-1]) if i0 else []
    path = np.array(bw[::-1] + fw, dtype=int)
    if len(path) < RIDGE_MIN_S:
        return None
    return T[i0 - len(bw): i0 + len(fw)], F[path]


def add_ridges(events, white):
    """Ajoute a chaque passage sa raie suivie (cles raie_t et raie_f ; None si rien d'exploitable)."""
    for ev in events:
        r = follow_ridge(white, ev)
        ev["raie_t"], ev["raie_f"] = (None, None) if r is None else (np.round(r[0], 3).tolist(), r[1].tolist())
    return events


def ridge_of(ev):
    """Raie d'un passage, reechantillonnee toutes les secondes ; a defaut, les points de l'ajustement."""
    t, f = (ev["raie_t"], ev["raie_f"]) if ev.get("raie_t") else (ev["t"], ev["f"])
    t, f = np.asarray(t, float), np.asarray(f, float)
    o = np.argsort(t)
    g = np.arange(t[o][0], t[o][-1] + 1e-6, 1.0)
    return g, np.interp(g, t[o], f[o])


def traj_doppler(tr, t0, n, lat0, lon0, gx, gy, ground, c):
    """Facteur Doppler f_recu/f_emis d'un avion pour chaque lieu (gx, gy), aux instants de RECEPTION t0, t0+1, …
    (n valeurs). NaN hors des donnees. Tire des positions seules (pas de la vitesse annoncee)."""
    te = np.arange(t0 - 60.0, t0 + n + 1.0)                    # le son met jusqu'a 60 s (20 km)
    ok = tr.valid(te)
    x, y = to_enu(np.interp(te, tr.t, tr.lat), np.interp(te, tr.t, tr.lon), lat0, lon0)
    z = np.interp(te, tr.t, tr.alt) - ground
    k = np.ones(5) / 5                                         # positions ADS-B espacees : on lisse les cassures
    x, y = (np.convolve(np.pad(v, 2, "edge"), k, "valid") for v in (x, y))
    x = np.where(ok, x, np.nan)
    r = np.sqrt((x - gx[:, None]) ** 2 + (y - gy[:, None]) ** 2 + z ** 2)
    ta = te + r / path_sound_speed(c, z)
    g = 1.0 / np.gradient(ta, axis=1)
    tq = t0 + np.arange(n)
    return np.stack([np.interp(tq, a, b, left=np.nan, right=np.nan) for a, b in zip(ta, g)])


def _fit_level(H, f, keep=1.0, holes=0.0):
    """Ecart quadratique (Hz) entre f et f0*H, f0 libre. keep < 1 : ignore la pire fraction des points (le suivi
    peut deraper en bout de raie). holes : part de points sans position d'avion toleree (sinon l'ecart est NaN)."""
    ok = np.isfinite(H)
    if holes > 0 and not ok.all():
        n = ok.sum(-1)
        H, f = np.where(ok, H, 0.0), np.where(ok, f, 0.0)
        f0 = (H * f).sum(-1) / np.maximum((H * H).sum(-1), 1e-9)
        e = np.where(ok, np.abs(f0[..., None] * H - f), np.inf)
        if keep < 1.0:
            q = np.maximum(np.minimum(np.ceil(keep * ok.shape[-1]).astype(int), n) - 1, 0)   # trous compris dans la part ignoree
            m = e <= np.take_along_axis(np.sort(e, -1), q[..., None], -1)
            f0 = (H * f * m).sum(-1) / np.maximum((H * H * m).sum(-1), 1e-9)
            e = np.where(ok & m, np.abs(f0[..., None] * H - f), 0.0)
            v = np.sqrt((e ** 2).sum(-1) / np.maximum((ok & m).sum(-1), 1))
        else:
            v = np.sqrt((np.where(ok, np.minimum(e, 6.0), 0.0) ** 2).sum(-1) / np.maximum(n, 1))
        return np.where(n >= (1 - holes) * ok.shape[-1], v, np.nan)
    f0 = (H * f).sum(-1) / (H * H).sum(-1)
    e = np.abs(f0[..., None] * H - f)
    if keep < 1.0:
        m = e <= np.quantile(e, keep, axis=-1, keepdims=True)
        f0 = (H * f * m).sum(-1) / np.maximum((H * H * m).sum(-1), 1e-9)
        e = np.abs(f0[..., None] * H - f)
        return np.sqrt((e ** 2 * m).sum(-1) / m.sum(-1))
    return np.sqrt((np.minimum(e, 6.0) ** 2).mean(-1))


_TJ = {}


def _traj_init(tracks, ridges, cfg):
    """Prepare un processus : traces, raies, reglages, et position de chaque avion toutes les 10 s (_traj_near)."""
    lo = cfg["t_start"] - cfg["uncert"] + min(t[0] for t, _ in ridges) - 120
    hi = cfg["t_start"] + cfg["uncert"] + max(t[-1] for t, _ in ridges) + 120
    g = np.arange(lo, hi + 10, 10.0)
    pos = np.full((2, len(tracks), len(g)), np.nan, np.float32)
    for k, tr in enumerate(tracks):
        for q, v in enumerate((tr.lat, tr.lon)):
            pos[q, k] = np.interp(g, tr.t, v, left=np.nan, right=np.nan)
    _TJ.update(tracks=tracks, ridges=ridges, cfg=cfg, t0=lo, pos=pos)


def _traj_coarse(job):
    """Recherche grossiere d'un avion pour une raie : tous les lieux a moins de rmax de sa route (pas de 1 km),
    toutes les heures de debut possibles (pas de 4 s). Renvoie les meilleurs couples (ecart, lat, lon, decalage)."""
    e, k = job
    tr, (t, f), g = _TJ["tracks"][k], _TJ["ridges"][e], _TJ["cfg"]
    c, ground, rmax, step = g["c"], g["ground"], g["rmax"], g["step"]
    beta = min(float(np.nanmax(tr.gs)) * 1.05 / c, 0.9)
    if (f.max() - 1.0) / (f.min() + 1.0) > (1 + beta) / (1 - beta):
        return []                                              # avion trop lent pour une telle variation
    sel = np.unique(np.linspace(0, len(t) - 1, min(len(t), 40)).astype(int))
    mid, out = 0.5 * (t[0] + t[-1]), []
    offs_all = np.arange(-g["uncert"], g["uncert"] + 0.1, g["dt"])
    for s in range(0, len(offs_all), 120):
        offs = offs_all[s: s + 120]
        ta = g["t_start"] + offs + mid - 0.5 * rmax / c
        offs, ta = offs[tr.valid(ta)], ta[tr.valid(ta)]
        if not len(offs):
            continue
        la, lo, _, _, _ = tr.state(ta)
        lat0, lon0 = float(la[len(la) // 2]), float(lo[len(lo) // 2])
        px, py = to_enu(la, lo, lat0, lon0)
        X, Y = np.meshgrid(np.arange(px.min() - rmax, px.max() + rmax + 1, step),
                           np.arange(py.min() - rmax, py.max() + rmax + 1, step))
        X, Y = X.ravel(), Y.ravel()
        cla, clo = from_enu(X, Y, lat0, lon0)
        if g["bbox"]:
            b = g["bbox"]
            m = (cla >= b[0]) & (cla <= b[2]) & (clo >= b[1]) & (clo <= b[3])
            X, Y, cla, clo = X[m], Y[m], cla[m], clo[m]
        near = (X[:, None] - px) ** 2 + (Y[:, None] - py) ** 2 <= rmax ** 2
        used = np.flatnonzero(near.any(1))
        if not len(used):
            continue
        t0 = g["t_start"] + offs[0] + t[0]
        n = int(offs[-1] - offs[0] + t[-1] - t[0]) + 2
        for u in range(0, len(used), 400):
            cell = used[u: u + 400]
            G = traj_doppler(tr, t0, n, lat0, lon0, X[cell], Y[cell], ground, c)
            ci, oi = np.nonzero(near[cell])
            idx = np.round(offs[oi] - offs[0]).astype(int)[:, None] + np.round(t[sel] - t[0]).astype(int)
            lev = np.full(near[cell].shape, np.inf)
            lev[ci, oi] = np.nan_to_num(_fit_level(G[ci[:, None], idx], f[sel], holes=g.get("holes", 0.0)), nan=np.inf)
            jb = lev.argmin(1)
            v = lev[np.arange(len(cell)), jb]
            out += [(float(v[i]), float(cla[cell[i]]), float(clo[cell[i]]), float(offs[jb[i]]), e, k)
                    for i in np.flatnonzero(v < g["max_hz"])]
    out.sort(key=lambda r: r[0])
    kept = []
    for r in out:                                              # un seul representant par ~2,5 km et ~30 s
        if all(abs(r[3] - q[3]) > 30 or np.hypot(*to_enu(r[1], r[2], q[1], q[2])) > 2500 for q in kept):
            kept.append(r)
        if len(kept) >= 25:
            break
    return kept


def _traj_near(lat, lon, off, e0, k0):
    """Pour chaque raie, avions assez proches du lieu au moment de cette raie."""
    g, pos, ks = _TJ["cfg"], _TJ["pos"], []
    for e, (t, _) in enumerate(_TJ["ridges"]):
        ta = g["t_start"] + off + 0.5 * (t[0] + t[-1]) - 15.0
        i = int(np.clip(round((ta - _TJ["t0"]) / 10.0), 0, pos.shape[2] - 1))
        with np.errstate(invalid="ignore"):
            near = np.flatnonzero(np.hypot(*to_enu(pos[0, :, i], pos[1, :, i], lat, lon)) < g["rmax"] * 1.4).tolist()
        if e == e0 and k0 is not None:
            near = [k0] + [k for k in near if k != k0]
        ks.append(near)
    return ks


def _surprise(null, lev, n):
    """-ln(probabilite qu'au moins un des n avions proches colle aussi bien par hasard), fois le poids de la raie.
    Pres d'un grand aeroport, presque toute raie trouve un avion qui lui va : un tel accord ne doit rien peser."""
    lq, pq, w = null
    x = np.log(np.maximum(np.where(np.isfinite(lev), lev, 99.0), 0.35))      # 0,35 Hz : bruit du suivi
    p1 = np.exp(np.interp(x, lq, pq))
    return -w * np.log(np.maximum(-np.expm1(max(n, 1) * np.log1p(-np.minimum(p1, 0.999))), 1e-12))


def _traj_joint(lat, lon, X, Y, offs, ks, ground, pts, keep):
    """Ecart commun a toutes les raies pour une grille de lieux et d'heures : chaque raie prend l'avion qui
    l'explique le mieux (le meme ou un autre). Un passage parasite est plafonne : il ne ruine pas le bon lieu."""
    tracks, ridges, g = _TJ["tracks"], _TJ["ridges"], _TJ["cfg"]
    shape, tot, who, lev_e, n_tot = (len(X), len(offs)), 0.0, [], [], 0
    for e, ((t, f), near) in enumerate(zip(ridges, ks)):
        w = len(t)
        sel = np.unique(np.linspace(0, len(t) - 1, min(len(t), pts)).astype(int))
        idx = np.round(offs - offs[0]).astype(int)[:, None] + np.round(t[sel] - t[0]).astype(int)
        L = np.full((max(1, len(near)), *shape), np.inf)
        for q, k in enumerate(near):
            G = traj_doppler(tracks[k], g["t_start"] + offs[0] + t[0], int(offs[-1] - offs[0] + t[-1] - t[0]) + 2,
                             lat, lon, X, Y, ground, g["c"])
            L[q] = np.nan_to_num(_fit_level(G[:, idx], f[sel], keep, g.get("holes", 0.0)), nan=np.inf)
        who.append(L.argmin(0))
        lev_e.append(L.min(0))
        if g.get("null"):
            tot = tot - _surprise(g["null"][e], lev_e[-1], len(near))
            continue
        tot = tot + w * np.minimum(lev_e[-1], g["cap"]) ** 2
        n_tot += w
    return (tot if g.get("null") else np.sqrt(tot / n_tot)), who, lev_e


def _traj_prescore(job):
    """Ecart commun rapide (grille de 9 points) d'un lieu issu de la comparaison grossiere."""
    v, lat, lon, off, e0, k0 = job
    X, Y = (q.ravel() for q in np.meshgrid([-600.0, 0.0, 600.0], [-600.0, 0.0, 600.0]))
    offs = off + np.array([-4.0, 0.0, 4.0])
    ks = _traj_near(lat, lon, off, e0, k0)
    tot, _, _ = _traj_joint(lat, lon, X, Y, offs, ks, _TJ["cfg"]["ground"], 30, 1.0)
    i, j = np.unravel_index(int(tot.argmin()), tot.shape)
    la, lo = from_enu(X[i], Y[i], lat, lon)
    return float(tot[i, j]), float(la), float(lo), float(offs[j]), e0, k0


def _traj_refine(job):
    """Affine un lieu et son heure de debut sur toutes les raies a la fois."""
    _, lat, lon, off, e0, k0, ground = job
    g = _TJ["cfg"]
    ks = _traj_near(lat, lon, off, e0, k0)
    best = None
    for half, step, d_off, s_off in ((1800, 600, 8, 2), (600, 150, 3, 1), (150, 30, 1, 1)):
        ax = np.arange(-half, half + 1, step, dtype=float)
        X, Y = (q.ravel() for q in np.meshgrid(ax, ax))
        offs = off + np.arange(-d_off, d_off + 1, s_off)
        tot, who, lev = _traj_joint(lat, lon, X, Y, offs, ks, ground, 120, 0.9)
        i, j = np.unravel_index(int(tot.argmin()), tot.shape)
        la, lo = from_enu(X[i], Y[i], lat, lon)
        lat, lon, off = float(la), float(lo), float(offs[j])
        ids = [near[int(w[i, j])] if near and lv[i, j] < g["cap"] else None for near, w, lv in zip(ks, who, lev)]
        best = dict(score_hz=float(tot[i, j]), lat=lat, lon=lon, offset=off, tracks=ids, ground=float(ground),
                    levels=[float(lv[i, j]) for lv in lev])
        ks = [[k] if k is not None else [] for k in ids]
    return best


def traj_search(tracks, ridges, cfg, a, say, elevation=True, max_refine=None):
    """Recherche complete (grossiere, croisement des raies, affinage) ; resultats tries du meilleur au moins bon."""
    jobs = [(e, k) for k in cfg.get("seed_tracks", range(len(tracks))) for e in cfg.get("seeds", range(len(ridges)))]
    workers = max(1, int(a.workers or 1))
    max_refine = max_refine or a.max_refine
    pool = None
    if workers > 1 and len(jobs) > 4 * workers:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_traj_init,
                                   initargs=(tracks, ridges, cfg))
    _traj_init(tracks, ridges, cfg)
    run = (lambda fn, js, n: pool.map(fn, js, chunksize=n)) if pool else (lambda fn, js, n: map(fn, js))
    results, elev = [], None
    try:
        rough = []
        for n, r in enumerate(run(_traj_coarse, jobs, 2), 1):
            rough += r
            if n % 20 == 0 or n == len(jobs):
                say(0.6 * n / len(jobs), f"comparaison aux trajectoires ({n}/{len(jobs)})")
        if len(ridges) > 1:                                    # classement commun avant d'affiner
            pre = []
            for n, r in enumerate(run(_traj_prescore, rough, 16), 1):
                pre.append(r)
                if n % 100 == 0 or n == len(rough):
                    say(0.6 + 0.2 * n / len(rough), f"croisement des passages ({n}/{len(rough)})")
            rough = pre
        cands = sorted(rough)[: max_refine]
        if elevation and a.ground_elev is None and not a.no_auto_elev and cands:
            elev = fetch_elevations([r[1] for r in cands], [r[2] for r in cands])
        cands = [(*r, float(elev[i]) if elev is not None else cfg["ground"]) for i, r in enumerate(cands)]
        for n, r in enumerate(run(_traj_refine, cands, 2), 1):
            if np.isfinite(r["score_hz"]) and any(k is not None for k in r["tracks"]):
                results.append(r)
            if n % 10 == 0 or n == len(cands):
                say(0.8 + 0.2 * n / len(cands), f"affinage ({n}/{len(cands)})")
    finally:
        if pool:
            pool.shutdown()
    results.sort(key=lambda r: r["score_hz"])
    if elev is not None and results:                           # la position a bouge : altitude relue, dernier affinage
        e2 = fetch_elevations([r["lat"] for r in results[:10]], [r["lon"] for r in results[:10]])
        if e2 is not None:
            for i in range(len(e2)):
                r = results[i]
                if abs(e2[i] - r["ground"]) > 10:
                    e0 = next(e for e, k in enumerate(r["tracks"]) if k is not None)
                    results[i] = _traj_refine((0, r["lat"], r["lon"], r["offset"], e0, r["tracks"][e0], float(e2[i])))
            results.sort(key=lambda r: r["score_hz"])
    uniq = []
    for r in results:                                          # plusieurs departs menent au meme lieu
        if all(abs(r["offset"] - q["offset"]) > 60 or np.hypot(*to_enu(r["lat"], r["lon"], q["lat"], q["lon"])) > 500
               for q in uniq):
            uniq.append(r)
    return uniq


def explain_others(events, names, best, a, t_start, c, max_hz=1.5):
    """Passages non utilises : le lieu et l'heure trouves les expliquent-ils aussi ? Tous types d'avions, car un jet
    peut s'entendre. Renvoie une liste de dict (nom, ecart en Hz ou None si aucun avion proche, avion, explique)."""
    out, z0, start = [], np.zeros(1), t_start + best["offset"]
    ridges = [ridge_of(ev) for ev in events]
    if not ridges:
        return out
    la, lo = best["lat"], best["lon"]
    trs = load_tracks(a.tracks, start + min(t[0] for t, _ in ridges) - 90, start + max(t[-1] for t, _ in ridges) + 30,
                      (la - 0.3, lo - 0.5, la + 0.3, lo + 0.5), None, a.geoid_n, max_alt=a.max_dist * 1.2)
    offs = np.arange(-3, 4)                                    # tolerance : temperature du chemin, trous des traces
    for name, (t, f) in zip(names, ridges):
        hz, who, mid = None, "", start + 0.5 * (t[0] + t[-1]) - 15.0
        idx = offs[:, None] + 3 + np.round(t - t[0]).astype(int)
        for tr in trs:
            if len(tr.t) < 4 or not tr.valid(np.array([mid]))[0]:
                continue
            x, y = to_enu(np.interp(mid, tr.t, tr.lat), np.interp(mid, tr.t, tr.lon), la, lo)
            if np.hypot(x, y) > a.max_dist * 1.4:
                continue
            g = traj_doppler(tr, start + t[0] - 3, int(idx.max()) + 2, la, lo, z0, z0, best["ground"], c)[0]
            e = _fit_level(g[idx], f, 0.9)
            if np.isfinite(e).any() and (hz is None or np.nanmin(e) < hz):
                hz, who = float(np.nanmin(e)), f"{tr.callsign or tr.icao} ({tr.type or '?'})"
        out.append(dict(nom=name, ecart_hz=hz, avion=who, explique=hz is not None and hz <= max_hz))
    return out


def cmd_trajectoire(a):
    import time as _time
    clock = _time.time()

    def sayer(lo, hi, prefix=""):
        def say(frac, txt):
            if a.progress:
                txt = prefix + txt
                print(f"@@PROGRESS {lo + (hi - lo) * frac:.3f} {txt[0].upper() + txt[1:]}", flush=True)
        return say

    events = [json.load(open(p)) for p in a.passes]
    c = speed_of_sound(a.temp_c)
    if any("raie_t" not in ev for ev in events):
        if not a.audio:
            sys.exit("Ces passages n'ont pas de raie suivie : ajoute --audio, ou relance la detection.")
        sayer(0, 1)(0.0, "suivi des raies")
        x, sr = load_audio(a.audio, 4000)
        white = whiten_spectrogram(*compute_spectrogram(x, sr, 1.0, 0.25, fmax=1400))
        add_ridges([ev for ev in events if "raie_t" not in ev], white)
    ridges = [ridge_of(ev) for ev in events]
    for ev, p, (t, f) in zip(events, a.passes, ridges):
        print(f"{os.path.splitext(os.path.basename(p))[0]} : raie de {t[0]:.0f} a {t[-1]:.0f} s, "
              f"{f.max():.0f} a {f.min():.0f} Hz" + ("" if ev.get("raie_t") else " (points de l'ajustement)"))
    t_start = parse_time(a.start)
    dur = max(ev["duration_s"] for ev in events)
    bbox = [float(v) for v in a.bbox.split(",")] if a.bbox else None
    wide = (bbox[0] - 0.2, bbox[1] - 0.3, bbox[2] + 0.2, bbox[3] + 0.3) if bbox else None
    t_lo, t_hi = min(t[0] for t, _ in ridges), max(t[-1] for t, _ in ridges)

    def load(start):
        trs = load_tracks(a.tracks, start - a.start_uncert + t_lo - 120, start + a.start_uncert + t_hi + 60, wide,
                          "props" if a.props_only else None, a.geoid_n, max_alt=a.max_dist * 1.2)
        return [tr for tr in trs if len(tr.t) > 3]

    def config(start):
        return dict(c=c, ground=float(a.ground_elev or 0.0), rmax=a.max_dist, step=1000.0, dt=4.0, bbox=bbox,
                    uncert=float(round(a.start_uncert)), t_start=start, max_hz=4.5, cap=5.0)

    shifts = [float(v) for v in a.decoys.split(",")] if a.decoys else []
    part = 0.95 / (1 + 0.8 * len(shifts))
    sayer(0, 1)(0.02, "lecture des traces")
    tracks = load(t_start)
    print(f"{len(tracks)} avions a comparer a {len(ridges)} raie(s), heure a ±{a.start_uncert / 60:.0f} min")
    results = traj_search(tracks, ridges, config(t_start), a, sayer(0.03, 0.03 + part))
    print(f"recherche : {len(results)} lieux ({_time.time() - clock:.0f} s)")

    chance = []                                                # meilleur ecart obtenu a des heures impossibles
    for n, sh in enumerate(shifts):
        lo = 0.03 + part * (1 + 0.8 * n)
        trs = load(t_start + sh)
        r = traj_search(trs, ridges, config(t_start + sh), a, sayer(lo, lo + 0.8 * part, "test du hasard : "),
                        elevation=False, max_refine=40) if trs else []
        if r:
            chance.append(r[0]["score_hz"])
        print(f"test du hasard, heure decalee de {sh / 3600:+.1f} h : {len(trs)} avions, "
              + (f"meilleur ecart {r[0]['score_hz']:.2f} Hz" if r else "aucun lieu"))

    for r in results:
        r["bb_z"], r["bb_n"], r["rank_score"] = 0.0, 0, r["score_hz"]
        r["icaos"] = [tracks[k].icao for k in r["tracks"] if k is not None]
    if a.audio and results:
        top = results[: a.bb_top]
        broadband_check(top, a, t_start, dur, c)
        for r in top:
            r["rank_score"] = r["score_hz"] - a.bb_weight * max(r["bb_z"] - 2.0, 0.0)   # z < 2 : du hasard
        results.sort(key=lambda r: r["rank_score"])

    def name(k):
        return "?" if k is None else f"{tracks[k].icao}/{tracks[k].callsign or '?'}/{tracks[k].type or '?'}"

    rows = [dict(rank_score=r["rank_score"], residual_hz=r["score_hz"], lat=r["lat"], lon=r["lon"],
                 ground_elev_m=round(r["ground"], 1), broadband_z=round(r["bb_z"], 2), near_aircraft=r["bb_n"],
                 start_utc=pd.Timestamp(t_start + r["offset"], unit="s", tz="UTC").isoformat(),
                 aircraft=";".join(name(k) for k in r["tracks"]), unheard_closer="",
                 ecarts=";".join(f"{v:.2f}" if np.isfinite(v) else "-" for v in r["levels"])) for r in results]
    cols = ["rank_score", "residual_hz", "lat", "lon", "ground_elev_m", "broadband_z", "near_aircraft", "start_utc",
            "aircraft", "unheard_closer", "ecarts"]
    pd.DataFrame(rows, columns=cols).to_csv(a.output, index=False)
    base = a.output.rsplit(".", 1)[0]
    json.dump(dict(hasard_hz=chance, n_avions=len(tracks), duree_raies_s=[float(t[-1] - t[0]) for t, _ in ridges]),
              open(base + "_hasard.json", "w"))
    if a.others and results:
        others = [json.load(open(p)) for p in a.others]
        seen = explain_others(others, [os.path.splitext(os.path.basename(p))[0] for p in a.others], results[0], a, t_start, c)
        json.dump(seen, open(base + "_autres.json", "w"))
        for r in seen:
            print(f"passage non utilise {r['nom']} : " + ("aucun avion proche" if r["ecart_hz"] is None else
                  f"{r['ecart_hz']:.2f} Hz avec {r['avion']}") + (" -> explique" if r["explique"] else " -> pas explique"))
    print(f"temps total : {_time.time() - clock:.0f} s")
    print(f"\nTop {min(a.top, len(rows))} (ecart en Hz, plus bas = mieux) -> {a.output}")
    for r in rows[: a.top]:
        print(f"  {r['rank_score']:6.3f}  {r['lat']:.5f},{r['lon']:.5f}  sol={r['ground_elev_m']:.0f} m  "
              f"debut={r['start_utc']}  {r['aircraft']}  [{r['ecarts']}]"
              + (f"  [bruit z={r['broadband_z']:+.1f}, {r['near_aircraft']} avions]" if r["near_aircraft"] else ""))
    if results:
        best = results[0]
        evs, ks, nums = [], [], []
        for n, (ev, (t, f), k) in enumerate(zip(events, ridges, best["tracks"]), 1):
            if k is None:
                continue
            tq = t_start + best["offset"] + t
            x, y, z = (np.interp(tq, tracks[k].t, v) for v in tracks[k].enu(best["lat"], best["lon"], best["ground"]))
            i = int(np.argmin(x ** 2 + y ** 2 + z ** 2))
            evs.append(dict(ev, t=t.tolist(), f=f.tolist(), c_ms=c, t_cpa_emit_s=float(t[i])))
            ks.append(k)
            nums.append(n)
        res = dict(best, tracks=ks)
        plot_best(res, evs, tracks, t_start, a)
        export_paths(res, evs, tracks, t_start, base + "_traces.json", half=300.0, nums=nums)


# --------------------------------------------------------------------------- adsb.lol
def trace_rows(d, name, t0, t1, box=None, max_alt_ft=None):
    """Lignes CSV d'une trace readsb 'trace_full' : {icao, timestamp, t (type), trace:[[dt, lat, lon,
    alt_baro_ft|'ground', gs_kt, track, flags, vrate, details, source, alt_geom_ft, ...]]}.
    box = (lat_min, lat_max, lon_min, lon_max)."""
    base = d.get("timestamp", 0)
    icao = d.get("icao", name[11:17])
    typ = d.get("t", "")
    cs = ""
    for p in d.get("trace", []):
        tt = base + p[0]
        if tt < t0 or tt > t1 or p[3] == "ground":
            continue
        if box and not (box[0] <= p[1] <= box[1] and box[2] <= p[2] <= box[3]):
            continue
        flags = p[6] if len(p) > 6 and isinstance(p[6], int) else 0
        details = p[8] if len(p) > 8 and isinstance(p[8], dict) else {}
        geo = p[10] if len(p) > 10 and p[10] is not None else details.get("alt_geom")
        baro = p[3]
        if flags & 8:                      # l'altitude principale est deja geometrique
            geo, baro = (baro if geo is None else geo), None
        if geo is None and baro is None:
            continue
        if max_alt_ft and min(v for v in (geo, baro) if v is not None) > max_alt_ft:
            continue
        if details.get("flight"):
            cs = details["flight"].strip()
        yield (round(tt, 1), icao, cs, typ, p[1], p[2], baro, geo, p[4], p[5])


TRACK_COLUMNS = ["time", "icao24", "callsign", "type", "lat", "lon", "alt_baro_ft", "alt_geom_ft", "gs_kt", "track_deg"]


def cmd_tracks_adsblol(a):
    """Convertit un dossier de traces readsb/adsb.lol en CSV, ecrit au fil de l'eau."""
    import csv
    t0, t1 = parse_time(a.start), parse_time(a.end)
    box = None
    if a.bbox:
        b = [float(v) for v in a.bbox.split(",")]
        box = (min(b[0], b[2]), max(b[0], b[2]), min(b[1], b[3]), max(b[1], b[3]))
    files = glob.glob(os.path.join(a.folder, "**", "trace_full_*.json*"), recursive=True)
    n_pts = n_geo = 0
    planes = set()
    with open(a.output, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(TRACK_COLUMNS)
        for nf, fp in enumerate(files, 1):
            try:
                with gzip.open(fp, "rt") as fh:
                    d = json.load(fh)
            except OSError:
                d = json.load(open(fp))
            for row in trace_rows(d, os.path.basename(fp), t0, t1, box, a.max_alt_ft):
                w.writerow(row)
                n_pts += 1
                n_geo += row[7] is not None
                planes.add(row[1])
            if nf % 10000 == 0:
                print(f"  {nf}/{len(files)} fichiers, {n_pts} points")
    print(f"{n_pts} points, {len(planes)} avions, {100 * n_geo / max(n_pts, 1):.0f} % avec altitude GPS -> {a.output}")


# --------------------------------------------------------------------------- demo
def cmd_demo(a):
    rng = np.random.default_rng(a.seed)
    lat0, lon0 = 45.4000, -72.7000          # observateur cache
    t_start = parse_time("2026-09-08T14:00:00Z")
    c = speed_of_sound(15)
    dur, sr = 1500.0, 4000
    # (callsign, type, v m/s, alt m, cap, ecart lateral m, t CPA emission, f0 Hz)
    planes = [("CGPCA", "PC12", 135.0, 2400.0, 70.0, 1800.0, 300.0, 98.0),
              ("CFKAB", "B350", 125.0, 1800.0, 160.0, -2500.0, 1220.0, 132.0)]
    for i in range(30):   # avions leurres, dont plusieurs a vitesses similaires
        planes.append((f"DEC{i:02d}", rng.choice(["PC12", "B350", "C208", "B738", "DH8D"]),
                       rng.uniform(60, 240), rng.uniform(600, 11000), rng.uniform(0, 360),
                       rng.choice([-1, 1]) * rng.uniform(8000, 70000), rng.uniform(-600, 2100), 0.0))
    rows = []
    t_tr = np.arange(-1800, 3600, 5.0)
    sig_ctrl_t = np.arange(0, dur, 0.05)
    audio_ctrl = []
    for n, (cs, typ, v, alt, hdg, lat_off, tcpa, f0) in enumerate(planes):
        h = math.radians(hdg)
        ux, uy = math.sin(h), math.cos(h)          # direction de vol (E, N)
        nx, ny = math.cos(h), -math.sin(h)         # perpendiculaire
        x = lat_off * nx + v * (t_tr - tcpa) * ux
        y = lat_off * ny + v * (t_tr - tcpa) * uy
        la, lo = from_enu(x + rng.normal(0, 8, len(x)), y + rng.normal(0, 8, len(y)), lat0, lon0)
        icao = f"c0{n:04x}"
        for k in range(len(t_tr)):
            geo_ft = round((alt + a.ground + a.geoid_n) / FT) if n % 4 != 1 else None  # 1 avion sur 4 sans GPS
            rows.append((t_start + t_tr[k], icao, cs, typ, la[k], lo[k], round((alt + a.ground + a.baro_bias) / FT),
                         geo_ft, round(v / KT, 1), hdg))
        if f0 > 0:
            tr = sig_ctrl_t
            ce = float(path_sound_speed(c, alt))          # air plus froid en altitude
            te = tr - 2000 / ce
            for _ in range(15):
                px, py = lat_off * nx + v * (te - tcpa) * ux, lat_off * ny + v * (te - tcpa) * uy
                te = tr - np.sqrt(px ** 2 + py ** 2 + alt ** 2) / ce
            px, py = lat_off * nx + v * (te - tcpa) * ux, lat_off * ny + v * (te - tcpa) * uy
            r = np.sqrt(px ** 2 + py ** 2 + alt ** 2)
            vr = v * (-(px * ux + py * uy)) / r
            audio_ctrl.append((f0 * ce / (ce - vr), 900.0 / r))
    pd.DataFrame(rows, columns=["time", "icao24", "callsign", "type", "lat", "lon", "alt_baro_ft", "alt_geom_ft",
                                "gs_kt", "track_deg"]) \
        .sample(frac=1, random_state=1).to_csv(os.path.join(a.outdir, "demo_tracks.csv"), index=False)
    ts = np.arange(int(dur * sr)) / sr
    x = np.zeros_like(ts)
    for fr, amp in audio_ctrl:
        fi, ai = np.interp(ts, sig_ctrl_t, fr), np.interp(ts, sig_ctrl_t, amp)
        ph = 2 * np.pi * np.cumsum(fi) / sr
        x += ai * (np.sin(ph) + 0.6 * np.sin(2 * ph + 1) + 0.3 * np.sin(3 * ph + 2))
    noise = signal.lfilter([1], [1, -0.97], rng.normal(0, 1, len(ts)))  # bruit "vent" grave
    x = x * a.gain + noise * 0.02 + 0.03 * np.sin(2 * np.pi * 120 * ts) + rng.normal(0, 0.05, len(ts))
    x = x / np.abs(x).max() * 0.8
    wavfile.write(os.path.join(a.outdir, "demo_audio.wav"), sr, (x * 32767).astype(np.int16))
    print("demo_audio.wav + demo_tracks.csv generes. Position cachee : 45.40000,-72.70000, debut 2026-09-08T14:00:00Z")
    print("Indices : passages vers t~300 s (fondamentale 60-170 Hz) et t~1220 s (90-220 Hz)")


# --------------------------------------------------------------------------- CLI
def add_locate_args(q, tracks_required=True):
    q.add_argument("--tracks", required=tracks_required, help="CSV ADS-B (time, icao24, lat, lon, alt, vitesse, cap)")
    q.add_argument("--start", required=tracks_required, help="debut estime de l'enregistrement (UTC ISO)")
    q.add_argument("--start-uncert", type=float, default=0, help="incertitude sur le debut (s)")
    q.add_argument("--offset-step", type=float, default=2, help="pas d'echantillonnage des traces (s)")
    q.add_argument("--time-tol", type=float, default=5, help="accord sur l'heure de debut entre passages (s)")
    q.add_argument("--no-prefilter", action="store_true", help="charge toutes les traces (vitesse/altitude)")
    q.add_argument("--workers", type=int, default=1, help="processus en parallele pour l'affinage")
    q.add_argument("--allow-same-aircraft", action="store_true",
                   help="autorise un meme avion pour deux passages (avion qui tourne en rond)")
    q.add_argument("--bbox", help="lat1,lon1,lat2,lon2 pour limiter la zone")
    q.add_argument("--types", help="codes OACI a garder, ex: PC12,B350,C208")
    q.add_argument("--props-only", action="store_true",
                   help="ne garder que les avions a helice/helicopteres (+ types inconnus)")
    q.add_argument("--temp-c", type=float, default=15)
    q.add_argument("--ground-elev", type=float, default=None,
                   help="altitude du sol (m) ; par defaut recuperee automatiquement (Open-Meteo)")
    q.add_argument("--no-auto-elev", action="store_true", help="ne pas interroger l'API d'altitude (sol = 0 m)")
    q.add_argument("--geoid-n", type=float, default=0.0,
                   help="ondulation du geoide N (m) a retirer de l'altitude GPS (ex: ~-30 au sud du Quebec)")
    q.add_argument("--speed-tol", type=float, default=0.15, help="tolerance relative sur la vitesse")
    q.add_argument("--dist-tol", type=float, default=0.3, help="tolerance relative sur la distance")
    q.add_argument("--match-radius", type=float, default=2000, help="accord entre passages (m)")
    q.add_argument("--refine-km", type=float, default=3)
    q.add_argument("--refine-step", type=float, default=200)
    q.add_argument("--max-refine", type=int, default=150, help="hypotheses affinees apres pre-classement")
    q.add_argument("--silence-factor", type=float, default=1.0)
    q.add_argument("--no-profile", dest="use_profile", action="store_false",
                   help="hypotheses a la seule vitesse ajustee (ancien comportement, pour comparer)")
    q.add_argument("--silence-penalty", type=float, default=0.5, help="Hz ajoutes par avion proche non entendu")
    q.add_argument("--heard", nargs="*", default=[],
                   help="autres passages detectes dans l'audio (non utilises) : un avion proche dont le passage "
                        "au plus pres tombe sur l'un d'eux (±60 s) compte comme entendu")
    q.add_argument("--top", type=int, default=10)
    q.add_argument("--audio", help="audio d'origine : active le controle du bruit large bande des avions proches")
    q.add_argument("--bb-top", type=int, default=40, help="nombre de zones soumises au controle large bande")
    q.add_argument("--bb-radius", type=float, default=3500, help="distance max des avions pris en compte (m)")
    q.add_argument("--bb-weight", type=float, default=0.25, help="bonus (Hz) par ecart-type de coincidence")
    q.add_argument("--bb-min", type=int, default=3, help="nombre min d'autres avions pour le controle large bande")
    q.add_argument("-o", "--output", default="candidates.csv")


def add_detect_args(q):
    q.add_argument("--fmin", type=float, default=40)
    q.add_argument("--fmax", type=float, default=600)
    q.add_argument("--det-hop", type=float, default=0.5, help="pas temporel de la detection (s)")
    q.add_argument("--log-step", type=float, default=0.005, help="pas en log-frequence")
    q.add_argument("--beta-min", type=float, default=0.08, help="v/c min (0.08 = 27 m/s)")
    q.add_argument("--beta-max", type=float, default=0.48, help="v/c max (0.48 = 163 m/s)")
    q.add_argument("--beta-step", type=float, default=0.04)
    q.add_argument("--tau-min", type=float, default=3, help="d/v min (s)")
    q.add_argument("--tau-max", type=float, default=90, help="d/v max (s)")
    q.add_argument("--n-tau", type=int, default=8)
    q.add_argument("--z-thresh", type=float, default=6, help="seuil de detection (plus bas = plus sensible)")
    q.add_argument("--min-sep", type=float, default=20, help="ecart min entre deux detections (s)")
    q.add_argument("--max-candidates", type=int, default=60)
    q.add_argument("--min-db", type=float, default=3)
    q.add_argument("--min-points", type=int, default=40)
    q.add_argument("--max-rms", type=float, default=1.5, help="residu max d'un passage valide (Hz)")
    q.add_argument("--min-contrast", type=float, default=5.0, help="contraste min courbe/temoins (dB)")
    q.add_argument("--outlier-hz", type=float, default=1.5)
    q.add_argument("--outdir", default="passes")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)

    def audio_opts(q):
        q.add_argument("audio")
        q.add_argument("--sr", type=int, default=4000, help="re-echantillonnage (Hz)")
        q.add_argument("--win", type=float, default=1.0, help="fenetre FFT (s) ; 1 s = ~1 Hz de resolution")
        q.add_argument("--hop", type=float, default=0.25, help="pas (s)")
        q.add_argument("--notch", type=lambda s: [float(v) for v in s.split(",")], default=[],
                       help="bourdonnements a ignorer, ex: 60,120,180")

    q = sp.add_parser("spectro")
    audio_opts(q)
    q.add_argument("--fmin", type=float, default=40)
    q.add_argument("--fmax", type=float, default=600)
    q.add_argument("--tmin", type=float)
    q.add_argument("--tmax", type=float)
    q.add_argument("-o", "--output", default="spectro.png")
    q.set_defaults(fn=cmd_spectro)

    q = sp.add_parser("extract")
    audio_opts(q)
    q.add_argument("--tmin", type=float, required=True)
    q.add_argument("--tmax", type=float, required=True)
    q.add_argument("--fmin", type=float, required=True)
    q.add_argument("--fmax", type=float, required=True)
    q.add_argument("--max-slope", type=float, default=15, help="pente max de la crete (Hz/s)")
    q.add_argument("--penalty", type=float, default=0.3, help="penalite par saut de bin (dB)")
    q.add_argument("--min-db", type=float, default=4, help="SNR min pour garder un point")
    q.add_argument("--plot", action="store_true")
    q.add_argument("-o", "--output", default="pass.csv")
    q.set_defaults(fn=cmd_extract)

    q = sp.add_parser("fit")
    q.add_argument("ridge")
    q.add_argument("--temp-c", type=float, default=15, help="temperature de l'air (vitesse du son)")
    q.add_argument("--outlier-hz", type=float, default=1.5, help="seuil min d'aberrance (Hz)")
    q.add_argument("-o", "--output", default="pass.json")
    q.set_defaults(fn=cmd_fit)

    q = sp.add_parser("locate")
    q.add_argument("passes", nargs="+", help="fichiers JSON produits par 'fit' ou 'detect'")
    add_locate_args(q)
    q.set_defaults(fn=cmd_locate)

    q = sp.add_parser("trajectoire", help="localisation par comparaison directe aux trajectoires (avions qui tournent)")
    q.add_argument("passes", nargs="+", help="fichiers JSON produits par 'fit' ou 'detect'")
    q.add_argument("--tracks", required=True)
    q.add_argument("--start", required=True, help="debut estime de l'enregistrement (UTC ISO)")
    q.add_argument("--start-uncert", type=float, default=600, help="incertitude sur le debut (s)")
    q.add_argument("--audio", help="audio d'origine, si les passages n'ont pas encore de raie suivie")
    q.add_argument("--bbox", help="lat1,lon1,lat2,lon2 pour limiter la zone")
    q.add_argument("--props-only", action="store_true")
    q.add_argument("--temp-c", type=float, default=15)
    q.add_argument("--geoid-n", type=float, default=0.0)
    q.add_argument("--ground-elev", type=float, default=None)
    q.add_argument("--no-auto-elev", action="store_true")
    q.add_argument("--max-dist", type=float, default=12000, help="distance max au sol entre le lieu et l'avion (m)")
    q.add_argument("--max-refine", type=int, default=150, help="lieux affines")
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--top", type=int, default=10)
    q.add_argument("--others", nargs="*", default=[], help="passages non utilises (JSON) : verifie apres coup si le "
                   "lieu trouve les explique aussi")
    q.add_argument("--decoys", default="", help="decalages (s) d'heures impossibles, ex: -7200,7200 : meme recherche "
                                                "la ou le lieu ne peut pas etre, pour mesurer ce que donne le hasard")
    q.add_argument("--bb-top", type=int, default=40)
    q.add_argument("--bb-radius", type=float, default=3500)
    q.add_argument("--bb-weight", type=float, default=0.25)
    q.add_argument("--bb-min", type=int, default=3)
    q.add_argument("--progress", action="store_true", help="lignes @@PROGRESS pour l'interface")
    q.add_argument("-o", "--output", default="candidates.csv")
    q.set_defaults(fn=cmd_trajectoire)

    q = sp.add_parser("detect", help="detection automatique des passages")
    audio_opts(q)
    add_detect_args(q)
    q.add_argument("--workers", type=int, default=1, help="processus en parallele")
    q.add_argument("--temp-c", type=float, default=15)
    q.set_defaults(fn=cmd_detect)

    q = sp.add_parser("auto", help="detection + localisation en une commande")
    audio_opts(q)
    add_detect_args(q)
    add_locate_args(q, tracks_required=False)
    q.add_argument("--use", type=int, default=2, help="nombre de meilleurs passages a utiliser")
    q.set_defaults(fn=cmd_auto)

    q = sp.add_parser("tracks-adsblol")
    q.add_argument("folder")
    q.add_argument("--start", required=True)
    q.add_argument("--end", required=True)
    q.add_argument("--bbox")
    q.add_argument("--max-alt-ft", type=float, default=None, help="ignore les points plus hauts (allege le CSV)")
    q.add_argument("-o", "--output", default="tracks.csv")
    q.set_defaults(fn=cmd_tracks_adsblol)

    q = sp.add_parser("demo")
    q.add_argument("--outdir", default=".")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--gain", type=float, default=0.06, help="volume des avions (0 = aucun avion)")
    q.add_argument("--ground", type=float, default=0, help="altitude du sol du lieu cache (m)")
    q.add_argument("--baro-bias", type=float, default=0, help="erreur de l'altitude barometrique (m)")
    q.add_argument("--geoid-n", type=float, default=0, help="ondulation du geoide (m)")
    q.set_defaults(fn=cmd_demo)

    add_check_parser(sp)
    return p


def add_check_parser(sub):
    q = sub.add_parser("check", help="diagnostic sur une position connue (quels avions expliquent les passages)")
    q.add_argument("passes", nargs="+")
    q.add_argument("--tracks", required=True)
    q.add_argument("--lat", type=float, required=True)
    q.add_argument("--lon", type=float, required=True)
    q.add_argument("--start", required=True)
    q.add_argument("--start-uncert", type=float, default=600)
    q.add_argument("--temp-c", type=float, default=15.0)
    q.add_argument("--geoid-n", type=float, default=0.0)
    q.add_argument("--ground-elev", type=float, default=None)
    q.add_argument("--near-km", type=float, default=10.0)
    q.add_argument("-o", "--output")
    q.set_defaults(fn=cmd_check)


def main():
    a = build_parser().parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
