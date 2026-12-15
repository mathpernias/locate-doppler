"""Fonctions de l'application, sans interface : infos audio, telechargement et conversion
des traces ADS-B (adsb.lol), detection des passages, localisation."""
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import urllib.request

import numpy as np
import pandas as pd

import doppler_locate as D

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "donnees_adsb")
JOBS_DIR = os.path.join(ROOT, "travaux")
UA = {"User-Agent": "doppler-locate-app"}

REGIONS = {
    "Sud du Québec (Montréal, Québec, Sherbrooke)": (44.5, -76.0, 47.5, -70.0),
    "Québec + Ontario + Nord-Est américain": (40.0, -84.0, 49.5, -64.0),
    "États-Unis continentaux": (24.0, -125.0, 50.0, -66.0),
    "Canada (sud) + États-Unis": (24.0, -130.0, 55.0, -52.0),
    "France": (41.0, -5.5, 51.5, 10.0),
    "Europe de l'Ouest": (35.0, -11.0, 60.0, 20.0),
}


# --------------------------------------------------------------------------- audio
def audio_info(path):
    """Duree (s), date de creation des metadonnees (UTC) et heure lue dans le nom du fichier."""
    r = subprocess.run([D.ffmpeg_exe(), "-hide_banner", "-i", path], capture_output=True, text=True,
                       errors="replace")
    txt = r.stderr
    dur = None
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", txt)
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    created = None
    m = re.search(r"creation_time\s*:\s*(\S+)", txt) or re.search(r"\bdate\s*:\s*(\d{4}-\d{2}-\d{2}\S*)", txt)
    if m:
        try:
            created = pd.Timestamp(m.group(1))
            created = created.tz_localize("UTC") if created.tzinfo is None else created.tz_convert("UTC")
        except ValueError:
            created = None
    name_time = None
    m = re.search(r"(\d{1,2})\s*h\s*(\d{2})", os.path.basename(path))
    if m and int(m.group(1)) < 24:
        name_time = (int(m.group(1)), int(m.group(2)))
    return dict(duration=dur, created_utc=created, name_time=name_time)


def guess_start(info, tz):
    """Debut probable de l'enregistrement (Timestamp local) + explication.
    Sur iPhone (Dictaphone), creation_time est l'heure de FIN ; le nom contient l'heure de debut."""
    c, dur = info["created_utc"], info["duration"] or 0
    if c is None:
        return None, "pas d'heure dans les métadonnées"
    as_start, as_end = c.tz_convert(tz), (c - pd.Timedelta(seconds=dur)).tz_convert(tz)
    if info["name_time"]:
        h, mi = info["name_time"]
        cands = {"début": as_start, "fin": as_end}
        best = min(cands, key=lambda k: abs((cands[k].hour * 60 + cands[k].minute) - (h * 60 + mi)))
        return cands[best], f"métadonnées = {best} de l'enregistrement (cohérent avec « {h} h {mi:02d} » du nom)"
    return as_end, "métadonnées supposées = fin de l'enregistrement (comme sur iPhone)"


# --------------------------------------------------------------------------- traces ADS-B
def utc_days(t0, t1):
    d0 = dt.datetime.fromtimestamp(t0, dt.timezone.utc).date()
    d1 = dt.datetime.fromtimestamp(t1, dt.timezone.utc).date()
    out = []
    while d0 <= d1:
        out.append(d0)
        d0 += dt.timedelta(days=1)
    return out


def _head(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:
        return None


def list_assets(day):
    """Fichiers de l'archive adsb.lol d'un jour UTC : [(nom, url, taille)]."""
    tagday = day.strftime("%Y.%m.%d")
    repo = f"adsblol/globe_history_{day.year}"
    for inst in ("prod-0", "prod-1"):
        tag = f"v{tagday}-planes-readsb-{inst}"
        try:   # 1) API GitHub
            req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                rel = json.load(r)
            assets = sorted([(a["name"], a["browser_download_url"], a["size"]) for a in rel.get("assets", [])
                             if ".tar" in a["name"]])
            if assets:
                return assets
        except Exception:
            pass
        # 2) plan B : on devine les noms (archive entiere ou decoupee en .aa, .ab, ...)
        base = f"https://github.com/{repo}/releases/download/{tag}/{tag}.tar"
        size = _head(base)
        if size:
            return [(f"{tag}.tar", base, size)]
        parts = []
        for suf in ("aa", "ab", "ac", "ad", "ae", "af", "ag", "ah"):
            size = _head(f"{base}.{suf}")
            if not size:
                break
            parts.append((f"{tag}.tar.{suf}", f"{base}.{suf}", size))
        if parts:
            return parts
    return []


def download_day(day, progress=None):
    """Telecharge (ou reutilise) l'archive d'un jour. progress(fraction, texte)."""
    assets = list_assets(day)
    if not assets:
        raise RuntimeError(f"Les traces du {day:%d/%m/%Y} (UTC) ne sont pas (encore) publiées par adsb.lol. "
                           "Elles paraissent en général le lendemain : réessaie plus tard.")
    folder = os.path.join(DATA_DIR, day.strftime("%Y-%m-%d"))
    os.makedirs(folder, exist_ok=True)
    total = sum(s for _, _, s in assets) or 1
    done = 0
    paths = []
    for name, url, size in assets:
        path = os.path.join(folder, name)
        paths.append(path)
        if os.path.exists(path) and (not size or os.path.getsize(path) == size):
            done += size
            continue
        tmp = path + ".part"
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(tmp, "wb") as fh:
            while True:
                chunk = r.read(4 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if progress:
                    progress(min(done / total, 1.0), f"Téléchargement {day:%d/%m/%Y} : {done / 1e9:.2f} / {total / 1e9:.2f} Go")
        os.replace(tmp, path)
    if progress:
        progress(1.0, f"Archive du {day:%d/%m/%Y} prête ({total / 1e9:.1f} Go)")
    return paths


class MultiFile(io.RawIOBase):
    """Lit plusieurs fichiers a la suite comme un seul (archive decoupee .aa, .ab...)."""

    def __init__(self, paths):
        self.paths, self.i, self.fh, self.pos = list(paths), 0, None, 0
        self.total = sum(os.path.getsize(p) for p in self.paths)

    def readable(self):
        return True

    def readinto(self, b):
        while self.i < len(self.paths):
            if self.fh is None:
                self.fh = open(self.paths[self.i], "rb")
            n = self.fh.readinto(b)
            if n:
                self.pos += n
                return n
            self.fh.close()
            self.fh = None
            self.i += 1
        return 0


def build_tracks(t0, t1, box, max_alt_ft=28000, progress=None):
    """CSV des traces de la zone/fenetre (en cache). box = (lat1, lon1, lat2, lon2)."""
    days = utc_days(t0, t1)
    key = hashlib.md5(json.dumps([str(days), round(t0 / 60), round(t1 / 60), box, max_alt_ft]).encode()).hexdigest()[:12]
    out_csv = os.path.join(DATA_DIR, "csv", f"traces_{key}.csv")
    if os.path.exists(out_csv):
        if progress:
            progress(1.0, "Traces déjà converties (cache)")
        return out_csv
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    bx = (min(box[0], box[2]), max(box[0], box[2]), min(box[1], box[3]), max(box[1], box[3]))
    tmp = out_csv + ".part"
    n_pts = 0
    with open(tmp, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(D.TRACK_COLUMNS)
        for day in days:
            parts = download_day(day, progress)
            mf = MultiFile(parts)
            with tarfile.open(fileobj=io.BufferedReader(mf, 8 << 20), mode="r|*") as tf:
                for k, m in enumerate(tf):
                    if not (m.isfile() and "trace_full_" in m.name):
                        continue
                    raw = tf.extractfile(m).read()
                    if raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                    try:
                        d = json.loads(raw)
                    except ValueError:
                        continue
                    for row in D.trace_rows(d, os.path.basename(m.name), t0, t1, bx, max_alt_ft):
                        w.writerow(row)
                        n_pts += 1
                    if progress and k % 2000 == 0:
                        progress(mf.pos / mf.total, f"Conversion {day:%d/%m/%Y} : {mf.pos / 1e9:.1f} / "
                                 f"{mf.total / 1e9:.1f} Go lus, {n_pts:,} points gardés".replace(",", " "))
    os.replace(tmp, out_csv)
    if progress:
        progress(1.0, f"{n_pts:,} points d'avions dans la zone".replace(",", " "))
    return out_csv


# --------------------------------------------------------------------------- analyse audio
def run_cli(args):
    a = D.build_parser().parse_args([str(x) for x in args])
    return a.fn(a)


def spectro(audio, out_png, tmin=None, tmax=None, fmin=40, fmax=600):
    args = ["spectro", audio, "--fmin", fmin, "--fmax", fmax, "-o", out_png]
    if tmin is not None:
        args += ["--tmin", tmin, "--tmax", tmax]
    run_cli(args)
    return out_png


def detect(audio, job_dir, temp_c=15):
    outdir = os.path.join(job_dir, "passages")
    run_cli(["detect", audio, "--outdir", outdir, "--temp-c", temp_c])
    passes = []
    for f in sorted(os.listdir(outdir)):
        if f.startswith("pass_") and f.endswith(".json"):
            r = json.load(open(os.path.join(outdir, f)))
            r["fichier"] = os.path.join(outdir, f)
            passes.append(r)
    return passes, os.path.join(outdir, "detections.png")


def manual_pass(audio, job_dir, tmin, tmax, fmin, fmax, temp_c=15, name=None):
    """Passage designe a la main (fenetre temps/frequence) : suivi de crete, ajustement, puis
    re-suivi dans un couloir etroit autour de la courbe ajustee (evite les bourdonnements)."""
    c = D.speed_of_sound(temp_c)
    x, sr = D.load_audio(audio, 4000)
    dur = len(x) / sr
    f, t, L = D.compute_spectrogram(x, sr, 1.0, 0.25, fmax=fmax * 1.6)
    tt, ff, snr = D.track_ridge(f, t, L, fmin, fmax, tmin, tmax, 3, 1.0)
    k = snr >= 4
    if k.sum() < 15:
        raise RuntimeError("Pas assez de points nets dans cette fenêtre : élargis-la ou vise mieux la courbe.")
    p, rms = D.fit_pass(tt[k], ff[k], c)
    marge = max(20.0, (tmax - tmin) * 0.3)      # on prolonge un peu la zone designee
    w0, w1 = max(0.0, tmin - marge), min(dur, tmax + marge)
    g = k
    for tol in (0.02, 0.012):
        tt, ff, snr = D.guided_extract(f, t, L, lambda q: D.doppler_model(q, *p, c), w0, w1, tol)
        k = snr >= 3
        p, _ = D.fit_pass(tt[k], ff[k], c, p_init=p)
        res = np.abs(D.doppler_model(tt, *p, c) - ff)
        g = k & (res < max(1.0, 4 * 1.4826 * np.median(res[k])))
        p, rms = D.fit_pass(tt[g], ff[g], c, p_init=p)
    f0, v, d, tc = p
    r = dict(f0_hz=f0, v_ms=v, v_kt=v / D.KT, d_slant_m=d, t_cpa_emit_s=tc, t_cpa_rx_s=tc + d / c, rms_hz=rms,
             c_ms=c, temp_c=temp_c, duration_s=dur, n_points=int(g.sum()), quality=float(g.sum() / (rms + 0.3)),
             contrast_db=float("nan"), manuel=True, t=tt[g].tolist(), f=ff[g].tolist())
    outdir = os.path.join(job_dir, "passages")
    os.makedirs(outdir, exist_ok=True)
    name = name or f"manuel_{int(tmin)}_{int(tmax)}"
    path = os.path.join(outdir, name + ".json")
    json.dump(r, open(path, "w"), indent=1)
    r["fichier"] = path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fi = (f > fmin - 15) & (f < fmax + 15)
    ti = (t > w0) & (t < w1)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.pcolormesh(t[ti], f[fi], L[np.ix_(fi, ti)], shading="auto", cmap="magma", vmin=0)
    ax.plot(tt[g], ff[g], "c.", ms=2, label="points retenus")
    tm = np.linspace(w0, w1, 400)
    ax.plot(tm, D.doppler_model(tm, *p, c), "w--", lw=0.8, label="modèle Doppler")
    ax.set_xlabel("temps (s)")
    ax.set_ylabel("Hz")
    ax.legend(fontsize=8)
    ax.set_title(f"{v / D.KT:.0f} kt, distance min {d:.0f} m, résidu {rms:.2f} Hz")
    fig.tight_layout()
    png = path.replace(".json", ".png")
    fig.savefig(png, dpi=100)
    plt.close(fig)
    return r, png


# --------------------------------------------------------------------------- localisation
def locate(pass_files, tracks_csv, audio, start_utc, uncert_s, job_dir, temp_c=15, props_only=True,
           max_refine=300, auto_elev=True):
    out = os.path.join(job_dir, "candidats.csv")
    args = ["locate", *pass_files, "--tracks", tracks_csv, "--audio", audio, "--start", start_utc,
            "--start-uncert", uncert_s, "--temp-c", temp_c, "--max-refine", max_refine, "--top", 10,
            "--match-radius", 3000, "--time-tol", 8, "-o", out]
    if props_only:
        args.append("--props-only")
    if not auto_elev:
        args.append("--no-auto-elev")
    run_cli(args)
    res = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    return res, out.replace(".csv", "_best.png")
