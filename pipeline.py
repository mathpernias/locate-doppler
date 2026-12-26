"""Fonctions de l'application, sans interface : infos audio, telechargement et conversion
des traces ADS-B (adsb.lol), detection des passages, localisation."""
import csv
import datetime as dt
import glob
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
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
    "Belgique + Pays-Bas": (49.4, 2.5, 53.6, 7.3),
    "Europe de l'Ouest": (35.0, -11.0, 60.0, 20.0),
}


# --------------------------------------------------------------------------- audio
def audio_info(path, name=None):
    """Duree (s), date de creation des metadonnees (UTC) et heure lue dans le nom du fichier. name : nom d'origine,
    si l'application a renomme le fichier."""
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
    m = re.search(r"(?<!\d)(\d{1,2})[\s_]*h[\s_]*(\d{2})(?!\d)", os.path.basename(name or path))
    if m and int(m.group(1)) < 24:
        name_time = (int(m.group(1)), int(m.group(2)))
    return dict(duration=dur, created_utc=created, name_time=name_time)


CLOCK_TOL_S = 20.0     # un telephone est a l'heure a quelques secondes pres ; au-dela, le lieu trouve est suspect


def file_clock(info, tz):
    """Debut a la seconde pres (Timestamp UTC) si l'heure des metadonnees est confirmee par celle du nom du fichier,
    sinon None : seule, l'heure des metadonnees peut etre celle du debut, de la fin ou d'une conversion."""
    if info.get("from_youtube") or info.get("created_utc") is None or not info.get("name_time"):
        return None
    start = guess_start(info, tz)[0]
    h, mi = info["name_time"]
    gap = (start.hour * 60 + start.minute - h * 60 - mi + 720) % 1440 - 720
    return start.tz_convert("UTC") if abs(gap) <= 1 else None


def guess_start(info, tz):
    """Debut probable de l'enregistrement (Timestamp local) + explication.
    Sur iPhone (Dictaphone), creation_time est l'heure de FIN ; le nom contient l'heure de debut."""
    if info.get("start_utc") is not None:          # extrait d'un direct YouTube : heure connue
        return info["start_utc"].tz_convert(tz), info.get("start_why", "")
    if info.get("from_youtube"):
        return None, "vidéo YouTube sans heure d'enregistrement connue"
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


# --------------------------------------------------------------------------- YouTube
YT_DIR = os.path.join(JOBS_DIR, "youtube")


def parse_hms(txt):
    """'1:02:03', '62:03', '3723', '1h02m03s', '1h30', '90m', '45s' -> secondes (None si vide)."""
    s = (txt or "").strip().lower().replace(",", ".").replace(" ", "")
    if not s:
        return None
    if ":" in s:
        parts = s.split(":")
        if len(parts) > 3 or not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
            raise ValueError(f"horodatage illisible : « {txt} »")
        return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m(?:in)?)?(?:(\d+(?:\.\d+)?)s?)?", s)
    if not m or not any(m.groups()):
        raise ValueError(f"horodatage illisible : « {txt} »")
    h, mi, se = m.groups()
    if h and mi is None and se and "s" not in s:      # '1h30' = 1 h 30 min
        mi, se = se, None
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(se or 0)


def fmt_hms(sec):
    sec = int(round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def yt_url_start(url):
    """Debut indique dans le lien (…&t=1h2m3s ou ?t=3723)."""
    m = re.search(r"[?&#](?:t|start)=([0-9hms.]+)", url or "")
    try:
        return parse_hms(m.group(1)) if m else None
    except ValueError:
        return None


def js_runtime():
    """Moteur JavaScript exige par yt-dlp pour YouTube (deno installe par pip, sinon deno/node du systeme)."""
    try:
        import deno
        exe = deno.find_deno_bin()
        if exe and os.path.exists(exe):
            return {"deno": {"path": exe}}
    except Exception:  # noqa: BLE001
        pass
    for name in ("deno", "node", "bun"):
        exe = shutil.which(name)
        if exe:
            return {name: {"path": exe}}
    return None


def _yt(extra=None, browser=None):
    import yt_dlp
    o = dict(quiet=True, no_warnings=True, noprogress=True, noplaylist=True, socket_timeout=30, retries=5,
             no_color=True)
    rt = js_runtime()
    if rt:
        o["js_runtimes"] = rt
    if browser and os.path.isfile(os.path.expanduser(browser)):      # fichier cookies.txt exporte
        o["cookiefile"] = os.path.expanduser(browser)
    elif browser:
        o["cookiesfrombrowser"] = (browser,)
    o.update(extra or {})
    return yt_dlp.YoutubeDL(o)


COOKIE_HELP = ("Solutions : choisis Firefox (connecté à YouTube) dans « Cookies du navigateur », ou exporte un "
               "fichier cookies.txt avec l'extension « Get cookies.txt LOCALLY » (Chrome/Edge/Firefox) en étant "
               "sur youtube.com, puis indique ce fichier.")


def _is_cookie_error(msg):
    m = msg.lower()
    return any(k in m for k in ("dpapi", "decrypt", "could not copy", "could not find", "cookie database",
                                "keyring", "failed to load cookies", "cookies.txt"))


def _yt_error(e):
    msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e)).replace("ERROR: ", "").strip()
    if _is_cookie_error(msg):
        if "dpapi" in msg.lower():
            return RuntimeError("Impossible de lire les cookies de Chrome/Edge/Brave : sur Windows, ces navigateurs "
                                "les chiffrent d'une façon que yt-dlp ne sait plus déchiffrer. " + COOKIE_HELP)
        return RuntimeError("Lecture des cookies impossible (" + msg.splitlines()[0][:160] + "). " + COOKIE_HELP)
    if "not a bot" in msg or "Sign in" in msg or "logged-in" in msg or "login" in msg.lower() \
            or "--cookies" in msg:
        return RuntimeError("Le site demande d'être connecté (ou de prouver qu'on n'est pas un robot). Connecte-toi "
                            "au site dans ton navigateur, puis donne ses cookies à l'app. " + COOKIE_HELP
                            + f"\n\nMessage d'origine : {msg.splitlines()[0][:250]}")
    if "Unsupported URL" in msg:
        return RuntimeError("Ce lien n'est pas reconnu : il faut la page d'une vidéo (YouTube, Twitch, Vimeo, X, "
                            "Facebook, archive.org…) ou un lien direct vers un fichier audio/vidéo.")
    return RuntimeError(msg[:400])


def yt_info(url, browser=None):
    """Infos de la video. Si les cookies demandes sont illisibles, reessaie sans cookies."""
    try:
        return _yt_info(url, browser)
    except RuntimeError as e:
        if not browser or not str(e).startswith(("Lecture des cookies", "Impossible de lire les cookies")):
            raise
        print(f"cookies illisibles ({str(e)[:90]}…) : nouvel essai sans cookies")
        try:
            return _yt_info(url, None)
        except RuntimeError as e2:
            if str(e2).startswith("Le site demande"):   # le site exige les cookies : on montre la vraie cause
                raise e from None
            raise


def _yt_info(url, browser):
    try:
        with _yt(browser=browser) as y:
            info = y.extract_info(url, download=False, process=False)
            if info.get("_type") in ("playlist", "multi_video"):
                n = len(list(info.get("entries") or []))
                raise RuntimeError(f"Ce lien contient plusieurs vidéos ou fichiers ({n}) : ouvre celle que tu veux "
                                   "et colle le lien de cette vidéo seule.")
            info = y.extract_info(url, download=False)
    except RuntimeError:
        raise
    except Exception as e:  # noqa: BLE001
        raise _yt_error(e) from None
    live = info.get("live_status")
    if live in ("is_live", "is_upcoming"):
        raise RuntimeError("Ce direct n'est pas terminé : le site ne permet de télécharger la rediffusion "
                           "complète qu'une fois le direct fini.")
    t_live = (info.get("release_timestamp") or info.get("timestamp")) if live in ("was_live", "post_live") else None
    up = info.get("upload_date")
    key = re.sub(r"[^A-Za-z0-9_-]", "_", f"{info.get('extractor_key', 'web')}_{info['id']}")[:80]
    if live is None and info.get("timestamp") and info.get("extractor_key") == "TwitchVod":
        t_live = info["timestamp"]                     # rediffusion Twitch : horodatage = debut du direct
    return dict(id=key, url=info.get("webpage_url") or url, title=info.get("title") or info["id"], browser=browser,
                duration=info.get("duration"),
                channel=info.get("channel") or info.get("uploader") or "",
                live_start_utc=pd.Timestamp(t_live, unit="s", tz="UTC") if t_live else None,
                upload_date=dt.datetime.strptime(up, "%Y%m%d").date() if up else None)


def yt_download(url, t_start=None, t_end=None, out_dir=".", progress=None, browser=None):
    """Telecharge la piste audio de la video (une seule fois, gardee en cache), puis coupe [t_start, t_end]
    sans reencodage. Telecharger toute la piste par morceaux est bien plus rapide que de lire seulement
    l'extrait : YouTube bride les lectures en continu a la vitesse de lecture.
    Renvoie (chemin de l'extrait, infos)."""
    meta = yt_info(url, browser)
    vid, total = meta["id"], meta["duration"]
    t0 = max(0.0, t_start or 0.0)
    t1 = min(t_end, total) if (t_end and total) else (t_end or total)
    if total and t0 >= total:
        raise ValueError(f"Le début ({fmt_hms(t0)}) est après la fin de la vidéo ({fmt_hms(total)}).")
    if t1 is not None and t1 - t0 < 60:
        raise ValueError("L'extrait doit durer au moins 1 minute (idéalement 1 h ou plus).")
    print(f"{meta['title']} — {meta['channel']}")
    print(f"extrait : {fmt_hms(t0)} -> {fmt_hms(t1) if t1 else 'fin'}"
          + (f" sur {fmt_hms(total)}" if total else ""))
    os.makedirs(YT_DIR, exist_ok=True)
    have = [f for f in glob.glob(os.path.join(YT_DIR, vid + ".*")) if not f.endswith((".part", ".ytdl"))]
    if have:
        src = have[0]
        print("piste audio déjà téléchargée : réutilisée")
    else:
        last = [-1.0]

        def hook(d):
            if d.get("status") == "downloading":
                done = d.get("downloaded_bytes") or 0
                tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                frac = done / tot if tot else 0.0
                if frac - last[0] >= 0.05 or (frac >= 1 and last[0] < 1):
                    last[0] = frac
                    spd = d.get("speed") or 0
                    print(f"téléchargement de la piste audio : {frac:4.0%} de {tot / 1e6:.0f} Mo"
                          + (f" ({spd / 1e6:.1f} Mo/s)" if spd else ""))
                    if progress:
                        progress(0.95 * frac, "Téléchargement de la piste audio")
        opts = dict(format="bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio/best",
                    outtmpl=os.path.join(YT_DIR, vid + ".%(ext)s"), http_chunk_size=10 * 2 ** 20,
                    concurrent_fragment_downloads=4, progress_hooks=[hook], continuedl=True)
        try:
            with _yt(opts, meta.get("browser")) as y:
                y.download([meta.get("url") or url])
        except Exception as e:  # noqa: BLE001
            raise _yt_error(e) from None
        have = [f for f in glob.glob(os.path.join(YT_DIR, vid + ".*")) if not f.endswith((".part", ".ytdl"))]
        if not have:
            raise RuntimeError("yt-dlp n'a produit aucun fichier.")
        src = have[0]
    if progress:
        progress(0.97, "Découpe de l'extrait")
    tag = f"{int(t0)}-{int(t1) if t1 else 'fin'}"
    out = os.path.join(out_dir, f"youtube_{vid}_{tag}.mka")
    cmd = [D.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t0:.3f}", "-i", src]
    if t1:
        cmd += ["-t", f"{t1 - t0:.3f}"]
    cmd += ["-map", "0:a:0", "-vn", "-c", "copy", out]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("découpe ffmpeg impossible : " + (r.stderr.strip().splitlines() or ["?"])[-1])
    meta.update(t_start=t0, t_end=t1, source=src)
    if meta["live_start_utc"] is not None:
        meta["start_utc"] = meta["live_start_utc"] + pd.Timedelta(seconds=t0)
        meta["start_why"] = (f"début du direct ({meta['live_start_utc'].tz_convert('UTC'):%d/%m/%Y %H:%M} UTC) "
                             f"+ {fmt_hms(t0)} ; à une ou deux minutes près")
    print(f"extrait prêt : {os.path.basename(out)}")
    return out, meta


# --------------------------------------------------------------------------- traces ADS-B
def utc_days(t0, t1):
    d0 = dt.datetime.fromtimestamp(t0, dt.timezone.utc).date()
    d1 = dt.datetime.fromtimestamp(t1, dt.timezone.utc).date()
    out = []
    while d0 <= d1:
        out.append(d0)
        d0 += dt.timedelta(days=1)
    return out


def track_window(center_ts, uncert, dur, margin=900.0):
    """Fenetre des traces a lire et jours UTC necessaires. La marge (avions qui arrivent ou repartent
    autour de l'enregistrement) ne fait pas charger un jour d'archive de plus a elle seule :
    on ne garde que les jours qui chevauchent vraiment la periode possible de l'enregistrement."""
    core_lo, core_hi = center_ts - uncert, center_ts + uncert + dur
    days = utc_days(core_lo, core_hi - 0.001)   # fin exactement a minuit : pas de jour suivant
    day0 = dt.datetime.combine(days[0], dt.time(0), dt.timezone.utc).timestamp()
    day1 = dt.datetime.combine(days[-1], dt.time(0), dt.timezone.utc).timestamp() + 86400
    return max(core_lo - margin, day0), min(core_hi + margin, day1 - 0.001), days


def _head(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    try:
        with D.http_open(req, timeout=30) as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:
        return None


# Variantes de nom des archives adsb.lol ; « 0tmp » est utilise par ex. fin mai et debut juin 2025.
INSTANCES = ("prod-0", "prod-0tmp", "prod-1", "prod-1tmp")


def list_assets(day):
    """Fichiers de l'archive adsb.lol d'un jour UTC : [(nom, url, taille)]."""
    tagday = day.strftime("%Y.%m.%d")
    repo = f"adsblol/globe_history_{day.year}"
    for inst in INSTANCES:
        tag = f"v{tagday}-planes-readsb-{inst}"
        try:   # 1) API GitHub
            req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=UA)
            with D.http_open(req, timeout=30) as r:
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


ADSBLOL_FIRST_DAY = dt.date(2023, 1, 1)   # adsb.lol ne publie pas d'archives plus anciennes
NO_ARCHIVE_HELP = ("Pour une date plus ancienne : OpenSky Network (accès chercheur gratuit, sur demande, requêtes "
                   "SQL) ou ADS-B Exchange (payant ; échantillons gratuits seulement le 1er de chaque mois). "
                   "Exporte les traces en CSV puis indique le fichier dans « Fichier de traces externe ».")


def adsblol_covers(day):
    return day >= ADSBLOL_FIRST_DAY


def _day_dir(day):
    return os.path.join(DATA_DIR, day.strftime("%Y-%m-%d"))


def _manifest(day):
    return os.path.join(_day_dir(day), "complet.json")


def local_archive(day, extra_dirs=()):
    """Archive d'un jour deja sur le disque, sans reseau.
    Renvoie (chemins, verifiee) : verifiee=True si un telechargement complet a ete confirme
    (manifeste), False si des fichiers ont ete trouves sans pouvoir confirmer qu'ils sont complets."""
    man = _manifest(day)
    if os.path.exists(man):
        try:
            parts = json.load(open(man))["parts"]
            if parts and all(os.path.isfile(p) and os.path.getsize(p) == size for p, size in parts):
                return [p for p, _ in parts], True
        except (ValueError, KeyError, TypeError):
            pass
    tag = day.strftime("%Y.%m.%d")
    for d in [_day_dir(day), *[x for x in extra_dirs if x]]:
        if not os.path.isdir(d):
            continue
        for inst in INSTANCES:
            base = os.path.join(d, f"v{tag}-planes-readsb-{inst}.tar")
            if os.path.isfile(base):
                return [base], False
            parts = sorted(p for p in glob.glob(base + ".a?") if os.path.isfile(p))
            if parts:
                return parts, False
    return None, False


def day_status(day, extra_dirs=()):
    paths, ok = local_archive(day, extra_dirs)
    if ok:
        return "déjà téléchargées ✓"
    return "trouvées sur le disque" if paths else "à télécharger"


def download_day(day, progress=None, extra_dirs=()):
    """Archive d'un jour : reutilise ce qui est deja sur le disque (cache ou dossier donne),
    reprend un telechargement interrompu, et ne telecharge que ce qui manque."""
    if not adsblol_covers(day):
        raise RuntimeError(f"adsb.lol n'a pas d'archives pour le {day:%d/%m/%Y} : elles commencent en "
                           f"{ADSBLOL_FIRST_DAY:%Y}. " + NO_ARCHIVE_HELP)
    paths, verified = local_archive(day, extra_dirs)
    if verified:
        if progress:
            progress(1.0, f"Archive du {day:%d/%m/%Y} déjà téléchargée")
        return paths
    try:
        assets = list_assets(day)
    except Exception:  # noqa: BLE001
        assets = []
    if not assets:
        if paths:   # hors ligne : on utilise ce qui est la, sans pouvoir verifier
            print(f"! impossible de vérifier l'archive du {day:%d/%m/%Y} en ligne : utilisation des fichiers locaux")
            return paths
        raise RuntimeError(f"Les traces du {day:%d/%m/%Y} (UTC) ne sont pas (encore) publiées par adsb.lol "
                           "ou GitHub est injoignable. Elles paraissent en général le lendemain.")
    folder = _day_dir(day)
    os.makedirs(folder, exist_ok=True)
    search = [folder, *[x for x in extra_dirs if x and os.path.isdir(x)]]
    total = sum(s for _, _, s in assets) or 1
    done = 0
    final = []
    for name, url, size in assets:
        found = next((os.path.join(d, name) for d in search if os.path.isfile(os.path.join(d, name))
                      and (not size or os.path.getsize(os.path.join(d, name)) == size)), None)
        if found:
            final.append((found, os.path.getsize(found)))
            done += size
            continue
        path = os.path.join(folder, name)
        tmp = path + ".part"
        start = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if size and start >= size:
            start = 0
        hdr = dict(UA, Range=f"bytes={start}-") if start else UA
        with D.http_open(urllib.request.Request(url, headers=hdr), timeout=60) as r:
            if start and getattr(r, "status", 200) != 206:   # le serveur ignore la reprise
                start = 0
            done += start
            if start:
                print(f"reprise du téléchargement de {name} à {start / 1e6:.0f} Mo")
            with open(tmp, "ab" if start else "wb") as fh:
                while True:
                    chunk = r.read(4 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(min(done / total, 1.0),
                                 f"Téléchargement {day:%d/%m/%Y} : {done / 1e9:.2f} / {total / 1e9:.2f} Go")
        if size and os.path.getsize(tmp) != size:
            raise RuntimeError(f"Téléchargement incomplet de {name} : relance, il reprendra où il s'est arrêté.")
        os.replace(tmp, path)
        final.append((path, os.path.getsize(path)))
    json.dump({"parts": final}, open(_manifest(day), "w"), indent=1)
    if progress:
        progress(1.0, f"Archive du {day:%d/%m/%Y} prête ({total / 1e9:.1f} Go)")
    return [p for p, _ in final]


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


def _norm_box(box):
    return (min(box[0], box[2]), max(box[0], box[2]), min(box[1], box[3]), max(box[1], box[3]))


def cached_tracks(t0, t1, box, max_alt_ft=28000):
    """CSV deja converti qui couvre la fenetre et la zone demandees (meme plus grand), ou None."""
    bx = _norm_box(box)
    folder = os.path.join(DATA_DIR, "csv")
    best = None
    for meta in glob.glob(os.path.join(folder, "traces_*.json")):
        try:
            m = json.load(open(meta))
        except ValueError:
            continue
        csv_path = meta[:-5] + ".csv"
        mb = m["box"]
        if (os.path.isfile(csv_path) and m["t0"] <= t0 and m["t1"] >= t1 and m["max_alt_ft"] >= max_alt_ft
                and mb[0] <= bx[0] and mb[1] >= bx[1] and mb[2] <= bx[2] and mb[3] >= bx[3]):
            size = os.path.getsize(csv_path)
            if best is None or size < best[0]:   # le plus petit qui convient = le plus rapide a relire
                best = (size, csv_path)
    return best[1] if best else None


def build_tracks(t0, t1, box, max_alt_ft=28000, progress=None, extra_dirs=()):
    """CSV des traces de la zone/fenetre. Reutilise un CSV deja converti qui couvre la demande,
    sinon convertit depuis l'archive du jour (elle-meme reutilisee si deja telechargee)."""
    hit = cached_tracks(t0, t1, box, max_alt_ft)
    if hit:
        if progress:
            progress(1.0, "Traces déjà converties pour cette zone et cette période (cache)")
        return hit
    days = utc_days(t0, t1)
    key = hashlib.md5(json.dumps([str(days), round(t0 / 60), round(t1 / 60), box, max_alt_ft]).encode()).hexdigest()[:12]
    out_csv = os.path.join(DATA_DIR, "csv", f"traces_{key}.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    bx = _norm_box(box)
    tmp = out_csv + ".part"
    n_pts = 0
    with open(tmp, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(D.TRACK_COLUMNS)
        for day in days:
            parts = download_day(day, progress, extra_dirs)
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
    json.dump(dict(t0=t0, t1=t1, box=bx, max_alt_ft=max_alt_ft, days=[str(d) for d in days]),
              open(out_csv[:-4] + ".json", "w"))
    if progress:
        progress(1.0, f"{n_pts:,} points d'avions dans la zone".replace(",", " "))
    return out_csv


# --------------------------------------------------------------------------- cache Parquet (rapide)
# Chaque jour d'archive est converti UNE fois par grande region, en parallele, dans des fichiers
# Parquet ranges par heure. Une recherche ne lit ensuite que les heures et la zone utiles.
SUPER_REGIONS = {
    "amerique_du_nord": (5.0, -170.0, 75.0, -50.0),
    "europe": (25.0, -30.0, 72.0, 50.0),
    "monde": (-90.0, -180.0, 90.0, 180.0),
}
STORE_MAX_ALT_FT = 28000


def super_region(box):
    """Plus petite grande region qui contient la zone demandee."""
    bx = _norm_box(box)
    for name, sb in SUPER_REGIONS.items():
        s = _norm_box(sb)
        if s[0] <= bx[0] and s[1] >= bx[1] and s[2] <= bx[2] and s[3] >= bx[3]:
            return name
    return "monde"


def _store_dir(region, day):
    return os.path.join(DATA_DIR, "parquet", region, day.strftime("%Y-%m-%d"))


def store_ready(region, day):
    return os.path.exists(os.path.join(_store_dir(region, day), "_complet.json"))


def _loads(raw):
    try:
        import orjson
        return orjson.loads(raw)
    except ImportError:
        return json.loads(raw)


def _decode_batch(job):
    """Travail d'un processus : decompresse et decode un lot de traces, renvoie des colonnes."""
    blobs, bx, max_alt_ft = job
    rows = []
    for name, raw in blobs:
        try:
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            d = _loads(raw)
        except Exception:  # noqa: BLE001
            continue
        rows.extend(D.trace_rows(d, name, -np.inf, np.inf, bx, max_alt_ft))
    if not rows:
        return None
    cols = list(zip(*rows))
    num = lambda c: np.array([np.nan if v is None else v for v in c], dtype=np.float64)
    return {"time": np.array(cols[0], dtype=np.float64), "icao24": list(cols[1]), "callsign": list(cols[2]),
            "type": list(cols[3]), "lat": num(cols[4]), "lon": num(cols[5]), "alt_baro_ft": num(cols[6]),
            "alt_geom_ft": num(cols[7]), "gs_kt": num(cols[8]), "track_deg": num(cols[9])}


def default_workers():
    return max(1, (os.cpu_count() or 2) - 1)


def build_store(day, region, progress=None, extra_dirs=(), workers=None):
    """Convertit l'archive d'un jour en Parquet pour une grande region (une seule fois)."""
    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder = _store_dir(region, day)
    if store_ready(region, day):
        return folder
    parts = download_day(day, progress, extra_dirs)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    bx = _norm_box(SUPER_REGIONS[region])
    day0 = dt.datetime.combine(day, dt.time(0), dt.timezone.utc).timestamp()
    workers = workers or default_workers()
    buffers = {h: [] for h in range(24)}
    counts = {h: 0 for h in range(24)}
    nfile = {h: 0 for h in range(24)}
    total_pts = 0

    def flush(h):
        if not buffers[h]:
            return
        tbl = pa.concat_tables(buffers[h])
        hd = os.path.join(folder, f"h{h:02d}")
        os.makedirs(hd, exist_ok=True)
        pq.write_table(tbl.sort_by("time"), os.path.join(hd, f"part{nfile[h]:03d}.parquet"), compression="zstd")
        nfile[h] += 1
        buffers[h], counts[h] = [], 0

    def absorb(res):
        nonlocal total_pts
        if res is None:
            return
        hours = np.clip(((res["time"] - day0) // 3600).astype(int), 0, 23)
        tbl = pa.table(res)
        for h in np.unique(hours):
            idx = np.nonzero(hours == h)[0]
            buffers[h].append(tbl.take(pa.array(idx)))
            counts[h] += len(idx)
            if counts[h] > 1_500_000:
                flush(h)
        total_pts += len(hours)

    mf = MultiFile(parts)
    t_start = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex, \
            tarfile.open(fileobj=io.BufferedReader(mf, 8 << 20), mode="r|*") as tf:
        pending, batch, size = set(), [], 0
        last = 0.0
        for m in tf:
            if not (m.isfile() and "trace_full_" in m.name):
                continue
            batch.append((os.path.basename(m.name), tf.extractfile(m).read()))
            size += m.size
            if size > 8 << 20:
                pending.add(ex.submit(_decode_batch, (batch, bx, STORE_MAX_ALT_FT)))
                batch, size = [], 0
                while len(pending) >= 3 * workers:   # limite la memoire en vol
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fu in done:
                        absorb(fu.result())
            if progress and time.time() - last > 1:
                last = time.time()
                el = last - t_start
                frac = mf.pos / mf.total
                eta = el / frac * (1 - frac) if frac > 0.02 else None
                pts = f"{total_pts:,}".replace(",", " ")
                progress(frac, f"Conversion {day:%d/%m/%Y} ({workers} cœurs) : {mf.pos / 1e9:.1f} / {mf.total / 1e9:.1f} Go, "
                               f"{pts} points"
                         + (f", encore ~{eta / 60:.0f} min" if eta else ""))
        if batch:
            pending.add(ex.submit(_decode_batch, (batch, bx, STORE_MAX_ALT_FT)))
        for fu in pending:
            absorb(fu.result())
    for h in range(24):
        flush(h)
    json.dump(dict(points=total_pts, region=region, day=str(day), seconds=round(time.time() - t_start)),
              open(os.path.join(folder, "_complet.json"), "w"))
    if progress:
        progress(1.0, f"{day:%d/%m/%Y} converti : {total_pts:,} points en {time.time() - t_start:.0f} s".replace(",", " "))
    return folder


def decoy_shifts(center_ts, uncert, dur, days, n=2):
    """Decalages (s) vers des heures ou l'enregistrement n'a pas pu avoir lieu, pour le test du hasard. On reste
    dans les jours deja necessaires : ce test ne telecharge rien. Liste vide si l'heure est trop floue."""
    day0 = dt.datetime.combine(days[0], dt.time(0), dt.timezone.utc).timestamp()
    day1 = dt.datetime.combine(days[-1], dt.time(0), dt.timezone.utc).timestamp() + 86400
    step = round(2 * uncert + dur + 120)              # aucune heure commune avec la vraie fenetre
    out = []
    for k in range(1, 25):
        for sh in (-k * step, k * step):
            if center_ts + sh - uncert - 120 >= day0 and center_ts + sh + uncert + dur + 60 <= day1:
                out.append(sh)
    return out[:n]


def build_tracks_fast(t0, t1, box, progress=None, extra_dirs=(), workers=None):
    """Prepare la lecture des traces : convertit au besoin les jours (une fois par grande region) et
    renvoie une liste (.lst) des seuls fichiers horaires qui couvrent [t0, t1]."""
    region = super_region(box)
    files = []
    for day in utc_days(t0, t1):
        folder = _store_dir(region, day)
        if not store_ready(region, day):   # conversion lourde et parallele : processus separe
            run_isolated("pipeline.py", ["store", day.isoformat(), region, workers or default_workers(),
                                         *[x for x in extra_dirs if x]], progress)
        day0 = dt.datetime.combine(day, dt.time(0), dt.timezone.utc).timestamp()
        for h in range(24):
            if day0 + (h + 1) * 3600 >= t0 and day0 + h * 3600 <= t1:
                files += sorted(glob.glob(os.path.join(folder, f"h{h:02d}", "*.parquet")))
    sel = os.path.join(DATA_DIR, "selections")
    os.makedirs(sel, exist_ok=True)
    key = hashlib.md5(json.dumps([files, round(t0), round(t1)]).encode()).hexdigest()[:12]
    lst = os.path.join(sel, f"traces_{key}.lst")
    with open(lst, "w", encoding="utf-8") as fh:
        fh.write("\n".join(files))
    if progress:
        progress(1.0, f"Traces prêtes ({len(files)} fichiers horaires)")
    return lst


# --------------------------------------------------------------------------- analyse audio
def run_cli(args):
    """Execute une commande du moteur dans CE processus (etapes legeres, sans parallelisme)."""
    a = D.build_parser().parse_args([str(x) for x in args])
    return a.fn(a)


PROGRESS_TAG = "@@PROGRESS "


def run_isolated(script, args, progress=None):
    """Execute une etape lourde dans un processus Python separe et relaie sa sortie en direct.
    Indispensable sous Windows : les processus de calcul paralleles relancent le script principal ;
    lances depuis l'interface, ils relanceraient l'interface elle-meme. Ici, le script principal est
    la ligne de commande du moteur, protegee par `if __name__ == "__main__"`. La memoire de l'etape
    est aussi rendue des qu'elle se termine."""
    cmd = [sys.executable, "-u", os.path.join(ROOT, script), *[str(x) for x in args]]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    tail = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=ROOT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as pr:
        for line in pr.stdout:
            line = line.rstrip("\n")
            if line.startswith(PROGRESS_TAG):
                if progress:
                    frac, _, txt = line[len(PROGRESS_TAG):].partition(" ")
                    try:
                        progress(float(frac), txt)
                    except ValueError:
                        pass
                continue
            print(line)
            tail = (tail + [line])[-15:]
    if pr.returncode:
        msg = next((l for l in reversed(tail) if l.strip() and not l.startswith(" ")), "erreur inconnue")
        raise RuntimeError(msg if len(msg) < 400 else msg[:400])


def spectro(audio, out_png, tmin=None, tmax=None, fmin=40, fmax=600):
    args = ["spectro", audio, "--fmin", fmin, "--fmax", fmax, "-o", out_png]
    if tmin is not None:
        args += ["--tmin", tmin, "--tmax", tmax]
    run_cli(args)
    return out_png


# Un avion a 40 m/s ou plus fait baisser le son d'au moins 27 % sur un passage complet. Mesure sur trois
# enregistrements : 36 % et plus pour les avions identifies, 11 % au plus pour les raies d'un parc sans avion.
VARIATION_MIN = 0.15


V_MAX_HELICE = 215.0   # m/s (418 kt) : un Dash 8-400 croise a 360 kt, plus le vent arriere


def pitch_drop(r):
    """Variation relative de hauteur de la raie suivie (0,4 = 40 %), ou None sans raie."""
    return max(r["raie_f"]) / min(r["raie_f"]) - 1 if r.get("raie_f") else None


def plausibility(r):
    """Un passage d'avion a helice est-il physiquement credible ? Renvoie (ok, raison)."""
    v, d = r["v_ms"], r["d_slant_m"]
    tau = d / max(v, 1e-6)                        # duree caracteristique du virage de frequence
    t = np.asarray(r["t"])
    avant, apres = (r["t_cpa_rx_s"] - t.min()) / tau, (t.max() - r["t_cpa_rx_s"]) / tau
    drop = pitch_drop(r)
    if drop is not None and drop < VARIATION_MIN:
        return False, "le son ne baisse presque pas : moteur sur place ou machine"
    if v < 40:
        return False, f"trop lent pour un avion ({v / D.KT:.0f} kt)"
    if v > V_MAX_HELICE:
        return False, f"trop rapide pour une hélice ({v / D.KT:.0f} kt)"
    if d < 300:
        return False, f"trop proche ({d:.0f} m) : voiture ou machine ?"
    if d > 15000:
        return False, f"trop loin ({d / 1000:.0f} km)"
    if r["f0_hz"] < 40:
        return False, "fréquence trop basse"
    if tau < 5 or max(avant, apres) > 10:
        return False, "saut brusque plutôt qu'une courbe en S"
    if min(avant, apres) < 0.3:
        return False, "on ne voit qu'un côté de la courbe"
    return True, ""


def speed_spread(r):
    """Rapport max/min de la plage de vitesses compatibles (1 = vitesse bien determinee)."""
    if "v_plage_kt" not in r:
        r["v_plage_kt"] = D.speed_range_kt(r)
    pl = r.get("v_plage_kt")
    return pl[1] / max(pl[0], 1) if pl else 1.0


AMBIGU = 1.5     # au-dela, vitesse et distance se compensent : la courbe ne suffit pas a les separer


def annotate_passes(passes, n_auto=2, min_gap=60):
    """Marque vraisemblance et doublons, puis choisit automatiquement n_auto passages credibles,
    distincts et espaces d'au moins min_gap secondes. Les passages a vitesse mal determinee restent
    utilisables mais passent apres les autres dans le choix automatique."""
    for r in passes:
        ok, why = plausibility(r)
        if r.get("manuel"):     # choisi par l'utilisateur : on previent sans l'exclure
            r["plausible"], r["raison"] = True, ("⚠ " + why) if not ok else ""
        elif r.get("courbe"):   # courbe faible : jugee par la recherche d'ensemble, pas une par une
            r["plausible"], r["raison"] = True, ""
            continue
        else:
            r["plausible"], r["raison"] = ok, why
        if r["plausible"] and not r["raison"] and speed_spread(r) > AMBIGU:
            lo, hi = r["v_plage_kt"]
            r["raison"] = f"⚠ vitesse mal déterminée ({lo}–{hi} kt)"
    good = sorted([r for r in passes if r["plausible"]],
                  key=lambda r: (speed_spread(r) > AMBIGU, -r.get("quality", 0)))
    kept = []
    for r in good:
        twin = None if r.get("courbe") else next((k for k in kept if abs(k["t_cpa_rx_s"] - r["t_cpa_rx_s"]) < 30), None)
        if twin:
            r["plausible"], r["raison"] = False, f"doublon probable de {pass_label(os.path.basename(twin['fichier'])[:-5])}"
        else:
            kept.append(r)
    chosen = []
    for r in kept:
        if len(chosen) < n_auto and all(abs(c["t_cpa_rx_s"] - r["t_cpa_rx_s"]) >= min_gap for c in chosen):
            chosen.append(r)
    for r in passes:
        r["utiliser"] = r in chosen
    if any(r.get("courbe") for r in passes):      # recherche d'ensemble : toutes les courbes, les fausses pesent peu
        chosen = [r for r in passes if r.get("courbe") or r.get("manuel")]
        for r in chosen:
            r["utiliser"] = True
    return chosen


def detect(audio, job_dir, temp_c=15, workers=1, ensemble=False):
    """Passages automatiques. ensemble : toutes les courbes, meme faibles (ensemble.py), au lieu des seuls beaux passages."""
    outdir = os.path.join(job_dir, "passages")
    if os.path.isdir(outdir):   # efface les passages automatiques d'une analyse precedente (garde les manuels)
        for f in os.listdir(outdir):
            if f.startswith(("pass_", "courbe_")) and f.endswith((".json", ".png")):
                os.remove(os.path.join(outdir, f))
    if ensemble:
        run_isolated("ensemble.py", ["courbes", audio, "--outdir", outdir, "--temp-c", temp_c])
    else:
        run_isolated("doppler_locate.py", ["detect", audio, "--outdir", outdir, "--temp-c", temp_c, "--workers", workers])
    passes = []
    for f in sorted(os.listdir(outdir)):
        if f.startswith("courbe_" if ensemble else "pass_") and f.endswith(".json"):
            r = json.load(open(os.path.join(outdir, f)))
            r["fichier"] = os.path.join(outdir, f)
            passes.append(r)
    return passes, os.path.join(outdir, "detections.png")


def manual_pass(audio, job_dir, tmin, tmax, fmin, fmax, temp_c=15, name=None, white=None):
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
    r["v_plage_kt"] = D.speed_range_kt(r)
    if white is None:
        white = D.whiten_spectrogram(*D.compute_spectrogram(x, sr, 1.0, 0.25, fmax=1400))
    D.add_ridges([r], white)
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
           max_refine=300, auto_elev=True, box=None, same_aircraft=False, workers=1, speed_tol=0.15, dist_tol=0.3,
           time_tol=8, match_radius=3000, heard=()):
    out = os.path.join(job_dir, "candidats.csv")
    args = ["locate", *pass_files, "--tracks", tracks_csv, "--audio", audio, "--start", start_utc,
            "--start-uncert", uncert_s, "--temp-c", temp_c, "--max-refine", max_refine, "--top", 10,
            "--match-radius", match_radius, "--time-tol", time_tol, "--speed-tol", speed_tol, "--dist-tol", dist_tol,
            "-o", out]
    if box:   # le CSV peut couvrir une zone plus grande (cache reutilise)
        args += ["--bbox", ",".join(str(v) for v in box)]
    if props_only:
        args.append("--props-only")
    if same_aircraft:
        args.append("--allow-same-aircraft")
    args += ["--workers", workers]
    extra = [h for h in heard if h not in pass_files]
    if extra:
        args += ["--heard", *extra]
    if not auto_elev:
        args.append("--no-auto-elev")
    run_isolated("doppler_locate.py", args)
    res = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    return res, out.replace(".csv", "_best.png")


def locate_trajectory(pass_files, tracks_csv, audio, start_utc, uncert_s, job_dir, temp_c=15, props_only=True,
                      max_refine=150, box=None, workers=1, decoys=(), auto_elev=True, progress=None, others=()):
    """Compare la raie entiere de chaque passage aux trajectoires ADS-B (voir doppler_locate.py trajectoire).
    others : passages non utilises, a expliquer apres coup. Renvoie (candidats, image des courbes, ecarts obtenus
    par hasard, passages non utilises)."""
    out = os.path.join(job_dir, "candidats.csv")
    base = out[:-4]
    for f in (out, base + "_best.png", base + "_traces.json", base + "_hasard.json", base + "_autres.json"):
        if os.path.exists(f):                          # ne jamais montrer l'image d'un calcul precedent
            os.remove(f)
    args = ["trajectoire", *pass_files, "--tracks", tracks_csv, "--audio", audio, "--start", start_utc,
            "--start-uncert", uncert_s, "--temp-c", temp_c, "--max-refine", max_refine, "--workers", workers,
            "--progress", "-o", out]
    if box:
        args.append("--bbox=" + ",".join(str(v) for v in box))
    if decoys:
        args.append("--decoys=" + ",".join(str(v) for v in decoys))
    if props_only:
        args.append("--props-only")
    if not auto_elev:
        args.append("--no-auto-elev")
    if others:
        args += ["--others", *others]
    run_isolated("doppler_locate.py", args, progress)
    res = pd.read_csv(out, keep_default_na=False) if os.path.exists(out) else pd.DataFrame()
    seen = json.load(open(base + "_autres.json")) if os.path.exists(base + "_autres.json") else []
    chance = json.load(open(base + "_hasard.json"))["hasard_hz"] if os.path.exists(base + "_hasard.json") else []
    return res, base + "_best.png", chance, seen


def locate_ensemble(pass_files, tracks_csv, start_utc, uncert_s, job_dir, temp_c=15, box=None, workers=1, auto_elev=True,
                    progress=None):
    """Lieu et heure qui expliquent le plus de courbes a la fois (voir ensemble.py lieu). Renvoie (candidats, image)."""
    out = os.path.join(job_dir, "candidats.csv")
    base = out[:-4]
    for f in (out, base + "_best.png", base + "_traces.json", base + "_hasard.json", base + "_autres.json"):
        if os.path.exists(f):                          # ne jamais montrer l'image d'un calcul precedent
            os.remove(f)
    args = ["lieu", *pass_files, "--tracks", tracks_csv, "--start", start_utc, "--start-uncert", uncert_s, "--temp-c", temp_c,
            "--bbox=" + ",".join(str(v) for v in box), "--workers", workers, "--progress", "-o", out]
    if not auto_elev:
        args.append("--no-auto-elev")
    run_isolated("ensemble.py", args, progress)
    try:
        res = pd.read_csv(out, keep_default_na=False)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        res = pd.DataFrame()
    return res, base + "_best.png"


def distance_km(lat1, lon1, lat2, lon2):
    return float(np.hypot((lat1 - lat2) * 111.2, (lon1 - lon2) * 111.2 * np.cos(np.radians(lat1))))


def distinct_places(res, min_km=2.0, n=8):
    """Lieux vraiment differents (a plus de min_km les uns des autres), du meilleur au moins bon."""
    out = []
    for _, r in res.iterrows():
        if all(distance_km(r.lat, r.lon, q.lat, q.lon) > min_km for q in out):
            out.append(r)
        if len(out) == n:
            break
    return out


def confidence(res, chance=(), n_passes=2, method="trajectoire", clock=None, others=()):
    """Niveau de confiance (« elevee », « moyenne », « faible ») et raisons, en phrases pour l'utilisateur.

    clock : debut exact lu dans le fichier (file_clock) ; un lieu qui exige une autre heure n'est qu'une piste.
    others : passages non utilises (locate_trajectory). Mesure : au vrai lieu, au moins un est explique (polder 2 sur
    2, Oyster Bay 1 sur 4) ; a quatre faux lieux, un seul sur douze. Aucun explique : un niveau de moins.

    Methode par trajectoire : on compare l'ecart obtenu a celui que donne le hasard (meme recherche a des heures
    impossibles). Mesures sur deux enregistrements au lieu connu : 0,2 a 0,4 fois le hasard quand le lieu est bon et
    la courbe parlante, environ 0,8 pour des courbes droites (bon lieu aussi) ; 0,88 a 1,2 quand le bon avion est
    retire des donnees. D'ou 0,6 (elevee) et 0,8 (moyenne). Deux enregistrements seulement : a revoir avec d'autres."""
    best = res.iloc[0]
    places = distinct_places(res)
    other = places[1] if len(places) > 1 else None
    margin = float(other.rank_score - best.rank_score) if other is not None else float("inf")
    hz = float(best.residual_hz)
    noise_ok = float(best.get("near_aircraft", 0) or 0) >= 8 and float(best.get("broadband_z", 0) or 0) >= 3
    why = []
    if method == "ensemble":
        # Le deuxieme lieu, choisi parmi des milliers, montre ce que donne le hasard. Mesures : 6,5 a 15 points d'avance
        # pour les trois lieux connus, 4 au plus entre deux lieux dus au hasard (heures impossibles).
        lead = float(best.score - other.score) if other is not None else 0.0
        ok, total = int(best.expliquees), int(best.courbes)
        level = "élevée" if lead >= 10 and ok >= 5 else "moyenne" if lead >= 6 and ok >= 3 else "faible"
        why.append(f"{ok} courbes sur {total} correspondent à un avion réel vu de ce lieu")
        why.append(f"ce lieu a {lead:.0f} point{'s' if lead >= 1.5 else ''} d'avance sur le suivant" + (
            "" if level == "élevée" else " : c'est assez net, mais pas certain" if level == "moyenne" else
            ", autant que ce que donne le hasard. Un enregistrement plus long ou une heure plus précise aiderait"))
    elif method != "trajectoire":
        level = "élevée" if hz < 1.0 and margin > 0.3 else "moyenne" if hz < 1.5 and margin > 0.1 else "faible"
        if n_passes == 1 and level != "faible":
            level = "moyenne" if level == "élevée" else "faible"
            why.append("un seul passage : un lieu en miroir, de l'autre côté de la route de l'avion, reste possible")
        if hz >= 1.5:
            why.append(f"les courbes collent mal ({hz:.1f} Hz ; un bon accord est sous 1 Hz) : l'avion entendu n'est "
                       "peut-être pas dans les données")
    else:
        ratio = hz / max(min(chance), 1e-6) if chance else None
        if ratio is None:
            level = "moyenne" if hz < 1.0 and margin > 0.3 else "faible"
            why.append("test du hasard impossible (heure trop floue ou traces externes) : la confiance est limitée")
        elif ratio <= 0.6 and margin >= 0.3:
            level = "élevée"
            why.append(f"l'accord est {1 / max(ratio, 0.01):.1f} fois meilleur que ce que donne le hasard")
        elif ratio <= 0.8 and margin >= 0.3 and noise_ok:
            level = "élevée"
            why.append("l'accord est meilleur que le hasard, et le bruit des autres avions proches le confirme")
        elif (ratio <= 0.8 and margin >= 0.03) or (noise_ok and margin >= 0.3):
            level = "moyenne"
            why.append("l'accord est un peu meilleur que ce que donne le hasard" if ratio <= 0.8 else
                       "le hasard donne un accord aussi bon, mais le bruit des autres avions proches va dans ce sens")
        else:
            level = "faible"
            why.append("à des heures où l'enregistrement n'a pas pu avoir lieu, on trouve un accord aussi bon : "
                       "ce lieu peut être un hasard. Ajoute un passage, ou réduis l'incertitude sur l'heure")
        if hz >= 2.0 and level != "faible":
            level = "faible"
            why.append(f"les courbes collent mal ({hz:.1f} Hz) : retire les passages douteux")
    if others:
        ok = sum(bool(r["explique"]) for r in others)
        if ok:
            why.append(f"{ok} passage{'s' if ok > 1 else ''} non utilisé{'s' if ok > 1 else ''} sur {len(others)} "
                       f"s'explique{'nt' if ok > 1 else ''} aussi depuis ce lieu")
        else:
            level = {"élevée": "moyenne"}.get(level, "faible")
            why.append("depuis ce lieu, aucun avion n'explique " + ("l'autre passage entendu" if len(others) == 1 else
                       f"les {len(others)} autres passages entendus"))
    if clock is not None:
        late = (pd.Timestamp(best.start_utc) - pd.Timestamp(clock)).total_seconds()
        if abs(late) > CLOCK_TOL_S:
            level = "faible"
            why.append(f"ce lieu exige que l'horloge du téléphone soit fausse de {abs(late):.0f} s, ce qui est peu "
                       "probable")
    if other is None:
        why.append("aucun autre lieu possible trouvé")
    else:
        why.append(f"le deuxième lieu possible est à {distance_km(best.lat, best.lon, other.lat, other.lon):.0f} km"
                   + ("" if method == "ensemble" else f" ({other.residual_hz:.2f} Hz, contre {hz:.2f} Hz ici)"))
    return level, why


def check_point(pass_files, tracks_csv, lat, lon, start_utc, uncert_s, job_dir, temp_c=15):
    """Diagnostic sur une position connue (voir doppler_locate.py check)."""
    out = os.path.join(job_dir, "verification.json")
    run_isolated("doppler_locate.py", ["check", *pass_files, "--tracks", tracks_csv, "--lat", lat, "--lon", lon,
                                       "--start", start_utc, "--start-uncert", uncert_s, "--temp-c", temp_c,
                                       "-o", out])
    return json.load(open(out))


def parse_latlon(txt):
    """'51.71588, 5.19204' / '51.71588 5.19204' / lien Google Maps (@lat,lon) -> (lat, lon)."""
    m = re.search(r"(-?\d{1,2}(?:\.\d+)?)\s*[,; ]\s*(-?\d{1,3}(?:\.\d+)?)", (txt or "").replace("@", " "))
    if not m:
        raise ValueError("Position illisible : écris « latitude, longitude », par ex. 51.71588, 5.19204")
    lat, lon = float(m.group(1)), float(m.group(2))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Latitude ou longitude hors limites.")
    return lat, lon


# --------------------------------------------------------------------------- ecoute
def read_clip(audio, t0, t1, sr=16000):
    """Extrait [t0, t1] de l'audio (mono, sr Hz) sans charger tout le fichier."""
    raw = subprocess.run([D.ffmpeg_exe(), "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{max(0.1, t1 - t0):.3f}",
                          "-i", audio, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64), sr


def clip_wav(audio, t0, t1, passe=None, harmonics=(1, 2, 3), width=0.03):
    """WAV (octets) d'un extrait. Avec `passe`, ne garde que la raie de l'avion et ses harmoniques en
    suivant la raie suivie, sinon la courbe Doppler ajustee (masque temps-frequence), puis amplifie : on entend l'avion."""
    from scipy import signal
    from scipy.io import wavfile
    x, sr = read_clip(audio, t0, t1)
    if len(x) == 0:
        return b""
    if passe is not None:
        nper, hop = 4096, 1024                         # simple precision : 4 min d'extrait tiennent en ~200 Mo
        f, tt, Z = signal.stft(x.astype(np.float32), sr, nperseg=nper, noverlap=nper - hop)
        if passe.get("raie_t"):                        # raie suivie, virages compris ; prolongee a plat aux bouts
            fm = np.interp(tt + t0, passe["raie_t"], passe["raie_f"])
        else:
            fm = D.doppler_model(tt + t0, passe["f0_hz"], passe["v_ms"], passe["d_slant_m"],
                                 passe["t_cpa_emit_s"], passe["c_ms"])
        mask = np.zeros(Z.shape, dtype=bool)
        for h in harmonics:
            mask |= np.abs(f[:, None] - h * fm[None, :]) <= width * h * fm[None, :] + 2.0
        _, y = signal.istft(Z * mask, sr, nperseg=nper, noverlap=nper - hop)
        x = y[:len(x)]
    x = x - np.mean(x)
    fade = min(len(x) // 2, int(0.05 * sr))
    if fade:
        ramp = np.linspace(0, 1, fade)
        x[:fade] *= ramp
        x[-fade:] *= ramp[::-1]
    peak = np.max(np.abs(x)) or 1.0
    buf = io.BytesIO()
    wavfile.write(buf, sr, (x / peak * 0.9 * 32767).astype(np.int16))
    return buf.getvalue()


def pass_window(r, dur, margin=5.0, max_len=300.0):
    t = r["raie_t"] if r.get("raie_t") else r["t"]
    t0, t1 = float(min(t)) - margin, float(max(t)) + margin
    if t1 - t0 > max_len:
        mid = r["t_cpa_rx_s"]
        t0, t1 = mid - max_len / 2, mid + max_len / 2
    return max(0.0, t0), min(dur, t1)


# --------------------------------------------------------------------------- figures lisibles
def spec_data(audio):
    """Spectrogramme de tout l'audio (0-1000 Hz, 0,25 s), garde en memoire pour les vues."""
    x, sr = D.load_audio(audio, 4000)
    f, t, L = D.compute_spectrogram(x, sr, 1.0, 0.25, fmax=1000)
    return dict(f=f, t=t, L=L.astype(np.float16), dur=len(x) / sr)


def pass_label(name):
    if name.startswith("pass_"):
        return "P" + name[5:]
    if name.startswith("courbe_"):
        return "C" + name[7:]
    if name.startswith("manuel_"):
        return "M" + name.split("_")[1]
    return name


def _mmss(v, _=None):
    v = max(0, int(round(v)))
    return f"{v // 3600}:{v % 3600 // 60:02d}:{v % 60:02d}" if v >= 3600 else f"{v // 60}:{v % 60:02d}"


def _draw(ax, spec, t0, t1, fmin, fmax, passes, vmax=None, fontsize=9):
    from matplotlib.ticker import FuncFormatter
    f, t, L = spec["f"], spec["t"], spec["L"]
    fi = (f >= fmin) & (f <= fmax)
    ti = (t >= t0) & (t <= t1)
    img = L[np.ix_(fi, ti)].astype(np.float32)
    k = img.shape[1] // 1500                                  # inutile de dessiner plus fin que l'ecran (memoire)
    if k > 1:
        img = img[:, : img.shape[1] // k * k].reshape(img.shape[0], -1, k).max(2)
    k = img.shape[0] // 700
    if k > 1:
        img = img[: img.shape[0] // k * k].reshape(-1, k, img.shape[1]).max(1)
    if vmax is None:
        vmax = float(np.percentile(img, 99.5)) if img.size else 10
    if img.size:
        ax.imshow(img, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=vmax,
                  extent=[t[ti][0], t[ti][-1], f[fi][0], f[fi][-1]], interpolation="nearest")
    for p in passes:
        raie = p.get("raie")                                  # raie suivie (virages compris), sinon modele droit
        lo, hi = (raie[0][0], raie[0][-1]) if raie else (p["tmin"], p["tmax"])
        if hi < t0 or lo > t1:
            continue
        doubtful = not p["used"] and not p.get("plausible", True)
        tm = np.linspace(max(lo, t0), min(hi, t1), 300)
        curve = (lambda q: np.interp(q, raie[0], raie[1])) if raie else (
            lambda q: D.doppler_model(q, p["f0"], p["v"], p["d"], p["tc"], p["c"]))
        fm = curve(tm)
        if doubtful:                                          # passage douteux : trait discret, sans etiquette
            ax.plot(tm, fm, ":", color="#9e9e9e", lw=0.7, alpha=0.7)
            continue
        col = "#4dd0e1" if p["used"] else "#e0e0e0"
        off = 0.02 * (fmax - fmin)                            # decalee vers le haut pour laisser voir la raie
        ax.plot(tm, fm + off, "-", color=col, lw=1.8 if p["used"] else 1.0, alpha=0.95)
        tx = min(max(p["tcpa"], max(lo, t0)), min(hi, t1))
        fy = float(curve(np.array([tx]))[0]) + 2.2 * off
        if fmin < fy < fmax * 0.95:
            ax.text(tx, fy, p["label"], color="black", fontsize=fontsize, fontweight="bold",
                    ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.2", fc=col, ec="none"))
    ax.set_xlim(t0, t1)
    ax.set_ylim(fmin, fmax)
    ax.xaxis.set_major_formatter(FuncFormatter(_mmss))
    ax.set_ylabel("Hz")
    return vmax


def fig_overview(spec, passes, row_s=600, fmin=30, fmax=450):
    """Vue d'ensemble decoupee en lignes de 10 min, passages detectes surlignes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dur = spec["dur"]
    rows = max(1, int(np.ceil((dur - 120) / row_s)))  # un reste de moins de 2 min allonge les lignes
    row_s = max(row_s, dur / rows)
    fig, axs = plt.subplots(rows, 1, figsize=(14, 1.9 * rows + 0.5), squeeze=False)
    f = spec["f"]
    sub = spec["L"][(f >= fmin) & (f <= fmax), ::8].astype(np.float32)
    vmax = float(np.percentile(sub, 99.5)) if sub.size else 10
    for i in range(rows):
        _draw(axs[i][0], spec, i * row_s, (i + 1) * row_s, fmin, fmax, passes, vmax, fontsize=8)
    axs[-1][0].set_xlabel("temps (min:s)")
    fig.tight_layout(h_pad=0.4)
    return fig


def fig_zoom(spec, t0, t1, fmin, fmax, passes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 4.2))
    _draw(ax, spec, t0, t1, fmin, fmax, passes, fontsize=10)
    ax.set_xlabel("temps (min:s)")
    fig.tight_layout()
    return fig


def passes_for_plot(passes, name_fn):
    out = []
    for r in passes:
        out.append(dict(label=pass_label(name_fn(r)), used=bool(r.get("utiliser")),
                        plausible=bool(r.get("plausible", True)), f0=r["f0_hz"], v=r["v_ms"],
                        d=r["d_slant_m"], tc=r["t_cpa_emit_s"], c=r["c_ms"], tcpa=r["t_cpa_rx_s"],
                        tmin=float(min(r["t"])), tmax=float(max(r["t"])),
                        raie=[r["raie_t"], r["raie_f"]] if r.get("raie_t") else None))
    return out


# --------------------------------------------------------------------------- ligne de commande
def _cli():
    """python pipeline.py store AAAA-MM-JJ region coeurs [dossiers d'archives...]"""
    if len(sys.argv) >= 5 and sys.argv[1] == "store":
        day = dt.date.fromisoformat(sys.argv[2])

        def prog(f, txt):
            print(f"{PROGRESS_TAG}{f:.4f} {txt}", flush=True)
        build_store(day, sys.argv[3], prog, tuple(sys.argv[5:]), int(sys.argv[4]))
    else:
        print(_cli.__doc__)
        sys.exit(2)


if __name__ == "__main__":
    _cli()
