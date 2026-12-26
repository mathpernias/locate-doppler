"""Application : depose un enregistrement audio -> detection des passages d'avions (Doppler),
telechargement des traces ADS-B du jour, altitude du sol, localisation.
Lancement : python -m streamlit run app.py   (ou double-clic sur Lancer.bat)"""
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402

st.set_page_config(page_title="Localiser un son par le Doppler des avions", page_icon="✈️", layout="wide")
S = st.session_state


# --------------------------------------------------------------------------- utilitaires
class LogBox:
    """Affiche en direct les dernieres lignes imprimees par le moteur."""

    def __init__(self, ph, n=14):
        self.ph, self.n, self.buf = ph, n, ""

    def write(self, s):
        self.buf += s
        lines = [l for l in self.buf.replace("\r", "\n").split("\n") if l.strip()]
        self.ph.code("\n".join(lines[-self.n:]) or " ", language=None)

    def flush(self):
        pass


def step(label, fn, *args, fatal=True, **kw):
    """Execute une etape avec journal en direct ; en cas d'erreur, arrete la page (fatal) ou renvoie None."""
    with st.status(label, expanded=True) as box:
        ph = st.empty()
        try:
            with contextlib.redirect_stdout(LogBox(ph)):
                out = fn(*args, **kw)
        except (SystemExit, Exception) as e:  # noqa: BLE001
            box.update(label=f"{label} — " + ("échec" if isinstance(e, SystemExit) else "erreur"), state="error")
            st.error(str(e) if isinstance(e, (SystemExit, RuntimeError)) else f"{type(e).__name__} : {e}")
            if fatal:
                st.stop()
            return None
        box.update(label=f"{label} ✓", state="complete", expanded=False)
        return out


def quick(label, fn, *args, **kw):
    """Variante sans encadre (utilisable dans un expander) : simple indicateur d'attente."""
    with st.spinner(label + "…"):
        try:
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                return fn(*args, **kw)
        except SystemExit as e:
            st.error(str(e))
        except Exception as e:  # noqa: BLE001
            st.error(f"{type(e).__name__} : {e}")
    return None


def folder_size(path):
    tot = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


km = P.distance_km


def remember(key, value):
    """Garde un reglage d'une session a l'autre (reglages.json)."""
    if cfg.get(key) != value:
        cfg[key] = value
        json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False)


def progress_step(label, fn, *args, fatal=True, **kw):
    """Etape longue avec barre de progression au-dessus du journal."""
    bar = st.progress(0.0, label + "…")
    try:
        return step(label, fn, *args, fatal=fatal,
                    progress=lambda f, txt: bar.progress(min(max(f, 0.0), 1.0), txt), **kw)
    finally:
        bar.empty()


# --------------------------------------------------------------------------- reglages
cfg_path = os.path.join(P.ROOT, "reglages.json")
try:
    cfg = json.load(open(cfg_path, encoding="utf-8"))
except (OSError, ValueError):
    cfg = {}
ZONES = [*P.REGIONS, "Personnalisée"]
FUSEAUX = ["America/Toronto", "America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles",
           "America/Halifax", "Europe/Paris", "Europe/London", "UTC"]
METHODES = ["Toutes les courbes (conseillé)", "Quelques passages choisis", "En ligne droite (ancienne méthode)"]

with st.sidebar:
    st.header("Réglages")
    region_name = st.selectbox("Zone de recherche", ZONES, key="w_zone",
                               index=ZONES.index(cfg["zone"]) if cfg.get("zone") in ZONES else 0,
                               help="Plus la zone est petite, plus c'est rapide et moins il y a de fausses pistes.")
    remember("zone", region_name)
    if region_name == "Personnalisée":
        c1, c2 = st.columns(2)
        b0 = cfg.get("zone_perso", [44.5, -76.0, 47.5, -70.0])
        la1 = c1.number_input("Latitude min", value=b0[0], format="%.2f")
        lo1 = c2.number_input("Longitude min", value=b0[1], format="%.2f")
        la2 = c1.number_input("Latitude max", value=b0[2], format="%.2f")
        lo2 = c2.number_input("Longitude max", value=b0[3], format="%.2f")
        box = (la1, lo1, la2, lo2)
        remember("zone_perso", list(box))
        if la1 >= la2 or lo1 >= lo2:
            st.error("Le minimum doit être plus petit que le maximum.")
            st.stop()
    else:
        box = P.REGIONS[region_name]
    tz_def = cfg.get("fuseau") if cfg.get("fuseau") in FUSEAUX else "Europe/Paris" if box[1] > -20 else "America/Toronto"
    tz = st.selectbox("Fuseau horaire de l'enregistrement", FUSEAUX, index=FUSEAUX.index(tz_def), key="w_tz")
    if S.get("w_tz_vu", tz) != tz:                 # seulement si l'utilisateur l'a choisi
        remember("fuseau", tz)
    S.w_tz_vu = tz
    temp_c = st.slider("Température au sol ce jour-là (°C)", -30, 40, 15,
                       help="Fixe la vitesse du son. Une erreur de 10 °C décale le lieu : cherche la météo du jour.")

    with st.expander("Recherche"):
        method = st.radio("Méthode", METHODES, key="w_method",
                          help="Toutes les courbes : relève même les plus faibles, jets compris, et cherche le lieu "
                               "qui en explique le plus à la fois. Quelques passages choisis : compare un à quatre "
                               "beaux passages au vol réel des avions ; utile si l'enregistrement est court. En ligne "
                               "droite : suppose un avion qui vole tout droit, et se trompe dès qu'il tourne.")
        by_all, by_traj = method == METHODES[0], method != METHODES[2]
        props_only = st.checkbox("Avions à hélice seulement", True, disabled=by_all,
                                 help="Hélicoptères compris. Les jets ne produisent quasiment pas de raie nette.")
        chance_test = st.checkbox("Test du hasard", True, disabled=by_all or not by_traj,
                                  help="Refait la recherche à des heures où l'enregistrement n'a pas pu avoir lieu, "
                                       "pour savoir si le résultat peut être une coïncidence. Double à peu près le temps "
                                       "de calcul, sans rien télécharger.")
        max_refine = st.select_slider("Lieux affinés", [150, 300, 600, 1000], 150 if by_traj else 600,
                                      key=f"w_refine_{by_traj}", disabled=by_all, help="Plus = plus sûr mais plus lent.")
        same_ac, speed_tol, dist_tol, time_tol, match_r = False, 0.15, 0.3, 8, 3000
        if not by_traj:
            same_ac = st.checkbox("Autoriser le même avion pour deux passages", False, key="w_same_ac")
            if st.radio("Tolérances", ["normales", "larges"], horizontal=True, key="w_tol",
                        help="Larges : vitesse ±35 %, distance ±60 %, accord entre passages ±20 s et ±5 km. "
                             "Utile quand une courbe est courte ou bruitée.") == "larges":
                speed_tol, dist_tol, time_tol, match_r = 0.35, 0.6, 20, 5000
        workers = st.slider("Cœurs utilisés", 1, os.cpu_count() or 2, P.default_workers())
    with st.expander("Automatisation"):
        n_auto = st.select_slider("Passages proposés", [2, 3, 4], 2, disabled=by_all)
        auto_run = st.checkbox("Chercher les passages dès le dépôt du fichier", cfg.get("auto_run", False))
        remember("auto_run", auto_run)
        no_review = st.checkbox("Localiser sans me faire vérifier les passages", False,
                                help="Déconseillé : la détection se trompe parfois (bourdonnements, voitures).")
    with st.expander("Traces et cache"):
        arch_dir = st.text_input("Dossier d'archives adsb.lol déjà téléchargées", cfg.get("archives_dir", ""),
                                 placeholder=(r"ex. C:\Users\moi\Downloads" if os.name == "nt" else "ex. ~/Downloads"),
                                 help="Fichiers v2026.09.08-planes-readsb-prod-0.tar.aa / .ab… : utilisés tels quels, "
                                      "sans retéléchargement.").strip().strip('"')
        remember("archives_dir", arch_dir)
        arch_dir = os.path.expanduser(arch_dir)
        if arch_dir and not os.path.isdir(arch_dir):
            st.caption(":orange[Dossier introuvable]")
        extra_dirs = (arch_dir,) if arch_dir and os.path.isdir(arch_dir) else ()
        ext_raw = st.text_input("Fichier de traces externe", cfg.get("traces_externes", ""),
                                placeholder="CSV OpenSky / ADS-B Exchange, ou .parquet",
                                help="Remplace adsb.lol, par exemple pour une date d'avant 2023. Colonnes reconnues : "
                                     "time, icao24, lat, lon, altitude (geoaltitude / baroaltitude / alt_ft), "
                                     "vitesse (velocity / gs), cap.").strip().strip('"')
        remember("traces_externes", ext_raw)
        ext_tracks = os.path.expanduser(ext_raw)
        if ext_tracks and not os.path.isfile(ext_tracks):
            st.caption(":orange[Fichier de traces introuvable]")
            ext_tracks = ""
        used = folder_size(P.DATA_DIR) / 1e9 if os.path.isdir(P.DATA_DIR) else 0
        st.caption(f"Cache des traces : {used:.1f} Go dans `{os.path.basename(P.DATA_DIR)}`")
        old_csv = os.path.join(P.DATA_DIR, "csv")
        if os.path.isdir(old_csv) and st.button(f"Supprimer l'ancien cache CSV ({folder_size(old_csv) / 1e9:.1f} Go)"):
            shutil.rmtree(old_csv, ignore_errors=True)
            st.rerun()
        sure = st.checkbox("Je veux vider tout le cache (chaque jour devra être retéléchargé, ~4 Go)", False,
                           disabled=used == 0)
        if st.button("Vider le cache des traces", disabled=not sure):
            shutil.rmtree(P.DATA_DIR, ignore_errors=True)
            st.rerun()

# --------------------------------------------------------------------------- 1. enregistrement
st.title("✈️ Où ce son a-t-il été enregistré ?")
st.write("Un avion à hélice qui passe laisse une courbe dans le son. En la comparant aux trajets réels des avions ce "
         "jour-là, on retrouve l'endroit du micro.")


def new_job(file_key, name):
    """Nouvel enregistrement : oublie l'analyse precedente (garde les champs de saisie « w_… »)."""
    for k in list(S.keys()):
        if not str(k).startswith("w_"):
            del S[k]
    S.file_key = file_key
    stem = "".join(ch if ch.isalnum() else "_" for ch in os.path.splitext(name)[0])[:40]
    S.job = os.path.join(P.JOBS_DIR, f"{stem}_{file_key}")
    os.makedirs(S.job, exist_ok=True)
    S.passes = []


st.subheader("1 · L'enregistrement", divider="gray")
src_kind = st.radio("Source", ["📁 Fichier audio", "▶️ Lien vidéo (YouTube, Twitch…)"], horizontal=True, key="w_src",
                    label_visibility="collapsed")
if src_kind.endswith("Fichier audio"):
    up = st.file_uploader("Fichier audio (mp3, m4a, wav, mp4…)", label_visibility="collapsed",
                          type=["mp3", "m4a", "wav", "mp4", "aac", "flac", "ogg", "mov", "webm", "mka"])
    if up is None:
        st.info("**Pour que ça marche :** dehors, téléphone immobile et à l'abri du vent, 1 h ou plus. "
                "Note l'heure de début et la température.")
        st.stop()
    file_key = hashlib.md5(f"{up.name}{up.size}".encode()).hexdigest()[:10]
    if S.get("file_key") != file_key:
        new_job(file_key, up.name)
        S.audio = os.path.join(S.job, "audio" + os.path.splitext(up.name)[1].lower())
        with open(S.audio, "wb") as fh:
            fh.write(up.getbuffer())
        S.info = P.audio_info(S.audio, up.name)
        S.just_uploaded = True
else:
    with st.form("yt_form", border=True):
        url = st.text_input("Lien de la vidéo", key="w_yt_url",
                            placeholder="YouTube, Twitch, Vimeo, X, Facebook, archive.org, lien direct .mp3/.mp4…  (un « t=… » dans le lien sert de début)")
        y1, y2, y3 = st.columns([1, 1, 1.2])
        t_a = y1.text_input("Début", key="w_yt_t0", placeholder="ex. 1:00:00 ou 1h",
                            help="Vide = début de la vidéo (ou le « t= » du lien). Formats : 1:02:03, 62:03, "
                                 "3723, 1h02m03s, 1h30, 90m.")
        t_b = y2.text_input("Fin", key="w_yt_t1", placeholder="ex. 2:30:00", help="Vide = jusqu'à la fin.")
        browser = y3.selectbox("Cookies du navigateur", ["aucun", "firefox", "chrome", "edge", "brave", "safari"],
                               key="w_yt_browser",
                               help="Seulement si le site demande d'être connecté ou de prouver qu'on n'est pas un robot : "
                                    "utilise ta session du navigateur (Chrome/Edge doivent être fermés).")
        cookie_file = st.text_input("…ou fichier cookies.txt (optionnel)", key="w_yt_cookiefile",
                                    placeholder=r"ex. C:\Users\moi\Downloads\www.youtube.com_cookies.txt",
                                    help="Utile si YouTube demande une vérification et que tu es sous Chrome/Edge "
                                         "(cookies illisibles sous Windows) : exporte-les avec l'extension « Get "
                                         "cookies.txt LOCALLY » en étant sur youtube.com.").strip().strip('"')
        go_yt = st.form_submit_button("⬇️ Télécharger l'extrait", type="primary")
    st.caption("Seule la piste audio est téléchargée, en entier une seule fois (bien plus rapide que de lire "
               "l'extrait : les sites brident la lecture en continu), puis l'extrait est découpé sans perte. "
               "Changer le début ou la fin ne retélécharge rien. Si la vidéo est la rediffusion d'un direct, "
               "l'heure de début est remplie automatiquement. N'utilise que des vidéos publiques (webcams, défis) "
               "ou les tiennes.")
    if go_yt:
        try:
            if not url.strip():
                raise ValueError("Colle le lien de la vidéo.")
            if cookie_file and not os.path.isfile(os.path.expanduser(cookie_file)):
                raise ValueError(f"Fichier cookies introuvable : {cookie_file}")
            ta = P.parse_hms(t_a)
            ta = P.yt_url_start(url) if ta is None else ta
            tb = P.parse_hms(t_b)
            if tb is not None and ta is not None and tb <= ta:
                raise ValueError("La fin doit être après le début.")
        except ValueError as e:
            st.error(str(e))
            st.stop()
        file_key = hashlib.md5(f"{url.strip()}|{ta}|{tb}".encode()).hexdigest()[:10]
        if S.get("file_key") != file_key or not S.get("info", {}).get("from_youtube"):
            new_job(file_key, "youtube")
            res = step("Téléchargement de l'audio", P.yt_download, url.strip(), ta, tb, S.job, fatal=False,
                       browser=cookie_file or (None if browser == "aucun" else browser))
            if res is None:                      # echec : le prochain clic doit reessayer
                S.pop("file_key", None)
                st.stop()
            path, meta = res
            S.audio = path
            S.info = P.audio_info(path)
            S.info.update(from_youtube=True, start_utc=meta.get("start_utc"), start_why=meta.get("start_why", ""),
                          date_hint=meta.get("upload_date"))
            S.yt_meta = meta
            S.just_uploaded = True
    if not S.get("info", {}).get("from_youtube"):
        st.stop()
    m = S.yt_meta
    st.success(f"**{m['title']}** ({m['channel']}) — extrait {P.fmt_hms(m['t_start'])} → "
               f"{P.fmt_hms(m['t_end']) if m['t_end'] else 'fin'}")

info = S.info
dur = info["duration"] or 0
guess, why = P.guess_start(info, tz)
clock = P.file_clock(info, tz)           # debut a la seconde pres, si le fichier le donne
with st.container(border=True):
    c0, c1, c2, c3 = st.columns([0.8, 1, 1, 1.3], vertical_alignment="bottom")
    c0.metric("Durée", f"{int(dur // 3600)} h {int(dur % 3600 // 60):02d}" if dur >= 3600 else f"{dur / 60:.0f} min")
    d0 = guess.date() if guess is not None else (info.get("date_hint") or dt.date.today())
    t0_ = guess.time().replace(microsecond=0) if guess is not None else dt.time(12, 0)
    day = c1.date_input("Date (locale)", d0, format="DD/MM/YYYY")
    unknown = st.checkbox("Heure inconnue : chercher toute la journée", value=guess is None,
                          help="Beaucoup plus long, et plus de fausses pistes.")
    tm = c2.time_input("Heure de début (locale)", t0_, step=60, disabled=unknown)
    uncert_min = c3.number_input("Incertitude (± minutes)", 0, 720,
                                 1 if clock is not None else 15 if guess is None else 10 if info.get("from_youtube") else 30,
                                 disabled=unknown,
                                 help="Mets-en un peu plus que ton doute réel : si la vraie heure est en dehors, "
                                      "le bon lieu ne peut pas être trouvé.")
    if clock is not None and (unknown or (day, tm.hour, tm.minute) != (guess.date(), guess.hour, guess.minute)):
        clock = None                     # l'utilisateur a corrige l'heure du fichier
    if unknown:
        local_day = pd.Timestamp(dt.datetime.combine(day, dt.time(0, 0))).tz_localize(tz)
        uncert = max(0.0, (86400 - dur) / 2)
        center_utc = (local_day + pd.Timedelta(seconds=uncert)).tz_convert("UTC")
    else:
        center_utc = clock if clock is not None else \
            pd.Timestamp(dt.datetime.combine(day, tm)).tz_localize(tz).tz_convert("UTC")
        uncert = uncert_min * 60.0
    if guess is not None:
        st.caption(f"Heure proposée : {guess:%d/%m/%Y %H:%M:%S} ({why})."
                   + (" Elle est utilisée à la seconde près." if clock is not None else "" if info.get("from_youtube") else
                      " Rien ne la confirme : si le fichier a été copié ou coupé, elle peut être fausse."))
    elif info.get("from_youtube"):
        st.caption("La date de mise en ligne est proposée, mais ce n'est pas forcément le jour de l'enregistrement : "
                   "vérifie dans la description ou à l'image.")
    t_lo, t_hi, days = P.track_window(center_utc.timestamp(), uncert, dur)
    region = P.super_region(box)
    today_utc = dt.datetime.now(dt.timezone.utc).date()
    all_ready = all(P.store_ready(region, d) for d in days)
    old_days = [d for d in days if not P.adsblol_covers(d)]
    not_yet = [d for d in days if d >= today_utc and not P.store_ready(region, d) and not ext_tracks]
    day_txt = ", ".join(f"{d:%d/%m/%Y}" for d in days)
    if ext_tracks:
        st.caption(f"✈️ Trajets des avions : fichier externe `{os.path.basename(ext_tracks)}`.")
    elif old_days:
        st.warning(f"adsb.lol n'a pas d'archives avant {P.ADSBLOL_FIRST_DAY:%Y} : impossible de récupérer les trajets du "
                   f"{', '.join(f'{d:%d/%m/%Y}' for d in old_days)}. {P.NO_ARCHIVE_HELP}")
    elif not_yet:
        st.info(f"Les trajets du {', '.join(f'{d:%d/%m/%Y}' for d in not_yet)} (UTC) seront publiés demain. Tu peux déjà "
                "repérer les passages ; la localisation se fera demain.")
    elif all_ready:
        st.caption(f"✈️ Trajets des avions du {day_txt} : prêts ✓")
    else:
        etats = ", ".join(f"{d:%d/%m/%Y} : {'prêts' if P.store_ready(region, d) else P.day_status(d, extra_dirs)}"
                          for d in days)
        st.caption(f"✈️ Trajets des avions — {etats}. Environ 4 Go par jour à télécharger, une seule fois, au moment de "
                   "localiser.")


# --------------------------------------------------------------------------- calculs
def ensure_tracks():
    """Prepare les traces (telechargement et conversion si besoin) ; arrete la page si c'est impossible."""
    if ext_tracks:
        S.tracks_csv = ext_tracks
        return
    if not_yet:
        st.error(f"Les trajets du {', '.join(f'{d:%d/%m/%Y}' for d in not_yet)} (UTC) ne sont pas encore publiés. "
                 "Reviens demain : tes passages restent dans cette page tant qu'elle est ouverte.")
        st.stop()
    key = (round(t_lo), round(t_hi), tuple(box))
    if S.get("tracks_key") != key or not os.path.exists(S.get("tracks_csv", "")):
        S.tracks_csv = progress_step("Préparation des trajets d'avions", P.build_tracks_fast, t_lo, t_hi, box,
                                     extra_dirs=extra_dirs, workers=workers)
        S.tracks_key = key


def run_locate(pass_files):
    ensure_tracks()
    n = len(pass_files)
    label = f"Localisation avec {n} passage{'s' if n > 1 else ''}"
    S.chance, S.others = [], []
    if by_all:
        S.results, S.best_png = progress_step(
            f"Localisation avec {n} courbe{'s' if n > 1 else ''}", P.locate_ensemble, pass_files, S.tracks_csv,
            center_utc.isoformat(), uncert, S.job, temp_c=temp_c, box=box, workers=workers)
    elif by_traj:
        rest = [r["fichier"] for r in S.passes if r["fichier"] not in pass_files and r.get("plausible", True) and r.get("raie_t")]
        shifts, tracks = [], S.tracks_csv
        if chance_test and not ext_tracks:
            shifts = P.decoy_shifts(center_utc.timestamp(), uncert, dur, days)
            if shifts:                              # memes jours, deja convertis : seulement plus d'heures a lire
                tracks = P.build_tracks_fast(t_lo + min(0, *shifts), t_hi + max(0, *shifts), box)
        S.results, S.best_png, S.chance, S.others = progress_step(
            label, P.locate_trajectory, pass_files, tracks, S.audio, center_utc.isoformat(), uncert, S.job,
            temp_c=temp_c, props_only=props_only, max_refine=max_refine, box=box, workers=workers, decoys=shifts,
            others=rest)
    else:
        S.results, S.best_png = step(label, P.locate, pass_files, S.tracks_csv, S.audio, center_utc.isoformat(), uncert,
                                     S.job, temp_c=temp_c, props_only=props_only, max_refine=max_refine, box=box,
                                     same_aircraft=same_ac, workers=workers, speed_tol=speed_tol, dist_tol=dist_tol,
                                     time_tol=time_tol, match_radius=match_r,
                                     heard=[r["fichier"] for r in S.passes])
    S.loc = dict(n=n, method="ensemble" if by_all else "trajectoire" if by_traj else "droite", noms=[plabel(r) for r in S.passes if r["fichier"] in pass_files],
                 clock=None if clock is None else clock.isoformat())
    S.loc_passes, S.loc_start, S.loc_uncert = list(pass_files), center_utc.isoformat(), uncert
    S.pop("check", None)


# --------------------------------------------------------------------------- 2. passages
def pname(r):
    return os.path.basename(r["fichier"]).replace(".json", "")


def pass_labels(passes):
    """Etiquette unique par passage (P03, M485…). Deux passages manuels qui commencent a la meme seconde
    deviennent M485-790 et M485-812 ; l'etiquette est memorisee dans r['_label']."""
    base = [P.pass_label(pname(r)) for r in passes]
    out = {}
    for r, b in zip(passes, base):
        lab = b
        if base.count(b) > 1:
            parts = pname(r).split("_")
            lab = f"M{parts[1]}-{parts[2]}" if pname(r).startswith("manuel_") and len(parts) > 2 else pname(r)
        k, n = lab, 2
        while k in out:
            k, n = f"{lab} ({n})", n + 1
        r["_label"] = k
        out[k] = r
    return out


def plabel(r):
    return r.get("_label") or P.pass_label(pname(r))


def pass_opinion(r):
    """Avis court sur un passage, en mots simples."""
    why_ = (r.get("raison") or "").replace("⚠ ", "")
    if not r.get("plausible", True):
        return "⚪ " + (why_ or "douteux")
    if by_traj:                                     # la vitesse ajustee ne sert pas : c'est la raie qui compte
        if not r.get("raie_t"):
            return "🟡 raie trop courte à suivre"
        if "vitesse" not in why_ and why_ and "rapide" not in why_:
            return "🟡 " + why_
        return "🟢 raie bien suivie"
    return "🟡 " + why_ if why_ else "🟢 bon"


@st.cache_resource(max_entries=2, show_spinner="Calcul du spectrogramme…")
def get_spec(path, mtime):
    return P.spec_data(path)


@st.cache_resource(max_entries=2, show_spinner="Préparation du suivi des raies…")
def get_white(path, mtime):
    sp = get_spec(path, mtime)
    return P.D.whiten_spectrogram(sp["f"], sp["t"], sp["L"])


def fig_png(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(max_entries=10, show_spinner=False)
def overview_png(path, mtime, pj):
    return fig_png(P.fig_overview(get_spec(path, mtime), json.loads(pj)))


@st.cache_data(max_entries=30, show_spinner=False)
def zoom_png(path, mtime, t0, t1, fmin, fmax, pj):
    return fig_png(P.fig_zoom(get_spec(path, mtime), t0, t1, fmin, fmax, json.loads(pj)))


@st.cache_data(max_entries=40, show_spinner="Préparation de l'extrait…")
def clip_bytes(path, mtime, t0, t1, passe_json=None):
    return P.clip_wav(path, t0, t1, json.loads(passe_json) if passe_json else None)


st.subheader("2 · Les passages d'avions", divider="gray")
if S.passes and S.get("found_all", by_all) != by_all:      # l'autre methode releve d'autres passages
    S.passes, S.results, S.searched = [r for r in S.passes if r.get("manuel")], None, False
    S.sel_version = S.get("sel_version", 0) + 1
    S.pop("goto", None)
S.found_all = by_all
go = st.button("🔎 Chercher les passages" if not S.passes else "🔎 Chercher à nouveau",
               type="secondary" if S.passes else "primary",
               help="Environ 1 min pour 1 h d'enregistrement. Tes passages ajoutés à la main sont gardés.")
if go or (auto_run and S.pop("just_uploaded", False)):
    S.results = None
    manual = [r for r in S.passes if r.get("manuel")]
    found, S.det_png = step("Recherche des passages d'avions dans le son", P.detect, S.audio, S.job, temp_c, workers,
                             ensemble=by_all)
    S.passes = found + manual
    P.annotate_passes(S.passes, n_auto)
    S.searched = True
    S.sel_version = S.get("sel_version", 0) + 1
    S.pop("goto", None)
    auto_files = [r["fichier"] for r in S.passes if r.get("utiliser")]
    if no_review and auto_files:
        run_locate(auto_files)

if S.get("last_method", by_traj) != by_traj:           # les avis changent avec la methode : nouveau tableau
    S.sel_version = S.get("sel_version", 0) + 1
S.last_method = by_traj
mtime = os.path.getmtime(S.audio)
spec = get_spec(S.audio, mtime)
S.passes.sort(key=lambda r: r["t_cpa_rx_s"])          # ordre fixe : le tableau est repere par numero de ligne
labels = pass_labels(S.passes)
sel_key = f"sel_{S.get('sel_version', 0)}"
if S.get("sel_base_for") != sel_key:                  # cases cochees au moment ou la liste a change
    S.sel_base, S.sel_base_for = {k: bool(r.get("utiliser")) for k, r in labels.items()}, sel_key
if sel_key in S:                                      # applique les clics AVANT de dessiner l'image
    edits = S[sel_key].get("edited_rows", {})
    for i, (k, r) in enumerate(labels.items()):
        r["utiliser"] = edits.get(i, {}).get("utiliser", S.sel_base.get(k, False))
pj = json.dumps(P.passes_for_plot(S.passes, plabel))

if S.passes:
    if by_all:
        st.write("Toutes les courbes trouvées sont cochées. **Laisse-les en général toutes** : une courbe fausse pèse peu. "
                 "Décoche seulement celles qui viennent à coup sûr d'autre chose (voiture, machine).")
    else:
        st.write("Coche ceux qui servent à localiser. **Deux passages valent mieux qu'un**, et un avion qui tourne donne "
                 "la meilleure précision.")
    tab = pd.DataFrame([{
        "utiliser": S.sel_base.get(k, False),
        "passage": k,
        "moment": P._mmss(r["t_cpa_rx_s"]),
        "avis": pass_opinion(r),
        "raie": (r["raie_t"][-1] - r["raie_t"][0]) if r.get("raie_t") else 0,
        "variation": 100 * (P.pitch_drop(r) or 0),
        "vitesse": (lambda pl: f"{pl[0]}–{pl[1]} kt" if pl else "?")(r.get("v_plage_kt")),
        "distance": r["d_slant_m"] / 1000,
    } for k, r in labels.items()])
    if by_traj:                                        # calculees pour un vol tout droit : trompeuses si l'avion tourne
        tab = tab.drop(columns=["vitesse", "distance"])
    st.data_editor(tab, key=sel_key, hide_index=True, width="stretch",
                   disabled=[c for c in tab.columns if c != "utiliser"],
                   column_config={
                       "utiliser": st.column_config.CheckboxColumn("Utiliser", width="small"),
                       "passage": st.column_config.TextColumn("Passage", width="small"),
                       "moment": st.column_config.TextColumn("Moment", width="small"),
                       "avis": st.column_config.TextColumn("Avis", width="medium"),
                       "raie": st.column_config.ProgressColumn("Raie suivie", format="%.0f s", min_value=0, max_value=300,
                                                               help="Durée pendant laquelle le bourdonnement de l'avion a "
                                                                    "été suivi. Plus c'est long, mieux c'est."),
                       "variation": st.column_config.NumberColumn("Variation", format="%.0f %%",
                                                                  help="Baisse de hauteur du son. Une forte variation "
                                                                       "situe mieux le micro."),
                       "vitesse": st.column_config.TextColumn("Vitesse possible", help="En supposant un vol tout droit : "
                                                              "faux si l'avion tourne."),
                       "distance": st.column_config.NumberColumn("Distance min", format="%.1f km",
                                                                 help="En supposant un vol tout droit."),
                   })
    if not any(r.get("plausible", True) for r in S.passes):
        st.warning("**Probablement aucun avion à hélice dans cet enregistrement.** Les sons trouvés ne baissent pas comme "
                   "le ferait un avion qui passe : sans avion, le lieu ne peut pas être retrouvé. Regarde le spectrogramme "
                   "pour vérifier, ou essaie un enregistrement plus long, dehors et loin de la circulation.")
elif S.get("searched"):
    st.warning("Aucun passage net trouvé automatiquement. Regarde le spectrogramme : une courbe qui descend sur 1 à 3 min "
               "est un avion. Ajoute-la à la main ci-dessous.")

with st.expander("Spectrogramme complet", expanded=True):
    st.image(overview_png(S.audio, mtime, pj), width="stretch")
    st.caption("Une ligne = 10 min. En bleu : passages utilisés ; en blanc : autres passages. Le trait est décalé un peu "
               "au-dessus de la raie pour la laisser visible.")

# ---- controle d'un passage et ajout manuel
dur_s = float(spec["dur"])
# Les curseurs changent de cle a chaque passage choisi : ils repartent ainsi de sa fenetre (reecrire la valeur
# d'un curseur deja affiche le ramenait parfois a l'enregistrement entier).
if "view_t" not in S:
    S.view_t, S.view_f, S.view_n = (0.0, min(dur_s, 300.0)), (30, 400), 0
    S.view_init = (S.view_t, S.view_f)
if f"zoom_t_{S.view_n}" in S:
    S.view_t, S.view_f = S[f"zoom_t_{S.view_n}"], S[f"zoom_f_{S.view_n}"]


def goto_pass(k=None):
    k = k or S.get("goto")
    r = labels.get(k)
    if r:
        t_, f_ = (r["raie_t"], r["raie_f"]) if r.get("raie_t") else (r["t"], r["f"])
        S.view_t = (max(0.0, (min(t_) - 40) // 5 * 5.0), min(dur_s, (max(t_) + 45) // 5 * 5.0))
        S.view_f = (max(20, int(min(f_) * 0.7) // 5 * 5), min(1000, int(max(f_) * 1.35) // 5 * 5 + 5))
        S.view_init, S.view_n = (S.view_t, S.view_f), S.view_n + 1


with st.container(border=True):
    st.markdown("**Contrôler un passage**")
    if labels:
        if S.get("goto") not in labels:
            S.goto = next((k for k, r in labels.items() if r.get("utiliser")), next(iter(labels)))
            goto_pass(S.goto)
        st.pills("Passage", list(labels), key="goto", on_change=goto_pass, label_visibility="collapsed")
    zt, zf = S.view_t, S.view_f
    if zt[1] - zt[0] >= 10 and zf[1] - zf[0] >= 10:
        st.image(zoom_png(S.audio, mtime, zt[0], zt[1], zf[0], zf[1], pj), width="stretch")
    r = labels.get(S.get("goto"))
    if r:
        w0, w1 = P.pass_window(r, dur_s)
        c1, c2 = st.columns(2)
        c1.caption(f"🔊 Son original, {P._mmss(w0)} → {P._mmss(w1)}")
        c1.audio(clip_bytes(S.audio, mtime, w0, w1), format="audio/wav")
        c2.caption("🔊 Avion isolé et amplifié (au casque de préférence)")
        c2.audio(clip_bytes(S.audio, mtime, w0, w1, json.dumps({x: r[x] for x in (
            "f0_hz", "v_ms", "d_slant_m", "t_cpa_emit_s", "c_ms", "raie_t", "raie_f") if x in r})), format="audio/wav")
        st.caption("Bon passage : le trait suit une seule raie nette, sans sauter sur une autre, et on entend un "
                   "bourdonnement qui baisse lentement.")
    if not labels or st.toggle("Choisir la fenêtre à la main, ou ajouter une courbe oubliée", key="w_manual"):
        zt = st.slider("Temps (s)", 0.0, dur_s, S.view_init[0], step=5.0, key=f"zoom_t_{S.view_n}")
        zf = st.slider("Fréquences (Hz)", 20, 1000, S.view_init[1], step=5, key=f"zoom_f_{S.view_n}")
        add_block = ("élargis la fenêtre de temps à au moins 15 s" if zt[1] - zt[0] < 15 else
                     "élargis la plage de fréquences à au moins 10 Hz" if zf[1] - zf[0] < 10 else "")
        if zt[1] - zt[0] <= 300:
            st.audio(clip_bytes(S.audio, mtime, float(zt[0]), float(zt[1])), format="audio/wav")
        if st.button("➕ Ajouter la courbe de cette fenêtre", disabled=bool(add_block),
                     help="Encadre une seule courbe, la plus basse s'il y a des harmoniques."):
            out = quick("Suivi de la courbe", P.manual_pass, S.audio, S.job, zt[0], zt[1], zf[0], zf[1], temp_c,
                        white=get_white(S.audio, mtime))
            if out:
                r, _ = out
                ok, why_ = P.plausibility(r)
                r["plausible"], r["raison"], r["utiliser"] = True, ("⚠ " + why_) if not ok else "", True
                S.passes = [p for p in S.passes if p["fichier"] != r["fichier"]] + [r]
                S.sel_version = S.get("sel_version", 0) + 1
                S.pop("goto", None)
                st.rerun()
        st.caption(f"Pour ajouter : {add_block}." if add_block else
                   "Resserre la fenêtre autour de la courbe, puis ajoute-la : elle rejoint le tableau, déjà cochée.")

# --------------------------------------------------------------------------- 3. lieu
st.subheader("3 · Le lieu", divider="gray")
chosen = [r for r in S.passes if r.get("utiliser")]
names = ", ".join(plabel(r) for r in chosen)
with st.container():          # emplacement fixe : les messages d'avancement qui s'effacent ne decalent pas les onglets
    if st.button((f"📍 Localiser avec {len(chosen)} courbes" if by_all and len(chosen) > 1 else
                  f"📍 Localiser avec {names}") if chosen else "📍 Localiser", type="primary", disabled=not chosen):
        run_locate([r["fichier"] for r in chosen])
    if not chosen:
        st.caption("Coche au moins un passage dans le tableau de l'étape 2.")
    elif by_all and len(chosen) < 4:
        st.caption(f"Peu de courbes ({len(chosen)}) : le résultat sera fragile. Essaie aussi la méthode « {METHODES[1]} » "
                   "(volet Recherche).")
    elif len(chosen) == 1 and S.get("results") is None:
        st.caption("Avec un seul passage, le lieu n'est sûr que si l'avion a tourné ou si l'heure est connue à quelques "
                   "minutes.")

res = S.get("results")
if res is None:
    st.stop()
if res.empty:
    st.error("Aucun lieu compatible. Vérifie la date, l'heure et le fuseau, agrandis la zone ou l'incertitude, ou essaie "
             "d'autres passages.")
    st.stop()

loc = S.get("loc", dict(n=2, method="trajectoire", noms=[]))
best = res.iloc[0]
places = P.distinct_places(res)
level, reasons = P.confidence(res, S.get("chance", []), loc["n"], loc["method"], loc.get("clock"), S.get("others", []))
start_loc = pd.Timestamp(best.start_utc).tz_convert(tz)
show_box = {"élevée": st.success, "moyenne": st.warning, "faible": st.error}[level]
title = {"élevée": "Lieu trouvé — confiance élevée", "moyenne": "Lieu probable — confiance moyenne",
         "faible": "Pas assez d'éléments — ce lieu n'est qu'une piste"}[level]
place_box = st.container()
with place_box:
    show_box(f"**{title}**  \n" + "  \n".join(w[0].upper() + w[1:] + "." for w in reasons),
             icon={"élevée": "✅", "moyenne": "🟡", "faible": "⚠️"}[level])
    if S.get("loc_passes") and sorted(S.loc_passes) != sorted(r["fichier"] for r in chosen):
        st.caption(f":orange[Ce résultat a été calculé avec {', '.join(loc['noms'])}. Relance pour tenir compte de ta "
                   "nouvelle sélection.]")
c1, c2, c3 = st.columns([1.6, 1, 1])
with c1:
    st.caption("Coordonnées")
    st.code(f"{best.lat:.5f}, {best.lon:.5f}", language=None)
c2.metric(f"Début réel ({start_loc:%d/%m/%Y})", f"{start_loc:%H:%M:%S}")
c3.metric("Écart des courbes", f"{best.residual_hz:.2f} Hz",
          f"hasard : {min(S.chance):.2f} Hz" if S.get("chance") else None, delta_color="off", delta_arrow="off",
          help="Différence moyenne entre la courbe entendue et celle calculée depuis le vol réel. « Hasard » : le meilleur "
               "écart obtenu à des heures impossibles.")
st.link_button("🗺️ Ouvrir dans Google Maps",
               f"https://www.google.com/maps/search/?api=1&query={best.lat:.6f},{best.lon:.6f}")

t_map, t_curves, t_places, t_check = st.tabs(["Carte", "Preuve : les courbes", f"Autres lieux ({len(places) - 1})",
                                              "Je connais le vrai lieu"])
tj = os.path.join(S.job, "candidats_traces.json")
avions = json.load(open(tj))["avions"] if os.path.exists(tj) else []
with t_map:
    cols = [[0, 137, 190], [230, 120, 0], [130, 70, 200], [30, 150, 80]]
    ids = list(dict.fromkeys(av["icao"] for av in avions))       # une couleur par avion, pas par passage
    lieu = [float(best.lon), float(best.lat)]
    paths, pts, lines = [], [], []
    for av in avions:
        col = cols[ids.index(av["icao"]) % len(cols)]
        nom = f"{av['indicatif'] or av['icao']} ({av['type'] or '?'})"
        num = av["passage"] - 1
        info_av = (f"{loc['noms'][num] if num < len(loc['noms']) else 'passage'} · {av['vitesse_kt']:.0f} kt · "
                   f"{av['altitude_cpa_m']:.0f} m au-dessus du sol · au plus près à "
                   f"{pd.Timestamp(av['heure_cpa_utc']).tz_convert(tz):%H:%M:%S}")
        paths.append(dict(chemin=av["chemin"], couleur=col, nom=nom, info=info_av))
        pts.append(dict(pos=av["cpa"], couleur=col, nom=nom, info=info_av))
        lines.append(dict(a=av["cpa"], b=lieu, couleur=[*col, 150], nom=nom, info=info_av))
    others = [dict(pos=[float(p.lon), float(p.lat)], nom=f"Autre lieu possible (n° {i})",
                   info=f"{p.lat:.5f}, {p.lon:.5f} · {p.residual_hz:.2f} Hz") for i, p in enumerate(places[1:], 2)]
    layers = [
        pdk.Layer("PathLayer", paths, get_path="chemin", get_color="couleur", width_min_pixels=3, pickable=True),
        pdk.Layer("LineLayer", lines, get_source_position="a", get_target_position="b", get_color="couleur",
                  get_width=2, pickable=True),
        pdk.Layer("ScatterplotLayer", pts, get_position="pos", get_fill_color="couleur", get_radius=150,
                  radius_min_pixels=5, radius_max_pixels=9, pickable=True),
        pdk.Layer("TextLayer", list({p["nom"]: p for p in pts}.values()), get_position="pos", get_text="nom",
                  get_color=[30, 30, 30], get_size=14, get_pixel_offset=[0, -18]),
        pdk.Layer("ScatterplotLayer", others, get_position="pos", get_fill_color=[120, 120, 120, 170], get_radius=200,
                  radius_min_pixels=5, radius_max_pixels=8, pickable=True),
        pdk.Layer("ScatterplotLayer", [dict(pos=lieu, nom="Lieu le plus probable",
                                            info=f"{best.lat:.5f}, {best.lon:.5f}")],
                  get_position="pos", get_fill_color=[214, 39, 40], get_line_color=[255, 255, 255], stroked=True,
                  line_width_min_pixels=2, get_radius=120, radius_min_pixels=9, radius_max_pixels=14, pickable=True),
    ]
    st.pydeck_chart(pdk.Deck(layers=layers, map_provider="carto", map_style="light",
                             initial_view_state=pdk.ViewState(latitude=best.lat, longitude=best.lon, zoom=10.5),
                             tooltip={"text": "{nom}\n{info}"}), height=520)
    st.caption("Rouge : lieu le plus probable · gris : autres lieux possibles · lignes de couleur : vol réel des avions "
               "autour de leur passage, reliés au lieu au moment où ils en étaient le plus près.")
with t_curves:
    if S.get("best_png") and os.path.exists(S.best_png):
        st.image(S.best_png, width="stretch")
        st.caption("Points : ce qu'on entend. Ligne : ce qu'on devrait entendre à cet endroit d'après le vol réel de "
                   "l'avion. Si la ligne suit les points jusque dans les bosses, c'est le bon lieu.")
    for av in avions:
        num = av["passage"] - 1
        st.markdown(f"- **{loc['noms'][num] if num < len(loc['noms']) else 'Passage'}** : "
                    f"{av['indicatif'] or av['icao']} ({av['type'] or 'type inconnu'}), {av['vitesse_kt']:.0f} kt, "
                    f"{av['altitude_cpa_m']:.0f} m au-dessus du sol, au plus près à "
                    f"{pd.Timestamp(av['heure_cpa_utc']).tz_convert(tz):%H:%M:%S}, à "
                    f"{km(best.lat, best.lon, av['cpa'][1], av['cpa'][0]):.1f} km")
    missing = [n_ for i, n_ in enumerate(loc["noms"], 1) if avions and i not in {av["passage"] for av in avions}]
    if missing:
        st.info(f"{', '.join(missing)} : aucun avion des données ne l'explique depuis ce lieu. Ce passage a été ignoré.")
with t_places:
    st.dataframe(pd.DataFrame([{
        "rang": i, "lieu": f"{p.lat:.5f}, {p.lon:.5f}", "à": round(km(best.lat, best.lon, p.lat, p.lon)),
        "écart": p.residual_hz, "début": f"{pd.Timestamp(p.start_utc).tz_convert(tz):%H:%M:%S}",
        "avions": ", ".join(dict.fromkeys(x.split("/", 1)[-1].replace("/", " ") for x in str(p.aircraft).split(";"))),
        "bruit z": p.get("broadband_z", 0.0),
        "carte": f"https://www.google.com/maps/search/?api=1&query={p.lat:.6f},{p.lon:.6f}",
    } for i, p in enumerate(places, 1)]), hide_index=True, width="stretch", column_config={
        "à": st.column_config.NumberColumn("Distance du 1er", format="%d km"),
        "écart": st.column_config.NumberColumn("Écart", format="%.2f Hz"),
        "bruit z": st.column_config.NumberColumn("Bruit des avions", format="%.1f", help="Coïncidence entre les autres "
                                                 "avions passés près du lieu et les bouffées de bruit. Significatif "
                                                 "au-delà de 3 ; 0 = pas assez d'avions."),
        "carte": st.column_config.LinkColumn("Carte", display_text="ouvrir")})
    with open(os.path.join(S.job, "candidats.csv"), "rb") as fh:
        st.download_button("Télécharger tous les candidats (CSV)", fh, "candidats.csv")
with t_check:
    st.caption("Si tu connais le vrai lieu (enregistrement test, défi résolu), l'app regarde quels avions ADS-B "
               "expliquent chaque passage vu de ce point. Ça dit si l'erreur vient des données (avion absent "
               "de l'ADS-B), des passages ou de la recherche.")
    ctxt = st.text_input("Vraie position (latitude, longitude)", key="w_truth",
                         placeholder="ex. 51.71588, 5.19204  (ou un lien Google Maps)")
    sel_now = [r["fichier"] for r in S.passes if r.get("utiliser")] or S.get("loc_passes") or []
    st.caption(f"Passages vérifiés : ceux cochés à l'étape 2 ({len(sel_now)}). Astuce : coche-les tous pour "
               "voir lesquels correspondent vraiment à un avion des données.")
    if st.button("Vérifier ce point", disabled=not ctxt.strip() or not sel_now or not S.get("tracks_csv")):
        try:
            clat, clon = P.parse_latlon(ctxt)
        except ValueError as e:
            st.error(str(e))
        else:
            chk = step("Vérification du point", P.check_point, sel_now, S.tracks_csv, clat, clon,
                       S.get("loc_start", center_utc.isoformat()), S.get("loc_uncert", uncert), S.job, temp_c,
                       fatal=False)
            if chk is not None:
                S.check = chk
    chk = S.get("check")
    if chk:
        dkm = km(best.lat, best.lon, chk["lat"], chk["lon"])
        ok_hz = chk["score_hz"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Erreur de la localisation", f"{dkm:.1f} km" if dkm >= 1 else f"{dkm * 1000:.0f} m")
        c2.metric("Écart des courbes au vrai point", f"{ok_hz:.2f} Hz" if np.isfinite(ok_hz) else "aucun avion")
        c3.metric("Écart au point trouvé", f"{best.residual_hz:.2f} Hz")
        n_props = sum(1 for r in chk["near"] if r["helice"])
        if dkm < 2:
            st.success("La localisation a trouvé le bon endroit.")
        elif not np.isfinite(ok_hz) or ok_hz > 3:
            st.error("Depuis le vrai point, aucun avion ADS-B n'explique ces passages (écart > 3 Hz) : au moins un "
                     "passage choisi ne correspond à aucun avion des données (avion sans ADS-B, réacteur alors que "
                     "« Avions à hélice seulement » est coché, ou courbe mal mesurée). Change de passages. "
                     f"Avions à hélice ADS-B passés à moins de 10 km : {n_props}.")
        elif ok_hz <= best.residual_hz + 0.3:
            tops = [p["avions"][0] for p in chk["passes"] if p["avions"]]
            why = []
            ids = [r["icao"] for r in tops]
            if len(set(ids)) < len(ids) and not same_ac and not by_traj:
                twice = ", ".join(sorted({r["indicatif"] or r["icao"] for r in tops if ids.count(r["icao"]) > 1}))
                why.append(f"le même avion ({twice}) explique plusieurs passages : coche « Autoriser le même avion "
                           "pour deux passages »")
            for p, r in zip(chk["passes"], tops):
                too_high = r.get("hauteur_m", 0) > p["d_m"] * (1 + dist_tol)
                hors_vitesse = abs(r.get("ecart_vitesse", 0)) > speed_tol and not r.get("dans_profil", False)
                if not by_traj and (hors_vitesse or too_high or r.get("ecart_position_m", 0) > 2500):
                    why.append(f"{p.get('nom', 'P' + str(p['passage']))} : l'avion {r['indicatif'] or r['icao']} passait à {r['vitesse_kt']} kt "
                               f"et {r['distance_m']} m, mais la courbe a été mesurée à {p['v_kt']} kt et {p['d_m']} m "
                               "(hors tolérances) : choisis « Tolérances : larges » (volet Recherche) ou refais ce passage au zoom")
            st.warning("Le vrai point explique les passages aussi bien que le point trouvé : la recherche l'a raté. "
                       + ("Pourquoi : " + " ; ".join(why) + ". Puis relance la localisation." if why else
                          "Augmente « Lieux affinés » ou l'incertitude sur l'heure, ou ajoute un passage "
                          "pour départager."))
        else:
            st.warning("Le vrai point explique les passages moins bien que le point trouvé (heure, température ou "
                       "courbes imprécises), mais des avions plausibles existent : regarde le détail ci-dessous.")
        verdicts = []
        for p in chk["passes"]:
            if not p["avions"]:
                continue
            r0, nom = p["avions"][0], p.get("nom", f"P{p['passage']}")
            net_ok = p.get("net", 0) >= 0.3
            if r0["ecart_hz"] < 1.5 and net_ok:
                verdicts.append(f"✅ **{nom}** : {r0['indicatif'] or r0['icao']} ({r0['type']}), {r0['ecart_hz']} Hz")
            elif r0["ecart_hz"] < 3 and net_ok:
                verdicts.append(f"🟡 **{nom}** : probablement {r0['indicatif'] or r0['icao']} ({r0['type']}), "
                                f"{r0['ecart_hz']} Hz (courbe imprécise)")
            elif r0["ecart_hz"] < 3:
                verdicts.append(f"⚠️ **{nom}** : ambigu (plusieurs avions collent)")
            else:
                verdicts.append(f"❌ **{nom}** : aucun avion des données")
        if verdicts:
            st.markdown("**Passage par passage, vu du vrai point**  \n" + "  \n".join(verdicts))
            st.caption("Pour localiser, garde au moins deux passages ✅ ou 🟡 d'heures différentes, décalage proche.")
        rows = [dict(passage=f"{p.get('nom', 'P' + str(p['passage']))} ({p['v_kt']} kt, {p['d_m']} m)",
                     net="✓" if p.get("net", 0) >= 0.3 else "✗ ambigu", **{k: r.get(k) for k in (
            "indicatif", "type", "helice", "ecart_hz", "decalage_s", "vitesse_kt", "distance_m", "utilise")},
            icao=r["icao"]) for p in chk["passes"] for r in p["avions"][:3]]
        if rows:
            st.markdown("**Meilleurs avions pour chaque passage, vus du vrai point**")
            st.caption("Un bon passage : un écart < 1,5 Hz pour un avion, nettement meilleur (≥ 0,3 Hz) que le "
                       "suivant (colonne « net »). « ✗ ambigu » : plusieurs avions collent, la courbe est trop "
                       "courte ou trop plate pour trancher.")
            st.dataframe(pd.DataFrame(rows).rename(columns={"helice": "hélice", "ecart_hz": "écart (Hz)",
                                                            "decalage_s": "décalage (s)", "utilise": "retenu",
                                                            "vitesse_kt": "vitesse avion (kt)",
                                                            "distance_m": "distance avion (m)"}),
                         hide_index=True, width="stretch")
        if chk["near"]:
            st.markdown("**Avions ADS-B passés à moins de 10 km du vrai point pendant l'enregistrement**")
            nd = pd.DataFrame(chk["near"])
            nd["moment"] = nd["moment_s"].map(lambda v: P._mmss(v) if v >= 0 else f"-{P._mmss(-v)}")
            st.dataframe(nd[["moment", "indicatif", "type", "helice", "distance_sol_km", "hauteur_m", "vitesse_kt",
                             "icao"]].rename(columns={"helice": "hélice", "distance_sol_km": "distance (km)",
                                                      "hauteur_m": "hauteur (m)", "vitesse_kt": "vitesse (kt)"}),
                         hide_index=True, width="stretch")
        else:
            st.info("Aucun avion ADS-B n'est passé à moins de 10 km du vrai point pendant l'enregistrement.")
