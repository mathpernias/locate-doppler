"""Application : depose un enregistrement audio -> detection des passages d'avions (Doppler),
telechargement des traces ADS-B du jour, altitude du sol, localisation.
Lancement : python -m streamlit run app.py   (ou double-clic sur Lancer.bat)"""
import contextlib
import datetime as dt
import hashlib
import io
import json
import math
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


def km(lat1, lon1, lat2, lon2):
    return math.hypot((lat1 - lat2) * 111.2, (lon1 - lon2) * 111.2 * math.cos(math.radians(lat1)))


# --------------------------------------------------------------------------- barre laterale
with st.sidebar:
    cfg_path = os.path.join(P.ROOT, "reglages.json")
    try:
        cfg = json.load(open(cfg_path))
    except (OSError, ValueError):
        cfg = {}
    st.header("Réglages")
    region_name = st.selectbox("Zone de recherche", list(P.REGIONS) + ["Personnalisée"], index=0)
    if region_name == "Personnalisée":
        c1, c2 = st.columns(2)
        la1 = c1.number_input("Latitude min", value=44.5, format="%.2f")
        lo1 = c2.number_input("Longitude min", value=-76.0, format="%.2f")
        la2 = c1.number_input("Latitude max", value=47.5, format="%.2f")
        lo2 = c2.number_input("Longitude max", value=-70.0, format="%.2f")
        box = (la1, lo1, la2, lo2)
    else:
        box = P.REGIONS[region_name]
    st.caption("Plus la zone est petite, plus c'est rapide et moins il y a de fausses pistes.")
    tz = st.selectbox("Fuseau horaire de l'enregistrement",
                      ["America/Toronto", "America/New_York", "America/Chicago", "America/Denver",
                       "America/Los_Angeles", "America/Halifax", "Europe/Paris", "Europe/London", "UTC"])
    temp_c = st.slider("Température de l'air (°C)", -30, 40, 15, help="Change la vitesse du son.")
    props_only = st.checkbox("Avions à hélice seulement", True,
                             help="Les jets ne produisent quasiment pas de raie nette.")
    max_refine = st.select_slider("Hypothèses affinées", [150, 300, 600, 1000], 600,
                                  help="Plus = plus sûr mais plus lent.")
    n_auto = st.select_slider("Passages proposés automatiquement", [2, 3], 2)
    auto_run = st.checkbox("Lancer l'analyse au dépôt du fichier", cfg.get("auto_run", False),
                           help="Décoché : le fichier s'ouvre seulement (spectrogramme, écoute) ; l'analyse se lance "
                                "avec le bouton « Lancer l'analyse complète ».")
    if auto_run != cfg.get("auto_run", False):
        cfg["auto_run"] = auto_run
        json.dump(cfg, open(cfg_path, "w"))
    workers = st.slider("Cœurs utilisés", 1, os.cpu_count() or 2, P.default_workers(),
                        help="Pour la conversion des traces, la détection et l'affinage.")
    no_review = st.checkbox("Localiser sans me faire vérifier les passages", False,
                            help="Déconseillé : la détection automatique se trompe souvent sur les vrais "
                                 "enregistrements (bourdonnements, voitures).")
    same_ac = st.checkbox("Autoriser le même avion pour deux passages", False, key="w_same_ac",
                          help="Si un avion tourne en rond ou fait des allers-retours (photo aérienne, école de "
                               "pilotage) au-dessus du lieu.")
    tol = st.radio("Tolérances de la recherche", ["normales", "larges"], horizontal=True, key="w_tol",
                   help="Larges : vitesse ±35 % et distance ±60 % (au lieu de ±15 % et ±30 %), accord entre passages "
                        "±20 s et ±5 km (au lieu de ±8 s et ±3 km). Utile quand une courbe est courte ou bruitée ; "
                        "plus lent, plus de fausses pistes.")
    speed_tol, dist_tol, time_tol, match_r = (0.35, 0.6, 20, 5000) if tol == "larges" else (0.15, 0.3, 8, 3000)
    st.divider()
    arch_dir = st.text_input("Dossier où tu as déjà des archives adsb.lol (optionnel)",
                             cfg.get("archives_dir", ""), placeholder=(r"ex. C:\Users\moi\Downloads" if os.name == "nt" else "ex. ~/Downloads"),
                             help="Fichiers v2026.09.08-planes-readsb-prod-0.tar.aa / .ab… déjà téléchargés à la "
                                  "main : ils sont utilisés tels quels, sans retéléchargement.").strip().strip('"')
    if arch_dir != cfg.get("archives_dir", ""):
        cfg["archives_dir"] = arch_dir
        json.dump(cfg, open(cfg_path, "w"))
    arch_dir = os.path.expanduser(arch_dir)
    if arch_dir and not os.path.isdir(arch_dir):
        st.caption(":orange[Dossier introuvable]")
    extra_dirs = (arch_dir,) if arch_dir and os.path.isdir(arch_dir) else ()
    ext_tracks = os.path.expanduser(st.text_input(
        "Fichier de traces externe (optionnel)", cfg.get("traces_externes", ""),
        placeholder="CSV OpenSky / ADS-B Exchange, ou .parquet",
        help="Remplace adsb.lol, par exemple pour une date d'avant 2023. Colonnes reconnues : time, icao24, "
             "lat, lon, altitude (geoaltitude / baroaltitude / alt_ft), vitesse (velocity / gs), cap.")
        .strip().strip('"'))
    if ext_tracks != cfg.get("traces_externes", ""):
        cfg["traces_externes"] = ext_tracks
        json.dump(cfg, open(cfg_path, "w"))
    if ext_tracks and not os.path.isfile(ext_tracks):
        st.caption(":orange[Fichier de traces introuvable]")
        ext_tracks = ""
    used = folder_size(P.DATA_DIR) / 1e9 if os.path.isdir(P.DATA_DIR) else 0
    st.caption(f"Cache des traces : {used:.1f} Go dans `{os.path.basename(P.DATA_DIR)}`")
    old_csv = os.path.join(P.DATA_DIR, "csv")
    if os.path.isdir(old_csv):
        old = folder_size(old_csv) / 1e9
        if st.button(f"Supprimer l'ancien cache CSV ({old:.1f} Go)",
                     help="Les traces sont maintenant gardées dans un format bien plus compact (Parquet)."):
            shutil.rmtree(old_csv, ignore_errors=True)
            st.rerun()
    if st.button("Vider le cache des traces", disabled=used == 0):
        shutil.rmtree(P.DATA_DIR, ignore_errors=True)
        st.rerun()

# --------------------------------------------------------------------------- 1. fichier
st.title("✈️ Localiser un enregistrement grâce aux avions")
st.write("Dépose un fichier audio : l'application cherche les passages d'avions à hélice (effet Doppler), "
         "télécharge les traces ADS-B du jour (adsb.lol), récupère l'altitude du sol et calcule où "
         "l'enregistrement a été fait.")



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


src_kind = st.radio("Source", ["📁 Fichier audio", "▶️ Lien vidéo (YouTube, Twitch…)"], horizontal=True, key="w_src",
                    label_visibility="collapsed")
if src_kind.endswith("Fichier audio"):
    up = st.file_uploader("Fichier audio (mp3, m4a, wav, mp4…)",
                          type=["mp3", "m4a", "wav", "mp4", "aac", "flac", "ogg", "mov", "webm", "mka"])
    if up is None:
        st.info("Conseils : au moins 1 h d'enregistrement, téléphone immobile, à l'abri du vent, "
                "qualité « sans perte » si possible.")
        st.stop()
    file_key = hashlib.md5(f"{up.name}{up.size}".encode()).hexdigest()[:10]
    if S.get("file_key") != file_key:
        new_job(file_key, up.name)
        S.audio = os.path.join(S.job, "audio" + os.path.splitext(up.name)[1].lower())
        with open(S.audio, "wb") as fh:
            fh.write(up.getbuffer())
        S.info = P.audio_info(S.audio)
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

# --------------------------------------------------------------------------- 2. heure
st.subheader("1. Quand a-t-il été enregistré ?")
guess, why = P.guess_start(info, tz)
c1, c2, c3, c4 = st.columns([1, 1, 1, 1.4])
c1.metric("Durée", f"{int(dur // 3600)} h {int(dur % 3600 // 60):02d} min" if dur >= 3600 else f"{dur / 60:.1f} min")
unknown = c4.checkbox("Heure inconnue : chercher toute la journée", value=guess is None)
d0 = guess.date() if guess is not None else (info.get("date_hint") or dt.date.today())
t0_ = guess.time().replace(microsecond=0) if guess is not None else dt.time(12, 0)
day = c2.date_input("Date (locale)", d0, format="DD/MM/YYYY")
if unknown:
    local_day = pd.Timestamp(dt.datetime.combine(day, dt.time(0, 0))).tz_localize(tz)
    half = max(0.0, (86400 - dur) / 2)
    center_utc = (local_day + pd.Timedelta(seconds=half)).tz_convert("UTC")
    uncert = half
    c3.write("")
    st.caption("Recherche sur toute la journée locale : plus long et plus de fausses pistes.")
else:
    tm = c3.time_input("Heure de début (locale)", t0_, step=60)
    uncert_min = c4.number_input("Incertitude sur l'heure (± minutes)", 0, 720, 10 if guess is not None else 60)
    center_utc = pd.Timestamp(dt.datetime.combine(day, tm)).tz_localize(tz).tz_convert("UTC")
    uncert = uncert_min * 60.0
if guess is not None:
    st.caption(f"Heure proposée : {guess:%d/%m/%Y %H:%M:%S} ({why}).")
elif info.get("from_youtube"):
    st.caption("Vidéo en ligne : la date de mise en ligne est proposée, mais ce n'est pas forcément le jour de "
               "l'enregistrement. Vérifie (horloge à l'image, description de la vidéo).")
t_lo, t_hi, days = P.track_window(center_utc.timestamp(), uncert, dur)
region = P.super_region(box)


def day_label(d):
    if P.store_ready(region, d):
        return "converties ✓"
    return P.day_status(d, extra_dirs)


day_txt = ", ".join(f"{d:%d/%m/%Y} ({day_label(d)})" for d in days)
old_days = [d for d in days if not P.adsblol_covers(d)]
if old_days and not ext_tracks:
    st.warning(f"adsb.lol n'a pas d'archives avant {P.ADSBLOL_FIRST_DAY:%Y} : impossible de récupérer les traces du "
               f"{', '.join(f'{d:%d/%m/%Y}' for d in old_days)}. {P.NO_ARCHIVE_HELP}")
if ext_tracks:
    st.caption(f"Traces : fichier externe `{os.path.basename(ext_tracks)}` (adsb.lol n'est pas utilisé).")
today_utc = dt.datetime.now(dt.timezone.utc).date()
not_yet = [d for d in days if d >= today_utc and not P.store_ready(region, d) and not ext_tracks]
if not_yet:
    st.info(f"Les traces du {', '.join(f'{d:%d/%m/%Y}' for d in not_yet)} (UTC) ne seront publiées par adsb.lol que "
            "demain : tu peux déjà regarder le spectrogramme et repérer les passages, la localisation se fera demain.")
all_ready = all(P.store_ready(region, d) for d in days)
st.caption(f"Traces nécessaires (jours UTC) : {day_txt}. Chaque jour est téléchargé (~4 Go) et converti une seule "
           f"fois pour toute la grande région ({region.replace('_', ' ')})"
           + (" : tout est prêt, la lecture prendra quelques secondes." if all_ready else "."))

# --------------------------------------------------------------------------- 3. execution
def ensure_tracks(fatal=True):
    """Prepare les traces ; renvoie False si elles ne sont pas disponibles."""
    if ext_tracks:
        S.tracks_csv = ext_tracks
        return True
    if not_yet:
        msg = (f"Les traces du {', '.join(f'{d:%d/%m/%Y}' for d in not_yet)} (UTC) ne sont pas encore publiées "
               "(adsb.lol les met en ligne le lendemain). Tu peux déjà regarder le spectrogramme et choisir les "
               "passages ; reviens demain pour localiser.")
        if fatal:                       # sinon le message en haut de page suffit
            st.error(msg)
            st.stop()
        return False
    key = (round(t_lo), round(t_hi), tuple(box))
    if S.get("tracks_key") != key or not os.path.exists(S.get("tracks_csv", "")):
        bar = st.progress(0.0, "Préparation des traces…")
        out = step("Téléchargement et conversion des traces ADS-B", P.build_tracks_fast, t_lo, t_hi, box,
                   progress=lambda f, txt: bar.progress(min(max(f, 0.0), 1.0), txt),
                   extra_dirs=extra_dirs, workers=workers, fatal=fatal)
        bar.empty()
        if out is None:
            return False
        S.tracks_csv, S.tracks_key = out, key
    return True


def run_locate(pass_files):
    if not pass_files:
        st.warning("Choisis au moins un passage dans la section 2.")
        return
    ensure_tracks()
    S.results, S.best_png = step(f"Localisation avec {len(pass_files)} passages", P.locate, pass_files,
                                 S.tracks_csv, S.audio, center_utc.isoformat(), uncert, S.job, temp_c=temp_c,
                                 props_only=props_only, max_refine=max_refine, box=box,
                                 same_aircraft=same_ac, workers=workers, speed_tol=speed_tol, dist_tol=dist_tol,
                                 time_tol=time_tol, match_radius=match_r,
                                 heard=[r["fichier"] for r in S.passes])
    S.n_loc = len(pass_files)
    S.need_review = False
    S.loc_passes, S.loc_start, S.loc_uncert = list(pass_files), center_utc.isoformat(), uncert
    S.pop("check", None)


go = st.button("▶ Lancer l'analyse complète", type="primary")
if go or (auto_run and S.pop("just_uploaded", False) and not unknown):
    S.results = None
    S.passes, S.det_png = step("Détection des passages d'avions dans l'audio", P.detect, S.audio, S.job, temp_c,
                               workers)
    chosen = P.annotate_passes(S.passes, n_auto)
    S.sel_version = S.get("sel_version", 0) + 1
    have_tracks = ensure_tracks(fatal=False)   # prepare les traces, sans masquer les passages en cas d'echec
    if no_review and len(chosen) >= 2 and have_tracks:
        run_locate([r["fichier"] for r in chosen])
    else:
        S.need_review = True

# --------------------------------------------------------------------------- 4. passages
st.subheader("2. Passages d'avions")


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


@st.cache_resource(max_entries=2, show_spinner="Calcul du spectrogramme…")
def get_spec(path, mtime):
    return P.spec_data(path)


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


mtime = os.path.getmtime(S.audio)
spec = get_spec(S.audio, mtime)
labels = pass_labels(S.passes)
sel_key = f"sel_{S.get('sel_version', 0)}"
if sel_key in S:            # applique la selection AVANT de dessiner (sinon tableau et image ont un tour de retard)
    for k, r in labels.items():
        r["utiliser"] = k in S[sel_key]
plot_passes = P.passes_for_plot(S.passes, plabel)
pj = json.dumps(plot_passes)
st.image(overview_png(S.audio, mtime, pj), use_container_width=True)
st.caption("Vue d'ensemble, une ligne = 10 min. Un passage d'avion à hélice est une courbe qui descend en S "
           "sur 1 à 3 min. Bleu : passages utilisés ; gris : détectés mais non utilisés.")

if S.passes:
    S.passes.sort(key=lambda r: (not r.get("utiliser"), not r.get("plausible", True), r["t_cpa_rx_s"]))
    tab = pd.DataFrame([{
        "passage": plabel(r),
        "utilisé": "✔" if r.get("utiliser") else "",
        "moment": P._mmss(r["t_cpa_rx_s"]),
        "vitesse (kt)": round(r["v_kt"]),
        "vitesse possible (kt)": (lambda pl: f"{pl[0]}–{pl[1]}" if pl else "?")(
            r.get("v_plage_kt") if "v_plage_kt" in r else (P.speed_spread(r) and r.get("v_plage_kt"))),
        "distance min (m)": round(r["d_slant_m"]),
        "résidu (Hz)": round(r["rms_hz"], 2),
        "contraste (dB)": None if pd.isna(r.get("contrast_db")) else round(r["contrast_db"], 1),
        "origine": "manuel" if r.get("manuel") else "auto",
        "crédible": "✓" if r.get("plausible", True) and not r.get("raison") else (r.get("raison") or "✓"),
    } for r in S.passes])
    st.dataframe(tab, hide_index=True, use_container_width=True)
    st.caption("« Vitesse possible » : vitesses pour lesquelles la courbe colle encore. Une plage large (⚠) veut dire "
               "que vitesse et distance se compensent : la localisation teste alors chaque avion à sa vraie vitesse, "
               "mais un tel passage départage mal les lieux.")
    chosen = st.multiselect("Passages utilisés pour la localisation",
                            sorted(labels, key=lambda k: labels[k]["t_cpa_rx_s"]),
                            default=[k for k, r in labels.items() if r.get("utiliser")],
                            key=sel_key)
    for k, r in labels.items():
        r["utiliser"] = k in chosen
    st.caption("La détection automatique peut se tromper (bourdonnements de machines, voitures) : "
               "retire les passages douteux et ajoute les bons à la main avec le zoom ci-dessous.")
@st.cache_data(max_entries=40, show_spinner="Préparation de l'extrait…")
def clip_bytes(path, mtime, t0, t1, passe_json=None):
    return P.clip_wav(path, t0, t1, json.loads(passe_json) if passe_json else None)


if S.passes:
    with st.expander("🔊 Écouter un passage", expanded=False):
        lab_all = {plabel(r): r for r in S.passes}
        default = next((i for i, k in enumerate(lab_all) if lab_all[k].get("utiliser")), 0)
        k = st.selectbox("Passage", list(lab_all), index=default, key="listen_pass")
        r = lab_all[k]
        w0, w1 = P.pass_window(r, float(info["duration"] or r["duration_s"]))
        keys = ("f0_hz", "v_ms", "d_slant_m", "t_cpa_emit_s", "c_ms")
        pj_one = json.dumps({x: r[x] for x in keys})
        st.caption(f"Extrait {P._mmss(w0)} → {P._mmss(w1)} · {r['v_kt']:.0f} kt, distance min "
                   f"{r['d_slant_m'] / 1000:.1f} km · passage au plus près à {P._mmss(r['t_cpa_rx_s'])}")
        c1, c2 = st.columns(2)
        c1.markdown("**Son original**")
        c1.audio(clip_bytes(S.audio, os.path.getmtime(S.audio), w0, w1), format="audio/wav")
        c2.markdown("**Raie de l'avion isolée et amplifiée**")
        c2.audio(clip_bytes(S.audio, os.path.getmtime(S.audio), w0, w1, pj_one), format="audio/wav")
        st.caption("La version isolée ne garde que la raie qui suit la courbe Doppler ajustée (et ses harmoniques) : "
                   "on doit entendre un bourdonnement qui baisse lentement de hauteur. Écoute au casque : les "
                   "graves passent mal sur les haut-parleurs d'ordinateur ou de téléphone.")

if S.get("need_review"):
    st.info("**Étape suivante : vérifie les passages avant de localiser.** Les passages proposés sont ceux qui "
            "ressemblent le plus à des avions, mais la détection automatique peut se tromper. Contrôle-les avec le "
            "zoom (« Aller au passage »), retire les douteux, ajoute les vraies courbes en S à la main, puis clique "
            "sur **📍 Localiser** en bas de cette section. Il faut idéalement 2 passages d'avions différents (un seul donne une liste de lieux possibles).")
if S.get("det_png") and not S.passes:
    st.warning("Aucun passage net détecté automatiquement : repère les courbes avec le zoom ci-dessous.")

# ---- zoom + ajout manuel
st.markdown("**Zoom** — resserre la fenêtre autour d'une courbe en S pour la vérifier ou l'ajouter.")
dur_s = float(spec["dur"])
if "zoom_t" not in S:
    S.zoom_t = (0.0, min(dur_s, 300.0))
    S.zoom_f = (30, 400)


def goto_pass():
    k = S.get("goto")
    found = {plabel(x): x for x in S.get("passes", [])}
    if k and k in found:
        r = found[k]
        S.zoom_t = (max(0.0, float(min(r["t"])) - 40), min(dur_s, float(max(r["t"])) + 40))
        fr = [float(min(r["f"])), float(max(r["f"]))]
        S.zoom_f = (max(20, int(fr[0] * 0.8) // 5 * 5), min(1000, int(fr[1] * 1.2) // 5 * 5 + 5))


labels_all = {plabel(r): r for r in S.passes}
z1, z2 = st.columns([3, 1])
z1.slider("Temps (s)", 0.0, dur_s, step=5.0, key="zoom_t")
z2.selectbox("Aller au passage", ["—"] + list(labels_all), key="goto", on_change=goto_pass)
st.slider("Fréquences (Hz)", 20, 1000, step=5, key="zoom_f")
zt, zf = S.zoom_t, S.zoom_f
if zt[1] - zt[0] >= 10 and zf[1] - zf[0] >= 10:
    st.image(zoom_png(S.audio, mtime, zt[0], zt[1], zf[0], zf[1], pj), use_container_width=True)
if zt[1] - zt[0] >= 1:
    if zt[1] - zt[0] <= 300:
        st.audio(clip_bytes(S.audio, mtime, float(zt[0]), float(zt[1])), format="audio/wav")
    else:
        st.caption("🔊 Resserre la fenêtre à 5 min ou moins pour l'écouter.")
add_block = ("élargis la fenêtre de temps à au moins 15 s" if zt[1] - zt[0] < 15 else
             "élargis la plage de fréquences à au moins 10 Hz" if zf[1] - zf[0] < 10 else "")
add = st.button("➕ Ajouter la courbe de cette fenêtre comme passage", disabled=bool(add_block),
                help="Encadre une seule courbe en S (la plus basse s'il y a des harmoniques), de son début "
                     "à sa fin, sans trop de bourdonnements plats dans la fenêtre.")
if add:
    out = quick("Ajustement du passage", P.manual_pass, S.audio, S.job, zt[0], zt[1], zf[0], zf[1], temp_c)
    if out:
        r, png = out
        ok, why = P.plausibility(r)
        r["plausible"], r["raison"] = True, ("⚠ " + why) if not ok else ""
        r["utiliser"] = True
        if not any(p.get("manuel") for p in S.passes):   # 1er passage manuel : on decoche l'automatique
            for p in S.passes:
                p["utiliser"] = False
        S.passes = [p for p in S.passes if p["fichier"] != r["fichier"]] + [r]
        S.sel_version = S.get("sel_version", 0) + 1
        S.manual_png = png
        st.rerun()
if S.get("manual_png") and os.path.exists(S.manual_png):
    st.image(S.manual_png, caption="Dernier passage ajouté à la main : la courbe blanche doit suivre les points.",
             width=700)

if add_block:
    st.caption(f"Pour ajouter un passage : {add_block}.")
n_sel = sum(1 for r in S.passes if r.get("utiliser"))
if st.button("📍 Localiser avec les passages choisis", type="primary", disabled=n_sel < 1):
    run_locate([r["fichier"] for r in S.passes if r.get("utiliser")])
if n_sel == 0:
    st.caption("📍 Choisis au moins un passage dans la liste ci-dessus, ou ajoute-le avec le zoom.")
elif n_sel == 1:
    st.caption("⚠️ Un seul passage : chaque avion qui passait à ce moment donne deux lieux possibles (un de chaque "
               "côté de sa route). Le résultat sera une **liste de lieux candidats**, pas un point sûr, et seulement "
               f"si l'heure est connue à ±5 min environ (ici ±{uncert // 60} min). Avec 2 passages, c'est bien plus fiable.")

# --------------------------------------------------------------------------- 5. resultats
st.subheader("3. Résultat")
res = S.get("results")
if res is None:
    st.write("Pas encore de résultat.")
    st.stop()
if res.empty:
    st.error("Aucune position compatible trouvée. Essaie d'autres passages, une zone plus large, "
             "ou une incertitude d'heure plus grande.")
    st.stop()

best = res.iloc[0]
single = S.get("n_loc", 2) == 1
other = next((r for _, r in res.iloc[1:].iterrows() if km(best.lat, best.lon, r.lat, r.lon) > 2), None)
margin = (other.rank_score - best.rank_score) if other is not None else float("inf")
if single:
    conf, color = "indicative (un seul passage)", "orange" if margin > 0.3 and best.residual_hz < 1.0 else "red"
elif best.residual_hz < 1.0 and margin > 0.3:
    conf, color = "élevée", "green"
elif margin > 0.1 and best.residual_hz < 1.5:
    conf, color = "moyenne", "orange"
else:
    conf, color = "faible", "red"
start_loc = pd.Timestamp(best.start_utc).tz_convert(tz)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Latitude", f"{best.lat:.5f}")
m2.metric("Longitude", f"{best.lon:.5f}")
m3.metric(f"Début ({start_loc:%d/%m/%Y})", f"{start_loc:%H:%M:%S}")
m4.metric("Écart des courbes", f"{best.residual_hz:.2f} Hz")
st.markdown(f"**Confiance : :{color}[{conf}]** — "
            + (f"la 2ᵉ zone candidate est à {km(best.lat, best.lon, other.lat, other.lon):.0f} km, "
               f"avec un score moins bon de {margin:.2f}." if other is not None else "aucune autre zone candidate.")
            + (" Les courbes prédites collent mal aux courbes mesurées (bon accord : moins de 1 Hz) : "
               "probablement un faux appariement, l'avion entendu n'est peut-être pas dans les données ADS-B."
               if best.residual_hz >= 1.5 else ""))
if single:
    zones = []
    for _, r in res.iterrows():
        if all(km(r.lat, r.lon, z.lat, z.lon) > 5 for z in zones):
            zones.append(r)
        if len(zones) == 8:
            break
    st.markdown("**Lieux candidats** (un seul passage : le bon lieu est souvent parmi les premiers, pas forcément "
                "le 1er ; ajoute un 2e passage pour trancher)")
    st.dataframe(pd.DataFrame([dict(
        rang=i + 1, score=round(z.rank_score, 2), **{"écart (Hz)": round(z.residual_hz, 2)},
        lieu=f"{z.lat:.5f}, {z.lon:.5f}", avion=z.aircraft.split(";")[0].split("/", 1)[-1],
        **{"à (km) du 1er": round(km(best.lat, best.lon, z.lat, z.lon))},
        carte=f"https://www.google.com/maps/search/?api=1&query={z.lat:.6f},{z.lon:.6f}") for i, z in enumerate(zones)]),
        hide_index=True, use_container_width=True,
        column_config={"carte": st.column_config.LinkColumn("carte", display_text="ouvrir")})
st.markdown(f"[Ouvrir dans Google Maps](https://www.google.com/maps/search/?api=1&query={best.lat:.6f},{best.lon:.6f})"
            f" · avions : `{best.aircraft}`"
            + (f" · bruit des avions proches : z = {best.broadband_z:+.1f} sur {int(best.near_aircraft)} avions"
               if best.get("near_aircraft", 0) else ""))

top = res.head(10).copy()

near = res[[km(best.lat, best.lon, la, lo) < 15 for la, lo in zip(res.lat, res.lon)]].head(30)
layers = []
cols = [[0, 190, 255], [255, 140, 0], [170, 80, 255], [40, 200, 90]]
tj = os.path.join(S.job, "candidats_traces.json")
avions = json.load(open(tj))["avions"] if os.path.exists(tj) else []
lieu = [float(best.lon), float(best.lat)]
if avions:
    paths, pts, lines = [], [], []
    for i, av in enumerate(avions):
        col = cols[i % len(cols)]
        nom = f"{av['indicatif'] or av['icao']} ({av['type'] or '?'})"
        info_av = (f"passage {av['passage']} · {av['vitesse_kt']:.0f} kt · {av['altitude_cpa_m']:.0f} m sol · "
                   f"au plus près à {pd.Timestamp(av['heure_cpa_utc']).tz_convert(tz):%H:%M:%S}")
        paths.append(dict(chemin=av["chemin"], couleur=col, nom=nom, info=info_av))
        pts.append(dict(pos=av["cpa"], couleur=col, nom=nom, info=info_av))
        lines.append(dict(a=av["cpa"], b=lieu, couleur=col, nom=nom, info=info_av))
    layers += [
        pdk.Layer("PathLayer", paths, get_path="chemin", get_color="couleur", width_min_pixels=3, pickable=True),
        pdk.Layer("LineLayer", lines, get_source_position="a", get_target_position="b", get_color="couleur",
                  get_width=2, pickable=True),
        pdk.Layer("ScatterplotLayer", pts, get_position="pos", get_fill_color="couleur", get_radius=300,
                  radius_min_pixels=5, pickable=True),
        pdk.Layer("TextLayer", pts, get_position="pos", get_text="nom", get_color=[30, 30, 30], get_size=14,
                  get_pixel_offset=[0, -18]),
    ]
cand = [dict(pos=[float(lo), float(la)], nom="position compatible", info="") for la, lo in zip(near.lat, near.lon)]
layers += [
    pdk.Layer("ScatterplotLayer", cand, get_position="pos", get_fill_color=[31, 119, 180, 120], get_radius=60,
              radius_min_pixels=3, pickable=True),
    pdk.Layer("ScatterplotLayer", [dict(pos=lieu, nom="Lieu le plus probable",
                                        info=f"{best.lat:.5f}, {best.lon:.5f}")],
              get_position="pos", get_fill_color=[214, 39, 40], get_radius=120, radius_min_pixels=7, pickable=True),
]
st.pydeck_chart(pdk.Deck(layers=layers, map_provider="carto", map_style="light",
                         initial_view_state=pdk.ViewState(latitude=best.lat, longitude=best.lon, zoom=10),
                         tooltip={"text": "{nom}\n{info}"}), use_container_width=True)
st.caption("Rouge : lieu le plus probable · petits points bleus : autres positions compatibles · lignes de couleur : "
           "trajectoires ADS-B des avions utilisés (±4 min autour de leur passage), gros point = avion au plus près, "
           "trait droit = ligne de visée au plus près. Survole un élément pour le détail.")
for av in avions:
    st.markdown(f"- **Passage {av['passage']}** : {av['indicatif'] or av['icao']} ({av['type'] or 'type inconnu'}), "
                f"{av['vitesse_kt']:.0f} kt, {av['altitude_cpa_m']:.0f} m au-dessus du sol, cap {av['cap_deg']:.0f}°, "
                f"au plus près à {pd.Timestamp(av['heure_cpa_utc']).tz_convert(tz):%H:%M:%S} ; distance au sol "
                f"{km(best.lat, best.lon, av['cpa'][1], av['cpa'][0]):.1f} km")
if S.get("best_png") and os.path.exists(S.best_png):
    st.image(S.best_png, caption="Courbes de l'audio (points) et courbes prédites par les traces ADS-B (rouge) "
             "à la meilleure position.", use_container_width=True)
show = top.assign(**{"début (local)": top.start_utc.map(lambda s: f"{pd.Timestamp(s).tz_convert(tz):%d/%m %H:%M:%S}")})
st.dataframe(show[["rank_score", "residual_hz", "lat", "lon", "ground_elev_m", "début (local)", "aircraft",
                   "broadband_z", "near_aircraft", "unheard_closer"]].rename(columns={
                       "rank_score": "score", "residual_hz": "écart (Hz)", "ground_elev_m": "sol (m)",
                       "aircraft": "avions", "broadband_z": "bruit z", "near_aircraft": "avions proches",
                       "unheard_closer": "plus proches non entendus"}),
             hide_index=True, use_container_width=True)
with open(os.path.join(S.job, "candidats.csv"), "rb") as fh:
    st.download_button("Télécharger tous les candidats (CSV)", fh, "candidats.csv")

if st.toggle("🎯 Vérifier une position connue (diagnostic)", key="w_check_open"):
    st.caption("Si tu connais le vrai lieu (enregistrement test, défi résolu), l'app regarde quels avions ADS-B "
               "expliquent chaque passage vu de ce point. Ça dit si l'erreur vient des données (avion absent "
               "de l'ADS-B), des passages ou de la recherche.")
    ctxt = st.text_input("Vraie position (latitude, longitude)", key="w_truth",
                         placeholder="ex. 51.71588, 5.19204  (ou un lien Google Maps)")
    sel_now = [r["fichier"] for r in S.passes if r.get("utiliser")] or S.get("loc_passes") or []
    st.caption(f"Passages vérifiés : ceux cochés dans la section 2 ({len(sel_now)}). Astuce : coche-les tous pour "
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
            if len(set(ids)) < len(ids) and not same_ac:
                twice = ", ".join(sorted({r["indicatif"] or r["icao"] for r in tops if ids.count(r["icao"]) > 1}))
                why.append(f"le même avion ({twice}) explique plusieurs passages : coche « Autoriser le même avion "
                           "pour deux passages »")
            for p, r in zip(chk["passes"], tops):
                too_high = r.get("hauteur_m", 0) > p["d_m"] * (1 + dist_tol)
                hors_vitesse = abs(r.get("ecart_vitesse", 0)) > speed_tol and not r.get("dans_profil", False)
                if hors_vitesse or too_high or r.get("ecart_position_m", 0) > 2500:
                    why.append(f"{p.get('nom', 'P' + str(p['passage']))} : l'avion {r['indicatif'] or r['icao']} passait à {r['vitesse_kt']} kt "
                               f"et {r['distance_m']} m, mais la courbe a été mesurée à {p['v_kt']} kt et {p['d_m']} m "
                               "(hors tolérances) : choisis « Tolérances : larges » ou refais ce passage au zoom")
            st.warning("Le vrai point explique les passages aussi bien que le point trouvé : la recherche l'a raté. "
                       + ("Pourquoi : " + " ; ".join(why) + ". Puis relance la localisation." if why else
                          "Augmente « Hypothèses affinées » ou l'incertitude sur l'heure, ou ajoute un 3e passage "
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
                         hide_index=True, use_container_width=True)
        if chk["near"]:
            st.markdown("**Avions ADS-B passés à moins de 10 km du vrai point pendant l'enregistrement**")
            nd = pd.DataFrame(chk["near"])
            nd["moment"] = nd["moment_s"].map(lambda v: P._mmss(v) if v >= 0 else f"-{P._mmss(-v)}")
            st.dataframe(nd[["moment", "indicatif", "type", "helice", "distance_sol_km", "hauteur_m", "vitesse_kt",
                             "icao"]].rename(columns={"helice": "hélice", "distance_sol_km": "distance (km)",
                                                      "hauteur_m": "hauteur (m)", "vitesse_kt": "vitesse (kt)"}),
                         hide_index=True, use_container_width=True)
        else:
            st.info("Aucun avion ADS-B n'est passé à moins de 10 km du vrai point pendant l'enregistrement.")
