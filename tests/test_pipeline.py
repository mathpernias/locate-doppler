"""Fonctions sans interface : saisies de l'utilisateur et fenêtre des traces."""
import datetime as dt

import pytest

import pipeline as P


@pytest.mark.parametrize("texte, secondes", [
    ("1:02:03", 3723), ("62:03", 3723), ("3723", 3723), ("1h02m03s", 3723), ("1h30", 5400), ("90m", 5400),
    ("45s", 45), ("", None)])
def test_parse_hms(texte, secondes):
    assert P.parse_hms(texte) == secondes


@pytest.mark.parametrize("texte", ["abc", "1:2:3:4", "1:xx"])
def test_parse_hms_refuse(texte):
    with pytest.raises(ValueError):
        P.parse_hms(texte)


@pytest.mark.parametrize("texte", ["51.71588, 5.19204", "51.71588 5.19204",
                                   "https://www.google.com/maps/@51.71588,5.19204,14z"])
def test_parse_latlon(texte):
    assert P.parse_latlon(texte) == (51.71588, 5.19204)


def test_parse_latlon_hors_limites():
    with pytest.raises(ValueError):
        P.parse_latlon("95.0, 5.0")


def test_la_marge_ne_charge_pas_un_jour_de_plus():
    """Chaque jour d'archive pèse environ 4 Go : un enregistrement qui finit à minuit n'en demande qu'un."""
    debut = dt.datetime(2026, 9, 8, 23, 0, tzinfo=dt.timezone.utc).timestamp()
    t0, t1, jours = P.track_window(debut, 0, 3600)
    assert jours == [dt.date(2026, 9, 8)]
    assert t0 == debut - 900 and t1 < debut + 3600


def test_archive_au_nom_inhabituel(tmp_path):
    """Fin mai et début juin 2025, adsb.lol a publié ses archives sous « prod-0tmp »."""
    jour = dt.date(2025, 6, 2)
    noms = [tmp_path / f"v2025.06.02-planes-readsb-prod-0tmp.tar.{s}" for s in ("aa", "ab")]
    for n in noms:
        n.write_bytes(b"x")
    chemins, _ = P.local_archive(jour, (str(tmp_path),))
    assert chemins == [str(n) for n in noms]


def _passage(raie_f):
    return dict(v_ms=45.0, d_slant_m=1500.0, f0_hz=68.0, t=[0.0, 60.0, 120.0], t_cpa_rx_s=60.0,
                raie_t=[0.0, 60.0, 120.0], raie_f=raie_f)


def test_moteur_sur_place_ecarte():
    """Un parc sans avion : des raies qui ne varient que de 5 à 11 % ne sont pas des passages."""
    ok, raison = P.plausibility(_passage([69.0, 67.0, 65.0]))
    assert not ok and "ne baisse presque pas" in raison
    assert P.plausibility(_passage([90.0, 75.0, 62.0]))[0]


def test_turbopropulseur_rapide_garde():
    """Un Dash 8-400 croise à 360 kt : son passage ne doit pas être écarté, contrairement à un jet."""
    r = _passage([160.0, 100.0, 70.0]) | dict(d_slant_m=10000.0, f0_hz=90.0)
    assert P.plausibility(r | dict(v_ms=180.0)) == (True, "")
    assert "trop rapide" in P.plausibility(r | dict(v_ms=235.0))[1]
