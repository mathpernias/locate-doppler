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
