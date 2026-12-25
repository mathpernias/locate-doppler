"""L'interface s'ouvre sans exception (sans navigateur, sans réseau)."""
import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def test_ouverture():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title


def test_source_video():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio(key="w_src").set_value("▶️ Lien vidéo (YouTube, Twitch…)").run()
    assert not at.exception
    assert at.text_input(key="w_yt_url") is not None
