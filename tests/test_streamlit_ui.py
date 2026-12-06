"""Verify Streamlit 5-tab interactive app renders cleanly and handles live sandbox actions."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app_streamlit.py")


def test_streamlit_app_renders_and_queries_cleanly() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 5

    # Switch sidebar model to offline calibrated profile and click the live triplet query button
    at.sidebar.selectbox[0].select("sim-prior-heavy").run()
    assert not at.exception
    query_btn = next(b for b in at.button if "Live Triplet" in b.label)
    query_btn.click().run()
    assert not at.exception
