"""Runs the Streamlit app headlessly. Needs a trained model: set BERT_MODEL or put it in models/."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fakenews.config import bert_source

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_without_model_shows_help(monkeypatch, tmp_path):
    monkeypatch.delenv("BERT_MODEL", raising=False)
    monkeypatch.setattr("fakenews.config.LOCAL_BERT_DIR", tmp_path / "missing")
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert any("model was not found" in w.value for w in at.warning)


@pytest.mark.skipif(bert_source() is None, reason="no trained model available")
def test_app_gives_verdict():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input[0].input("Shocking secret miracle cures everything overnight").run()
    at.button[0].click().run()
    assert not at.exception
    messages = [m.value for m in list(at.success) + list(at.error)]
    assert any("Likely" in m for m in messages)


def test_empty_headline_is_rejected():
    if bert_source() is None:
        pytest.skip("no trained model available")
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.button[0].click().run()
    assert any("enter a headline" in e.value for e in at.error)
