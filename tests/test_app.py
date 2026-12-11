"""Runs the Streamlit app headlessly.

Most tests need a trained model: set BERT_MODEL or put it in models/.
The photo tests also need fusion.json (FUSION_FILE or models/) and CLIP in the local cache.
"""
import io
from pathlib import Path

import pytest
from conftest import clip_is_downloaded
from PIL import Image
from streamlit.testing.v1 import AppTest

from fakenews.config import bert_source, fusion_source

APP = str(Path(__file__).resolve().parent.parent / "app.py")
HEADLINE = "Shocking secret miracle cures everything overnight"

needs_model = pytest.mark.skipif(bert_source() is None, reason="no trained model available")
needs_clip = pytest.mark.skipif(bert_source() is None or not clip_is_downloaded(),
                                reason="needs a trained model and CLIP in the local cache")


def photo_bytes(fmt="PNG"):
    """A small made-up picture: blue sky over a green field."""
    img = Image.new("RGB", (320, 240), (90, 150, 230))
    img.paste((60, 140, 60), (0, 150, 320, 240))
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def checked(at, headline=HEADLINE, photo=None):
    """Type a headline, optionally add a photo, and press Check."""
    at.text_input[0].input(headline).run()
    if photo is not None:
        at.file_uploader[0].upload("photo.png", photo, "image/png").run()
    return at.button[0].click().run()


def verdicts(at):
    return [m.value for m in list(at.success) + list(at.error) if "Likely" in m.value]


def metrics(at):
    return {m.label: m.value for m in at.metric}


def test_app_without_model_shows_help(monkeypatch, tmp_path):
    monkeypatch.delenv("BERT_MODEL", raising=False)
    monkeypatch.setattr("fakenews.config.LOCAL_BERT_DIR", tmp_path / "missing")
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert any("model was not found" in w.value for w in at.warning)


@needs_model
def test_app_gives_verdict():
    at = checked(AppTest.from_file(APP, default_timeout=120).run())
    assert not at.exception
    assert len(verdicts(at)) == 1


@needs_model
def test_empty_headline_is_rejected():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.button[0].click().run()
    assert any("enter a headline" in e.value for e in at.error)
    assert not verdicts(at)


@needs_model
def test_without_photo_the_verdict_comes_from_the_words():
    at = checked(AppTest.from_file(APP, default_timeout=120).run())
    shown = metrics(at)
    assert shown["Photo match"] == "no photo"
    assert shown["Final: chance of fake"] == shown["Words: chance of fake"]
    assert any("no photo was given" in m.value for m in at.markdown)


@needs_clip
def test_photo_without_fusion_file_keeps_the_text_verdict(monkeypatch, tmp_path):
    monkeypatch.setenv("FUSION_FILE", str(tmp_path / "missing.json"))
    at = checked(AppTest.from_file(APP, default_timeout=300).run(), photo=photo_bytes())
    assert not at.exception
    shown = metrics(at)
    assert 0 < float(shown["Photo match"]) < 1
    assert shown["Final: chance of fake"] == shown["Words: chance of fake"]
    assert any("fusion.json" in i.value for i in at.info)
    assert any("not set up yet" in m.value for m in at.markdown)


@needs_clip
@pytest.mark.skipif(fusion_source(bert=bert_source()) is None, reason="no fusion.json available")
def test_photo_gives_combined_verdict():
    at = checked(AppTest.from_file(APP, default_timeout=300).run(), photo=photo_bytes())
    assert not at.exception
    assert len(verdicts(at)) == 1
    shown = metrics(at)
    assert 0 < float(shown["Photo match"]) < 1
    assert any("adding the photo" in m.value for m in at.markdown)
    assert at.dataframe, "the results table from fusion.json should be shown"


@needs_model
def test_unreadable_image_is_reported():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.file_uploader[0].upload("broken.png", b"this is not a picture", "image/png").run()
    assert not at.exception
    assert any("could not be read as an image" in e.value for e in at.error)
    at = checked(at)                      # the headline can still be checked
    assert metrics(at)["Photo match"] == "no photo"
