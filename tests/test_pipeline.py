"""check_post() and explain() with stand-in models, so no trained model is needed."""
import numpy as np
import pytest

from fakenews.config import CLIP_MODEL_ID
from fakenews.fusion import Fusion
from fakenews.pipeline import Result, check_post, explain


class StubText:
    def __init__(self, p):
        self.p, self.seen = p, []

    def prob_fake(self, headlines):
        self.seen += headlines
        return [self.p] * len(headlines)


class StubClip:
    """Image embedding (1, 0) and headline embedding (0.6, 0.8): cosine similarity 0.6."""

    def embed_images(self, images):
        return np.array([[1.0, 0.0]] * len(images))

    def embed_texts(self, texts):
        return np.array([[0.6, 0.8]] * len(texts))


FUSION = Fusion({"features": ["prob_fake_bert", "clip_similarity"], "coef": [4.0, -5.0], "intercept": 1.0,
                 "clip_model": CLIP_MODEL_ID, "similarity_quantiles": list(np.linspace(0.0, 1.0, 101))})
IMAGE = object()     # the stand-in CLIP never looks at it


def test_text_only():
    text = StubText(0.8)
    r = check_post("Some headline", text_model=text)
    assert text.seen == ["Some headline"]
    assert (r.prob_fake_text, r.prob_fake, r.clip_similarity, r.used_image) == (0.8, 0.8, None, False)
    assert r.is_fake and r.verdict == "Likely FAKE" and r.confidence == pytest.approx(0.8)


def test_image_without_fusion_measures_the_match_but_keeps_the_text_verdict():
    r = check_post("Some headline", IMAGE, text_model=StubText(0.2), clip_model=StubClip())
    assert r.clip_similarity == pytest.approx(0.6)
    assert r.prob_fake == 0.2 and not r.used_image and r.similarity_percentile is None
    assert r.verdict == "Likely REAL" and r.confidence == pytest.approx(0.8)


def test_image_with_fusion_changes_the_verdict():
    r = check_post("Some headline", IMAGE, text_model=StubText(0.8), clip_model=StubClip(), fusion=FUSION)
    expected = 1 / (1 + np.exp(-(4.0 * 0.8 - 5.0 * 0.6 + 1.0)))
    assert r.used_image and r.prob_fake == pytest.approx(expected)
    assert r.prob_fake_text == 0.8 and r.clip_similarity == pytest.approx(0.6)
    assert r.similarity_percentile == pytest.approx(60, abs=1)


def test_threshold_is_half():
    assert Result(prob_fake_text=0.5, prob_fake=0.5).is_fake
    assert not Result(prob_fake_text=0.49, prob_fake=0.49).is_fake


def test_explain_text_only():
    lines = explain(Result(prob_fake_text=0.82, prob_fake=0.82))
    assert len(lines) == 2
    assert "82%" in lines[0] and "fake posts" in lines[0]
    assert "no photo was given" in lines[1]


def test_explain_with_photo():
    r = check_post("Some headline", IMAGE, text_model=StubText(0.8), clip_model=StubClip(), fusion=FUSION)
    words, photo, together = explain(r, FUSION)
    assert "0.60" in photo and "higher than 60% of the posts" in photo
    assert "between 0.10 and 0.90" in photo
    assert "from 80% to" in together and f"{r.prob_fake:.0%}" in together


def test_explain_says_when_the_photo_was_not_used():
    r = check_post("Some headline", IMAGE, text_model=StubText(0.3), clip_model=StubClip())
    lines = explain(r)
    assert "real posts" in lines[0]
    assert "0.60" in lines[1]
    assert "not set up yet" in lines[2]
