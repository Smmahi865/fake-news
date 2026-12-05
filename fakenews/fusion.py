"""Combine the text score and the image scores into one verdict (Phase 2).

The weights are learned in notebooks/Phase2_Fake_News_Colab.ipynb, on the validation
set only, and saved as a small text file: fusion.json. A logistic regression is just

    P(fake) = sigmoid(w1*x1 + w2*x2 + ... + b)

so the app only needs the numbers w and b. It does not need scikit-learn.

fused_prob() must match the notebook (tests/test_fusion.py checks that they stay identical).
"""
import json

import numpy as np

from .config import CLIP_MODEL_ID

# the numbers the fusion can use, by name
TEXT, SIMILARITY, EMBEDDINGS = "prob_fake_bert", "clip_similarity", "prob_fake_clip_embeddings"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fused_prob(spec, prob_fake_text, clip_similarity, image_emb=None, text_emb=None):
    """Final P(fake) from the saved fusion weights (plain numpy, the same maths as scikit-learn)."""
    values = {"prob_fake_bert": prob_fake_text, "clip_similarity": clip_similarity}
    clf = spec.get("embedding_classifier")
    if clf:      # small classifier that reads CLIP's image + headline embeddings
        emb = np.concatenate([image_emb, text_emb])
        values["prob_fake_clip_embeddings"] = sigmoid(float(np.dot(clf["coef"], emb)) + clf["intercept"])
    x = [values[name] for name in spec["features"]]
    return float(sigmoid(float(np.dot(spec["coef"], x)) + spec["intercept"]))


class Fusion:
    """The saved fusion weights, checked once when loaded."""

    def __init__(self, spec: dict):
        if not isinstance(spec, dict):
            raise ValueError("fusion file: expected a JSON object")
        features = spec.get("features") or []
        unknown = set(features) - {TEXT, SIMILARITY, EMBEDDINGS}
        if not features or unknown:
            raise ValueError(f"fusion file has unknown features: {sorted(unknown) or features}")
        if len(spec.get("coef", [])) != len(features):
            raise ValueError("fusion file: need one weight per feature")
        if EMBEDDINGS in features and not spec.get("embedding_classifier"):
            raise ValueError("fusion file: the embedding classifier is missing")
        if spec.get("clip_model", CLIP_MODEL_ID) != CLIP_MODEL_ID:
            raise ValueError(f"fusion file was made with {spec['clip_model']}, but the app uses {CLIP_MODEL_ID}")
        self.spec = spec
        self.quantiles = np.asarray(spec.get("similarity_quantiles") or [], dtype=float)

    @classmethod
    def load(cls, path) -> "Fusion":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @property
    def name(self) -> str:
        return self.spec.get("name", "BERT + CLIP")

    @property
    def test_results(self) -> list[dict]:
        return self.spec.get("test_results") or []

    @property
    def quick_test(self) -> bool:
        """True when the file comes from a QUICK_TEST notebook run (results not meaningful)."""
        return bool(self.spec.get("quick_test"))

    @property
    def usual_similarity(self) -> tuple[float, float] | None:
        """The range that holds the middle 80% of the validation posts' similarity values."""
        if len(self.quantiles) != 101:
            return None
        return float(self.quantiles[10]), float(self.quantiles[90])

    def prob_fake(self, prob_fake_text: float, clip_similarity: float,
                  image_emb=None, text_emb=None) -> float:
        return fused_prob(self.spec, prob_fake_text, clip_similarity, image_emb, text_emb)

    def similarity_percentile(self, clip_similarity: float) -> float | None:
        """Share (0-100) of the validation posts whose image matched its headline less well than this."""
        if len(self.quantiles) < 2:
            return None
        rank = np.searchsorted(self.quantiles, clip_similarity) / (len(self.quantiles) - 1)
        return float(np.clip(100 * rank, 0, 100))


def combine(prob_fake_text: float, clip_similarity: float, fusion: Fusion,
            image_emb=None, text_emb=None) -> float:
    """Final P(fake) for one post."""
    return fusion.prob_fake(prob_fake_text, clip_similarity, image_emb, text_emb)
