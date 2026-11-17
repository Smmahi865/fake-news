"""Combine the text score and the image score into one verdict (Phase 2, not built yet).

Plan: a small Logistic Regression on [BERT P(fake), CLIP similarity], fitted on the
validation set only, saved to models/fusion.joblib.
"""


def combine(prob_fake_text: float, clip_similarity: float) -> float:
    raise NotImplementedError("Phase 2: score fusion")
