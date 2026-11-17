"""CLIP image-text consistency (Phase 2, not built yet).

Plan: load CLIP (config.CLIP_MODEL_ID) without training, embed the image and the
headline, and return their cosine similarity (higher = the image matches the text).
"""


def image_text_similarity(image, headline: str) -> float:
    raise NotImplementedError("Phase 2: CLIP image-text similarity")
