"""The whole check for one post: words -> photo -> combined verdict.

The app calls check_post(). It is kept apart from the web page so it can be tested alone.
"""
from dataclasses import dataclass

from .config import FAKE_THRESHOLD


@dataclass
class Result:
    prob_fake_text: float                         # BERT: chance the headline is fake
    prob_fake: float                              # final answer (same as text when no image is used)
    clip_similarity: float | None = None          # CLIP: how well the image matches the headline
    similarity_percentile: float | None = None    # share of our validation posts that matched less well
    used_image: bool = False                      # True when the image changed the final answer

    @property
    def is_fake(self) -> bool:
        return self.prob_fake >= FAKE_THRESHOLD

    @property
    def confidence(self) -> float:
        return self.prob_fake if self.is_fake else 1 - self.prob_fake

    @property
    def verdict(self) -> str:
        return "Likely FAKE" if self.is_fake else "Likely REAL"


def check_post(headline: str, image=None, *, text_model, clip_model=None, fusion=None) -> Result:
    """Check one headline, with its image if there is one.

    text_model: fakenews.text_model.TextClassifier
    clip_model: fakenews.image_model.ImageTextModel (needed only when an image is given)
    fusion:     fakenews.fusion.Fusion, or None. Without it the image-match score is still
                measured, but the verdict comes from the text alone.
    """
    p_text = float(text_model.prob_fake([headline])[0])
    if image is None or clip_model is None:
        return Result(prob_fake_text=p_text, prob_fake=p_text)

    image_emb = clip_model.embed_images([image])[0]
    text_emb = clip_model.embed_texts([headline])[0]
    similarity = float(image_emb @ text_emb)
    if fusion is None:
        return Result(prob_fake_text=p_text, prob_fake=p_text, clip_similarity=similarity)

    return Result(prob_fake_text=p_text,
                  prob_fake=fusion.prob_fake(p_text, similarity, image_emb, text_emb),
                  clip_similarity=similarity,
                  similarity_percentile=fusion.similarity_percentile(similarity),
                  used_image=True)


def explain(result: Result, fusion=None) -> list[str]:
    """The result in plain sentences (Markdown), one per check."""
    p_text = result.prob_fake_text
    lines = [f"**The words:** BERT gives this headline a **{p_text:.0%}** chance of being fake. "
             f"It reads like the {'fake' if p_text >= FAKE_THRESHOLD else 'real'} posts it learned from."]

    if result.clip_similarity is None:
        lines.append("**The photo:** no photo was given, so the verdict comes from the words alone. "
                     "Add the post's photo for the full check.")
        return lines

    photo = f"**The photo:** CLIP's match score between the photo and the headline is **{result.clip_similarity:.2f}**"
    if result.similarity_percentile is not None:
        photo += f", higher than {result.similarity_percentile:.0f}% of the posts we tested"
    usual = fusion.usual_similarity if fusion is not None else None
    if usual:
        photo += f". Most posts score between {usual[0]:.2f} and {usual[1]:.2f}"
    lines.append(photo + ".")

    if not result.used_image:
        lines.append("**Together:** the combined check is not set up yet, so the verdict comes from the words alone.")
    elif abs(result.prob_fake - p_text) < 0.005:
        lines.append(f"**Together:** adding the photo left the chance of fake at about **{result.prob_fake:.0%}**.")
    else:
        lines.append(f"**Together:** adding the photo moved the chance of fake from {p_text:.0%} "
                     f"to **{result.prob_fake:.0%}**.")
    return lines
