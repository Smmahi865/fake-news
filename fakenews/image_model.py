"""CLIP image-text check (Phase 2).

CLIP turns a picture and a sentence into two lists of 512 numbers ("embeddings").
If the two lists point the same way (high cosine similarity), the picture matches
the sentence. CLIP is used as it is, with no training.

prepare_image() and to_pixels() must match notebooks/Phase2_Fake_News_Colab.ipynb
(tests/test_image_model.py checks that they stay identical).
"""
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, CLIPModel

from .config import CLIP_IMAGE_SIZE, CLIP_MAX_TOKENS, CLIP_MEAN, CLIP_MODEL_ID, CLIP_STD


def prepare_image(img, size=CLIP_IMAGE_SIZE):
    """Any picture -> size x size RGB, the way CLIP expects: shrink the short side, crop the centre."""
    img = img.convert("RGB")
    w, h = img.size
    w, h = (size, int(size * h / w)) if w <= h else (int(size * w / h), size)   # short side becomes `size`
    img = img.resize((w, h), Image.BICUBIC)
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def to_pixels(img):
    """Prepared RGB picture -> normalised array of shape (3, height, width) for CLIP."""
    x = np.asarray(img, dtype=np.float32) / 255.0
    return ((x - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1).astype(np.float32)


def _unit(t: torch.Tensor) -> np.ndarray:
    """Scale every embedding to length 1, so a dot product is the cosine similarity."""
    return (t / t.norm(dim=-1, keepdim=True)).float().cpu().numpy()


class ImageTextModel:
    def __init__(self, model_id: str = CLIP_MODEL_ID, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def embed_images(self, images) -> np.ndarray:
        """PIL images -> array (n, 512), one unit-length embedding per image."""
        pixels = np.stack([to_pixels(prepare_image(im)) for im in images])
        out = self.model.vision_model(pixel_values=torch.from_numpy(pixels).to(self.device))
        return _unit(self.model.visual_projection(out.pooler_output))

    @torch.no_grad()
    def embed_texts(self, texts) -> np.ndarray:
        """Sentences -> array (n, 512), one unit-length embedding per sentence."""
        enc = self.tokenizer([str(t).strip() for t in texts], padding=True, truncation=True,
                             max_length=CLIP_MAX_TOKENS, return_tensors="pt").to(self.device)
        out = self.model.text_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        return _unit(self.model.text_projection(out.pooler_output))

    def similarity(self, image, headline: str) -> float:
        """Cosine similarity between one image and one headline (higher = better match)."""
        return float(self.embed_images([image])[0] @ self.embed_texts([headline])[0])


def image_text_similarity(image, headline: str, model: ImageTextModel | None = None) -> float:
    """Convenience wrapper: loads CLIP if no model is passed in."""
    return (model or ImageTextModel()).similarity(image, headline)
