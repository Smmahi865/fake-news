"""Project-wide settings. Keep these in sync with the Colab notebooks."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
LOCAL_BERT_DIR = MODELS_DIR / "bert_text_classifier"

MAX_LEN = 128                       # same as training
LABELS = {0: "real", 1: "fake"}     # label 1 = FAKE everywhere in the project
FAKE_THRESHOLD = 0.5

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"   # Phase 2


def bert_source(override: str | None = None) -> str | None:
    """Where to load the fine-tuned BERT from.

    Order: explicit override (e.g. a Streamlit secret) -> BERT_MODEL env var ->
    local models/bert_text_classifier folder. The value can be a local folder
    or a Hugging Face Hub id like "your-name/fake-news-bert".
    Returns None if nothing is available.
    """
    src = override or os.environ.get("BERT_MODEL")
    if src:
        return src
    if (LOCAL_BERT_DIR / "config.json").exists():
        return str(LOCAL_BERT_DIR)
    return None
