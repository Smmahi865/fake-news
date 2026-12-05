"""Project-wide settings. Keep these in sync with the Colab notebooks."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
LOCAL_BERT_DIR = MODELS_DIR / "bert_text_classifier"
LOCAL_FUSION_FILE = MODELS_DIR / "fusion.json"
FUSION_FILENAME = "fusion.json"     # its name next to the BERT model (in a folder or on Hugging Face)

MAX_LEN = 128                       # same as training
LABELS = {0: "real", 1: "fake"}     # label 1 = FAKE everywhere in the project
FAKE_THRESHOLD = 0.5

# CLIP (Phase 2). The same values are used in notebooks/Phase2_Fake_News_Colab.ipynb.
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
CLIP_IMAGE_SIZE = 224
CLIP_MAX_TOKENS = 77
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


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


def fusion_source(override: str | None = None, bert: str | None = None) -> str | None:
    """Where to find fusion.json, the weights that combine the text and image scores.

    Order: explicit override -> FUSION_FILE env var -> models/fusion.json ->
    next to the BERT model (same folder, or same Hugging Face repo).
    Returns a local file path, or None if there is no fusion file (the app then
    gives a text-only verdict).
    """
    src = override or os.environ.get("FUSION_FILE")
    if src:
        return src
    if LOCAL_FUSION_FILE.exists():
        return str(LOCAL_FUSION_FILE)
    if not bert:
        return None
    if Path(bert).is_dir():
        beside = Path(bert) / FUSION_FILENAME
        return str(beside) if beside.exists() else None
    try:                                    # bert is a Hugging Face repo id: download the small file
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=bert, filename=FUSION_FILENAME)
    except Exception:                       # not uploaded yet, or no internet
        return None
