"""Streamlit app: Multimodal Fake News Detection (CSE466, Group 02).

Run locally:   streamlit run app.py
BERT checks the headline. If an image is given, CLIP checks how well it matches the
headline, and the scores are combined into one verdict.
"""
import io
import os

import streamlit as st
from PIL import Image, ImageOps

from fakenews.config import bert_source, fusion_source
from fakenews.pipeline import check_post, explain

st.set_page_config(page_title="Fake News Checker", page_icon="📰", layout="centered")

METRIC_NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}


def secret(name):
    try:
        return st.secrets.get(name)
    except Exception:          # no secrets file locally
        return None


@st.cache_resource(show_spinner="Loading the text model (first time only)...")
def load_text_model(source):
    from fakenews.text_model import TextClassifier
    return TextClassifier(source)


@st.cache_resource(show_spinner="Loading the image model (first time only, about a minute)...")
def load_clip_model():
    from fakenews.image_model import ImageTextModel
    return ImageTextModel()


@st.cache_resource(show_spinner=False)
def _read_fusion(bert, override):
    from fakenews.fusion import Fusion
    path = fusion_source(override, bert)
    if path is None:
        raise FileNotFoundError("no fusion file")      # errors are not cached, so it is tried again later
    return Fusion.load(path)


def load_fusion(bert):
    """The weights that combine the text and image scores, or None if they are not available."""
    override = secret("FUSION_FILE") or os.environ.get("FUSION_FILE")   # part of the cache key
    try:
        return _read_fusion(bert, override)
    except (OSError, ValueError):
        return None


def open_image(upload):
    """Uploaded file -> RGB picture, or None (with a message) if it cannot be read."""
    if upload is None:
        return None
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(upload.getvalue())))   # phone photos: turn upright
        return img.convert("RGB")
    except Exception:
        st.error("This file could not be read as an image. Please try a JPG or PNG.")
        return None


st.title("📰 Fake News Checker")
st.caption("Enter a news headline and add its photo. The checker reads the words, looks at the photo, "
           "and tells you how likely the post is fake.")

source = bert_source(secret("BERT_MODEL"))
if source is None:
    st.warning(
        "The trained model was not found. Either copy the `bert_text_classifier` folder from "
        "Google Drive (`MyDrive/fake-news/phase1/models/`) into `models/`, or set `BERT_MODEL` "
        "to a Hugging Face Hub model id (see README)."
    )
    st.stop()

fusion = load_fusion(source)
if fusion is not None and fusion.quick_test:
    st.warning("The loaded `fusion.json` comes from a quick test run, so the results are not meaningful. "
               "Run the notebooks with `QUICK_TEST = False`.")

headline = st.text_input("News headline", placeholder="e.g. Scientists discover new species of frog in the Amazon")
upload = st.file_uploader("News image (optional, needed for the photo check)", type=["jpg", "jpeg", "png", "webp"])
image = open_image(upload)
if image is not None:
    st.image(image, width=300)
    if fusion is None:
        st.info("The combined check is not set up yet: `fusion.json` was not found (it is made by the Phase 2 "
                "notebook). The photo match is still measured, but the verdict uses the headline only.")

if st.button("Check", type="primary"):
    if not headline.strip():
        st.error("Please enter a headline.")
        st.stop()

    text_model = load_text_model(source)
    clip_model = load_clip_model() if image is not None else None
    with st.spinner("Checking..."):
        result = check_post(headline, image, text_model=text_model, clip_model=clip_model, fusion=fusion)

    st.subheader("Result")
    col1, col2, col3 = st.columns(3)
    col1.metric("Words: chance of fake", f"{result.prob_fake_text:.0%}",
                help="BERT's estimate from the headline alone.")
    col2.metric("Photo match", "no photo" if result.clip_similarity is None else f"{result.clip_similarity:.2f}",
                help="CLIP's cosine similarity between the photo and the headline. Higher means a closer match.")
    col3.metric("Final: chance of fake", f"{result.prob_fake:.0%}",
                help="Words and photo combined." if result.used_image else "From the words alone.")

    (st.error if result.is_fake else st.success)(f"**{result.verdict}** (confidence {result.confidence:.0%})")
    st.progress(result.confidence)

    st.markdown("**Why this result**")
    st.markdown("\n".join(f"- {line}" for line in explain(result, fusion)))

with st.expander("How it works, and how good it is"):
    st.markdown(
        "1. **The words.** BERT, a language model, was fine-tuned on thousands of labelled posts to tell "
        "real headlines from fake ones. It gives the *chance of fake* for the headline.\n"
        "2. **The photo.** CLIP, a model that understands pictures and sentences together, measures how well "
        "the photo matches the headline. CLIP is used as it is, without training.\n"
        "3. **Together.** A small Logistic Regression weighs the scores and gives the final chance of fake. "
        "Its weights were fitted on validation posts that neither model was trained on."
    )
    if fusion is not None and fusion.test_results:
        posts = (fusion.spec.get("fitted_on") or {}).get("test_posts")
        st.markdown(f"**Results on {posts or 'the'} test posts** the models had never seen "
                    f"(the app uses *{fusion.name}*):")
        st.dataframe([{"Model": r["model"], **{name: r[key] for key, name in METRIC_NAMES.items() if key in r}}
                      for r in fusion.test_results], hide_index=True)
    st.markdown(
        "**Limits.** The models learned from English Reddit posts (the Fakeddit dataset), where *fake* also "
        "covers satire and edited photos. They can be wrong, most of all on ordinary news headlines that "
        "look different from that data."
    )

st.divider()
st.caption("A screening aid, not a fact-checker: always verify important claims with trusted sources. "
           "Models: BERT fine-tuned on Fakeddit (Nakamura et al., 2020) and CLIP ViT-B/32 (Radford et al., 2021).")
