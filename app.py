"""Streamlit app: Multimodal Fake News Detection (CSE466, Group 02).

Run locally:   streamlit run app.py
Phase 1: text check (BERT) works. Phase 2 adds the image check (CLIP) and the combined verdict.
"""
import streamlit as st

from fakenews.config import FAKE_THRESHOLD, bert_source

st.set_page_config(page_title="Fake News Checker", page_icon="📰", layout="centered")


def secret(name):
    try:
        return st.secrets.get(name)
    except Exception:          # no secrets file locally
        return None


@st.cache_resource(show_spinner="Loading the text model (first time only)...")
def load_text_model(source):
    from fakenews.text_model import TextClassifier
    return TextClassifier(source)


st.title("📰 Fake News Checker")
st.caption("Enter a news headline (and optionally its image) to get a first-pass credibility check.")

source = bert_source(secret("BERT_MODEL"))
if source is None:
    st.warning(
        "The trained model was not found. Either copy the `bert_text_classifier` folder from "
        "Google Drive (`MyDrive/fake-news/phase1/models/`) into `models/`, or set `BERT_MODEL` "
        "to a Hugging Face Hub model id (see README)."
    )
    st.stop()

headline = st.text_input("News headline", placeholder="e.g. Scientists discover new species of frog in the Amazon")
image = st.file_uploader("News image (optional)", type=["jpg", "jpeg", "png", "webp"])
if image is not None:
    st.image(image, width=300)
    st.info("Image check (CLIP) is coming in Phase 2. For now only the headline is analysed.")

if st.button("Check", type="primary"):
    if not headline.strip():
        st.error("Please enter a headline.")
        st.stop()

    p_fake = load_text_model(source).prob_fake([headline])[0]
    is_fake = p_fake >= FAKE_THRESHOLD
    confidence = p_fake if is_fake else 1 - p_fake

    st.subheader("Result")
    col1, col2 = st.columns(2)
    col1.metric("Text: chance of fake", f"{p_fake:.0%}")
    col2.metric("Image match", "Phase 2")

    verdict = "Likely FAKE" if is_fake else "Likely REAL"
    (st.error if is_fake else st.success)(f"**{verdict}** (confidence {confidence:.0%})")
    st.progress(confidence)

st.divider()
st.caption("A screening aid, not a fact-checker: always verify important claims with trusted sources. "
           "Model: BERT fine-tuned on Fakeddit (Nakamura et al., 2020).")
