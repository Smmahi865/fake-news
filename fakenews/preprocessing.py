"""Text cleaning. Must match clean_text() in notebooks/Phase1_Fake_News_Colab.ipynb
(tests/test_preprocessing.py checks that they stay identical)."""
import re


def clean_text(t) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)        # URLs
    t = re.sub(r"[^a-z0-9\s']", " ", t)            # special characters
    return re.sub(r"\s+", " ", t).strip()
