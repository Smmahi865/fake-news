# models/

Trained models live here when you run the app locally. They are **not** stored in Git, because they are too big.

To run the app on your own computer, download two things from Google Drive and put them here:

| From Google Drive | Put it here | Needed for |
|---|---|---|
| `MyDrive/fake-news/phase1/models/bert_text_classifier/` (the whole folder) | `models/bert_text_classifier/` | the text check (BERT) |
| `MyDrive/fake-news/phase2/fusion.json` | `models/fusion.json` | the combined verdict (text + image) |

You should end up with `models/bert_text_classifier/config.json` and `models/fusion.json`.

CLIP does not go here. The app downloads the original CLIP from Hugging Face by itself the first time an image is checked (about 600 MB).

Without `fusion.json` the app still works, but the verdict uses the headline only.

On Streamlit Cloud, the app loads both files from Hugging Face instead. See the main README, section "Deploy to Streamlit Cloud".
