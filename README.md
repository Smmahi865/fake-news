# Multimodal Fake News Detection (BERT + CLIP)

**Course:** CSE466 – Python Based Project Development · **Group:** 02 · **Instructor:** Md. Sabbir Al Ahsan

A tool that checks a news **headline** and its **image** together and gives a verdict: *Likely Real* or *Likely Fake*, with a confidence value.

- **Text check:** BERT, fine-tuned to spot fake headlines. It is compared with a simple TF-IDF + Logistic Regression baseline.
- **Image check:** CLIP, used as-is without training. It scores how well the image matches the headline.
- **Final verdict:** the two scores are combined, and the result is shown in a Streamlit web app.

## Repository structure

```
fake-news/
├── app.py                      ← Streamlit web app (entry point for Streamlit Cloud)
├── fakenews/                   ← model code used by the app
│   ├── config.py               ← settings: labels, max length, where to load the model from
│   ├── preprocessing.py        ← clean_text(), the same cleaning as in training
│   ├── text_model.py           ← BERT headline classifier (Phase 1)
│   ├── image_model.py          ← CLIP image check (Phase 2, placeholder)
│   └── fusion.py               ← combining the scores (Phase 2, placeholder)
├── notebooks/
│   └── Phase1_Fake_News_Colab.ipynb   ← training on Google Colab
├── models/                     ← trained models for local runs (not in Git)
├── tests/                      ← automated checks (pytest)
├── docs/                       ← proposal, plain-language plan, course guidelines
├── .streamlit/config.toml      ← app theme and upload limit
├── requirements.txt            ← packages the app needs (used by Streamlit Cloud)
├── requirements-dev.txt        ← plus test tools
└── .gitignore
```

**How it fits together:** training happens in Colab, and the results are saved to Google Drive. The app loads the trained model either from `models/` (on your own computer) or from Hugging Face (on Streamlit Cloud).

## Timeline

| Phase | Deadline | Scope | Status |
|---|---|---|---|
| Phase 1 (50%) + viva | 19 Nov 2026 | Data, TF-IDF baseline, BERT text classifier | Notebook and text-only app ready |
| Phase 2 (50%) + viva | 24 Dec 2026 | CLIP image check, combining the scores, full Streamlit app | To do |
| Final report | 26 Dec 2026 | `FinalReport_Group-02_Title.pdf` | To do |

## Phase 1: how to run

1. Open https://colab.research.google.com, then **File → Upload notebook** and choose `notebooks/Phase1_Fake_News_Colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Dataset: automatic.** On the first run, the notebook downloads `multimodal_test_public.tsv` (about 15 MB, 59k posts) from the official [Fakeddit Drive folder](https://drive.google.com/drive/folders/1jU7qgDqU1je9Y0PMKJ_f31yXRo5uWGFm) into `MyDrive/fake-news/data/`. Later runs reuse that copy.
   - If Google Drive refuses the download, which happens sometimes when many people download at once: wait a bit and run again. Or download the file by hand from the folder's `multimodal_only_samples` subfolder and upload it to `MyDrive/fake-news/data/`.
4. **Quick check first:** set `QUICK_TEST = True` in the Settings cell, then **Runtime → Run all**. It takes about 5 minutes.
5. **Real run:** set `QUICK_TEST = False` and **Run all** again. It takes about 15–25 minutes, mostly BERT training.

When Colab asks for permission to access Google Drive, allow it. If Colab disconnects, just run all again: the saved split is loaded from Drive, so the test set never changes.

### What Phase 1 does

1. **Loads Fakeddit** and sets our labels: `label = 1` means fake, `0` means real. Which raw value means "real" is worked out from the data, so the labels can't be flipped by mistake.
2. **Cleans the headlines:** lowercase, remove URLs and special characters, drop duplicates and very short titles.
3. **Takes a balanced sample:** 5,000 real and 5,000 fake.
4. **Splits the data:** 70% train, 15% validation, 15% test, keeping the same real/fake mix in each part. The split is saved and reused in Phase 2.
5. **Trains the baseline:** TF-IDF + Logistic Regression.
6. **Fine-tunes BERT** (`bert-base-uncased`): 3 epochs, max length 128. After each epoch, the best model so far (by validation F1) is saved to Drive.
7. **Tests both models on the test set:** Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices and ROC curves.

Images are **not** used in Phase 1. Each post's `image_url` is kept in the split files, and Phase 2 downloads the images.

### Outputs (in Google Drive)

```
MyDrive/fake-news/
├── data/multimodal_test_public.tsv      ← downloaded automatically on the first run
└── phase1/
    ├── splits/train.csv, val.csv, test.csv
    ├── models/
    │   ├── bert_text_classifier/        ← fine-tuned BERT
    │   └── tfidf_logreg.joblib          ← baseline
    ├── figures/eda_overview.png, test_results.png
    ├── phase1_test_results.csv          ← comparison table
    ├── val_predictions.csv, test_predictions.csv   ← reused in Phase 2
    ├── bert_training_history.csv
    └── phase1_summary.json
```

A `QUICK_TEST` run saves to `fake-news/quick_test_run/` instead, so it never overwrites the real results.

## Run the app on your computer

1. Download `MyDrive/fake-news/phase1/models/bert_text_classifier/` from Google Drive into `models/`.
2. Run:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py          # opens http://localhost:8501
pytest                        # optional: run the checks
```

In Phase 1, the app checks the headline only. The image upload is already there, and the image check is added in Phase 2.

## Deploy to Streamlit Cloud (free)

The trained model (about 440 MB) is too big for GitHub, so the app downloads it from Hugging Face instead.

1. **Upload the model to Hugging Face:** run section 14 of the Phase 1 notebook with `PUSH_TO_HF = True`.
2. **Push this repo to GitHub.** The `.gitignore` already keeps models and data out.
3. **Create the app:** at https://share.streamlit.io choose **Create app**, pick the repo and branch, and set the main file to `app.py`.
4. **Set the secret:** under **Advanced settings → Secrets**, add:
   ```toml
   BERT_MODEL = "<your-hf-username>/fake-news-bert"
   ```
5. **Deploy.** The first load takes a minute or two while the model downloads.

Free Streamlit Cloud apps have limited memory. BERT alone fits. In Phase 2, BERT + CLIP together may be tight. If the app crashes for lack of memory, switch to `distilbert-base-uncased`: retrain by changing `MODEL_NAME` in the notebook.

## Phase 2: plan

1. **Download the images.** Download the images for the saved split's posts and resize them to 224×224. Posts whose image link is dead are left out.
2. **CLIP (ViT-B/32), no training.** Compute the image and text embeddings and their cosine similarity.
3. **Combine the scores.** Fit a Logistic Regression on `[BERT score, CLIP similarity]` using the validation set only.
   - **Backup if the gain is small:** add the frozen CLIP embeddings as extra features.
4. **Compare three methods:** text only, CLIP only, and both combined, all on the same test posts.
5. **Finish the Streamlit app.** Fill in `fakenews/image_model.py` and `fakenews/fusion.py`, and show the image-match score in `app.py`. The app already has the image upload.

BERT does not need retraining in Phase 2. Its scores for each post are already saved in `val_predictions.csv` and `test_predictions.csv`.

## Credits

- **Dataset:** Nakamura, K., Levy, S., & Wang, W. Y. (2020). *r/Fakeddit: A New Multimodal Benchmark Dataset for Fine-grained Fake News Detection.* LREC. https://github.com/entitize/Fakeddit
- **BERT:** Devlin et al. (2019), via Hugging Face Transformers (`bert-base-uncased`).
- **CLIP:** Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision.*
- **Libraries:** PyTorch, Hugging Face Transformers, scikit-learn, pandas, NumPy, Matplotlib, Streamlit.
