# Multimodal Fake News Detection (BERT + CLIP)

**Course:** CSE466 – Python Based Project Development · **Group:** 02 · **Instructor:** Md. Sabbir Al Ahsan

A tool that checks a news **headline** and its **image** together and gives a verdict: *Likely Real* or *Likely Fake*, with a confidence value.

- **Text check:** BERT, fine-tuned to spot fake headlines. It is compared with a simple TF-IDF + Logistic Regression baseline.
- **Image check:** CLIP, used as-is without training. It scores how well the image matches the headline.
- **Final verdict:** the text and image scores are combined by a small Logistic Regression, and the result is shown in a Streamlit web app.

## Repository structure

```
fake-news/
├── app.py                      ← Streamlit web app (entry point for Streamlit Cloud)
├── fakenews/                   ← model code used by the app
│   ├── config.py               ← settings: labels, max length, where to load the models from
│   ├── preprocessing.py        ← clean_text(), the same cleaning as in training
│   ├── text_model.py           ← BERT headline classifier (Phase 1)
│   ├── image_model.py          ← CLIP image check: image and headline embeddings, similarity (Phase 2)
│   ├── fusion.py               ← combining the scores, using the weights in fusion.json (Phase 2)
│   └── pipeline.py             ← the whole check for one post, and its plain-language explanation
├── notebooks/
│   ├── Fake_News_Colab.ipynb          ← both phases in one notebook: steps 1–12 are Phase 1, steps 13–26 are Phase 2
│   ├── Phase1_Fake_News_Colab.ipynb   ← Phase 1 on Google Colab: data, baseline, BERT
│   └── Phase2_Fake_News_Colab.ipynb   ← Phase 2 on Google Colab: images, CLIP, fusion, upload to Hugging Face
├── models/                     ← trained models for local runs (not in Git)
├── tests/                      ← automated checks (pytest)
├── docs/                       ← proposal, plain-language plan, course guidelines
├── NEXT_STEPS.md               ← what is left to do by hand (run Phase 2, upload, deploy)
├── .streamlit/config.toml      ← app theme and upload limit
├── requirements.txt            ← packages the app needs (used by Streamlit Cloud)
├── requirements-dev.txt        ← plus test tools
└── .gitignore
```

**How it fits together:** the notebooks run in Colab and save their results to Google Drive. Phase 2 ends by uploading two things to Hugging Face: the fine-tuned BERT model and `fusion.json`, a small file with the weights that combine the scores. The app loads them either from `models/` (on your own computer) or from Hugging Face (on Streamlit Cloud). CLIP is not trained, so the app downloads the original CLIP from Hugging Face by itself.

## Timeline

| Phase | Deadline | Scope | Status |
|---|---|---|---|
| Phase 1 (50%) + viva | 19 Nov 2026 | Data, TF-IDF baseline, BERT text classifier | Notebook and text-only app ready |
| Phase 2 (50%) + viva | 24 Dec 2026 | CLIP image check, combining the scores, full Streamlit app | Notebook and full app ready. Still to do by hand: see [NEXT_STEPS.md](NEXT_STEPS.md) |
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

## Phase 2: how to run

Phase 1 must have been run first, with the same Google account, because Phase 2 reads its results from Google Drive.

1. Open https://colab.research.google.com, then **File → Upload notebook** and choose `notebooks/Phase2_Fake_News_Colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all.** It takes about 10–20 minutes, mostly downloading images. `QUICK_TEST` must have the same value as in your Phase 1 run (`False` for the real results).

If Colab disconnects, run all again: the downloaded images and the CLIP results are saved to Drive and reused.

### What Phase 2 does

1. **Loads the Phase 1 results:** the same train / validation / test posts, and BERT's score for every validation and test post. BERT is not trained again.
2. **Downloads the images** and shrinks them to 224×224, the way CLIP expects. Posts whose image link is dead are left out, and all methods are compared on the posts that remain.
3. **Runs CLIP (ViT-B/32) without training.** It turns every image and headline into an embedding and measures their cosine similarity: how well the image matches the headline.
4. **Tests CLIP on its own,** in two ways: the similarity number alone, and a small Logistic Regression that reads CLIP's embeddings of the image and headline. The second is the backup from the project plan.
5. **Combines the scores (fusion).** A Logistic Regression is fitted on the **validation set only**:
   - **Fusion A:** BERT score + CLIP similarity.
   - **Fusion B:** BERT score + CLIP similarity + the CLIP embedding classifier's score.

   The one used in the app is chosen by 5-fold cross-validation on the validation set. The simpler Fusion A is kept unless Fusion B is clearly better. The notebook prints which one was chosen and why.
6. **Tests everything once on the test set:** text only, CLIP only and both combined, on the same posts, with Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices and ROC curves.
7. **Saves `fusion.json`** for the app, and checks that the saved file gives exactly the same answers as the fitted model.
8. **(Optional) Uploads** the BERT model and `fusion.json` to Hugging Face.

### Outputs (in Google Drive)

```
MyDrive/fake-news/phase2/
├── fusion.json                      ← the fusion weights the app needs
├── phase2_test_results.csv          ← comparison table for the report
├── phase2_test_predictions.csv      ← every method's score for every test post
├── figures/clip_similarity_hist.png, clip_examples.png, phase2_test_results.png
├── image_status.csv                 ← which image links worked
├── images_224.zip                   ← the downloaded images (reused on the next run)
├── clip_embeddings.npz              ← CLIP's embeddings (reused on the next run)
└── phase2_summary.json
```

A `QUICK_TEST` run reads from and saves to `fake-news/quick_test_run/` instead.

## Run the app on your computer

1. Download from Google Drive into `models/` (details in [models/README.md](models/README.md)):
   - the folder `MyDrive/fake-news/phase1/models/bert_text_classifier/`
   - the file `MyDrive/fake-news/phase2/fusion.json`
2. Run:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py          # opens http://localhost:8501
pytest                        # optional: run the checks
```

The app shows three things: the text score (BERT), the image-headline match score (CLIP) and the final verdict with its confidence, followed by a short explanation in plain sentences.

- **Headline only:** the verdict comes from BERT alone.
- **Headline and image:** CLIP measures how well they match, and `fusion.json` combines the scores. The first image check downloads CLIP (about 600 MB), so it takes a minute.
- **No `fusion.json` yet:** the app still runs. It shows the match score, but the verdict uses the headline only.

`pytest` runs without any trained model. The tests that need BERT, `fusion.json` or CLIP are skipped until those are available.

## Deploy to Streamlit Cloud (free)

The trained model (about 440 MB) is too big for Git, so the app downloads it from Hugging Face instead. [NEXT_STEPS.md](NEXT_STEPS.md) has the same steps in more detail.

1. **Upload the models to Hugging Face:** run section 15 of the Phase 2 notebook with `PUSH_TO_HF = True`. It uploads the BERT model and `fusion.json` from Google Drive to one model page, and prints the name to use in step 4.
2. **Put this repo on GitHub.** Streamlit Cloud reads the code from GitHub. The `.gitignore` already keeps models and data out.
3. **Create the app:** at https://share.streamlit.io choose **Create app**, pick the repo and branch, and set the file path to `app.py`.
4. **Set the secret:** under **Advanced settings → Secrets**, add:
   ```toml
   BERT_MODEL = "<your-hf-username>/fake-news-bert"
   ```
5. **Deploy.** The first load takes a minute or two while the models download.

Free Streamlit Cloud apps have limited memory (about 2.7 GB at most). BERT and CLIP together need roughly half of that. If the app still stops with "This app has gone over its resource limits", reboot it from **Manage app**. If it keeps happening, switch to the smaller `distilbert-base-uncased`: change `MODEL_NAME` in the Phase 1 notebook and run both notebooks again.

## Credits

- **Dataset:** Nakamura, K., Levy, S., & Wang, W. Y. (2020). *r/Fakeddit: A New Multimodal Benchmark Dataset for Fine-grained Fake News Detection.* LREC. https://github.com/entitize/Fakeddit
- **BERT:** Devlin et al. (2019), via Hugging Face Transformers (`bert-base-uncased`).
- **CLIP:** Radford et al. (2021), *Learning Transferable Visual Models From Natural Language Supervision.*
- **Libraries:** PyTorch, Hugging Face Transformers and Hub, scikit-learn, pandas, NumPy, Matplotlib, Pillow, Requests, tqdm, gdown, joblib, Streamlit.
- **Pretrained models:** `bert-base-uncased` and `openai/clip-vit-base-patch32`, both downloaded from Hugging Face.
