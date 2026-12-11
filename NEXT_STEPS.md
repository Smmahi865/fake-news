# Next steps: what you need to do by hand

The Phase 2 code is finished: the Colab notebook, the full Streamlit app and the tests. What is left needs **your accounts** (Google, Hugging Face, GitHub, Streamlit), so it could not be done for you.

Do the steps in order. Steps 1 to 5 take about one hour in total.

| # | Step | Where | Time |
|---|---|---|---|
| 1 | Run the Phase 2 notebook | Google Colab | 10–20 min |
| 2 | Upload the models to Hugging Face | Google Colab | 5 min |
| 3 | Try the app on your computer (optional) | your computer | 10 min |
| 4 | Put the code on GitHub | terminal | 10 min |
| 5 | Deploy the app on Streamlit Cloud | browser | 10 min |
| 6 | Viva and final report | | due 24 and 26 Dec 2026 |

---

## 1. Run the Phase 2 notebook in Colab

Use the **same Google account** as Phase 1. The notebook reads `MyDrive/fake-news/phase1/` from that Drive.

1. Open https://colab.research.google.com, then **File → Upload notebook** and choose `notebooks/Phase2_Fake_News_Colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save**.
3. Leave `QUICK_TEST = False` (the same value as in your real Phase 1 run).
4. **Runtime → Run all**. Allow access to Google Drive when asked.

**It worked if** you see these near the end:

- a results table with six rows (TF-IDF, BERT, two CLIP rows, Fusion A, Fusion B)
- `Chosen for the app: ...` and the line `Compared with BERT alone: ...`
- `Check passed: fusion.json gives the same answers as the fitted model ...`

and the file `MyDrive/fake-news/phase2/fusion.json` exists in your Drive.

**Write down for the report:** how many posts still had an image, which fusion was chosen and the reason the notebook prints, and the results table.

If it stops with *"Too few posts with an image"* or prints *"many network errors"*, run the download cell again. Images that were already downloaded are kept.

## 2. Upload the models to Hugging Face

The text model is still only in your Google Drive. Section 15 of the Phase 2 notebook uploads it, together with `fusion.json`, to one Hugging Face model page. Do this in the same Colab session as step 1.

1. Make a free account at https://huggingface.co.
2. Create a token: **Settings → Access Tokens → Create new token**, type **Write**. Copy it.
3. In Colab, click the **key icon** in the left bar, add a secret named `HF_TOKEN`, paste the token as its value, and switch on **Notebook access**.
   (If you skip this, the cell asks you to paste the token. It stays hidden while you type.)
4. In section 15, set `PUSH_TO_HF = True` and run **that cell only**.
5. The cell prints a line like this. **Copy it; you need it in step 5:**
   ```toml
   BERT_MODEL = "your-name/fake-news-bert"
   ```
6. Open the printed `https://huggingface.co/...` link and check that the page lists `model.safetensors`, `config.json`, the tokenizer files and `fusion.json`.

**Keep the token secret.** Do not type it into a notebook cell, a file in this repo, or a chat. If it is ever shown to someone else, delete it on the Hugging Face tokens page and create a new one.

## 3. Try the app on your computer (optional, good before the demo)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Then either download the models from Drive into `models/` (see `models/README.md`), or use the Hugging Face page from step 2:

```bash
BERT_MODEL="your-name/fake-news-bert" streamlit run app.py     # opens http://localhost:8501
```

Check a headline alone, then a headline with an image. The first image check downloads CLIP (about 600 MB), so it takes a minute.

`pytest` runs the automated checks. With the models available, all tests should pass with none skipped.

## 4. Put the code on GitHub

**a) Merge the Phase 2 work on GitLab.** It is already committed and pushed to GitLab on the branch `phase2`. It is not on `main` yet.

1. On GitLab, open the project, then **Merge requests**, and open the Phase 2 one.
   (If none is listed, open **Code → Branches** and press **Create merge request** next to `phase2`.)
2. Read it through and press **Merge**.

The four `docs/*.html` files (teaching material) are not in Git. To add them, run `git add docs/*.html`, then commit and push.

**b) Copy the repo to GitHub.** Your repo is on GitLab, but Streamlit Cloud's instructions only cover deploying from GitHub.

1. On https://github.com, create a new **empty** repository named `fake-news` (no README, no .gitignore).
2. Run:
   ```bash
   git checkout main && git pull
   git remote add github https://github.com/<your-github-username>/fake-news.git
   git push github main
   ```

After later changes, run `git push github main` again so Streamlit gets them.

## 5. Deploy the app on Streamlit Cloud

1. Go to https://share.streamlit.io and sign in with the GitHub account from step 4.
2. Click **Create app**, then **Yup, I have an app**.
3. Fill in: repository `<your-github-username>/fake-news`, branch `main`, file path `app.py`.
4. Click **Advanced settings**. Choose Python **3.12**. In **Secrets**, paste the line from step 2:
   ```toml
   BERT_MODEL = "your-name/fake-news-bert"
   ```
5. Save and deploy. The first start takes several minutes while the packages are installed.
6. Test the live app: one headline alone, then one headline with an image.
7. Put the app's link in the README, and change the Phase 2 status in the README timeline.

**Before the demo and viva (24 Dec):**

- A free app goes to sleep after 12 hours without visitors. Open it 15 minutes before the demo and press **Yes, get this app back up!**
- Then run one check **with an image**, so both models are already loaded when you present.

**If it shows "This app has gone over its resource limits":** open **Manage app** (bottom right) and reboot it. If it keeps happening, the README (section "Deploy to Streamlit Cloud") describes the smaller-model fallback.

## 6. Viva and final report

Not done yet, because they need the real results from step 1:

- **Final report**, due **26 Dec 2026**, file name `FinalReport_Group-02_Title.pdf`, using the template from Google Classroom.
- **Viva and live demo**, **24 Dec 2026**.

Where the material is, after step 1 (all in `MyDrive/fake-news/phase2/`):

| For the report | File |
|---|---|
| Comparison table: text only, CLIP only, combined | `phase2_test_results.csv` |
| Confusion matrices and ROC curves | `figures/phase2_test_results.png` |
| CLIP similarity for real and fake posts | `figures/clip_similarity_hist.png` |
| Example images with best and worst match | `figures/clip_examples.png` |
| How many image links were dead | `image_status.csv` |
| All settings and numbers in one place | `phase2_summary.json` |

Say these things openly in the report and viva (the proposal promised it, and the plan says "we will say honestly which version we used and why"):

1. **Which fusion the app uses and why.** The notebook prints the reason. If it is Fusion B, then CLIP itself is still not trained, but a small classifier on top of CLIP's embeddings *was* trained on the training posts. So "CLIP zero-shot" describes the similarity score, not all of Fusion B.
2. **Phase 2 numbers use only the posts whose image could still be downloaded.** That is why the text-only row can differ a little from the Phase 1 table, and why the total is below 10,000.
3. **Only Fakeddit was used.** The proposal also named FakeNewsNet as a possible source.
4. **In Fakeddit, "fake" also covers satire and edited photos,** so the image-match score works differently from the "real photo, false headline" case in the proposal. Look at the histogram to see which way it goes in your data.

The course guidelines say to cite all sources, including code. The README credits the dataset, models and libraries. Check with your instructor whether help from AI tools must be mentioned too.

---

## Requirements check: proposal and plan against what is built

| Requirement (source) | Status | Where |
|---|---|---|
| Text classifier with BERT, compared with a TF-IDF baseline (proposal O1) | Done in Phase 1 | Phase 1 notebook |
| Balanced Fakeddit subset, 70/15/15 stratified split (proposal 3, 6) | Done in Phase 1 | Phase 1 notebook |
| Remove posts with broken image links; resize to 224×224; normalise with the CLIP preprocessor (proposal 3) | Built. Checked to give the same pixels as CLIP's own preprocessor | Phase 2 notebook section 5; `fakenews/image_model.py` |
| CLIP ViT-B/32, no training, cosine similarity of image and headline (proposal 4, O2) | Built | Phase 2 notebook section 6; `fakenews/image_model.py` |
| Fusion by a small Logistic Regression, tuned on the validation set only (proposal 4, 6) | Built | Phase 2 notebook section 10; `fakenews/fusion.py` |
| Backup if the similarity alone is weak: also use CLIP's embeddings (plan 7) | Built as Fusion B. Chosen on the validation set, reason printed | Phase 2 notebook sections 9–10 |
| Compare text only, CLIP only and fused; Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix (proposal 6) | Built | Phase 2 notebook section 11 |
| Test set used once, never for tuning (proposal 6) | Built. Every choice is made on train or validation | Phase 2 notebook |
| Show an improvement over text only (proposal O2) | **Open until you run step 1.** The notebook prints the difference | Phase 2 notebook section 11 |
| Streamlit app: headline, image upload, text score, image-match score, verdict with confidence (proposal 1, plan 7) | Built and tested locally | `app.py` |
| Clear, explainable output (proposal O3) | Built: "Why this result" in plain sentences, plus "How it works" | `app.py`, `fakenews/pipeline.py` |
| Deployed interactive demo (proposal O3) | **Open:** steps 2, 4 and 5 | |
| Final report (guidelines) | **Open:** step 6 | |
| Credit all sources (guidelines) | Done in README, app footer and the Hugging Face model page | |

Differences from the documents, none of which block the demo:

- **Fewer than 10,000 posts in Phase 2.** The plan said extra posts would be downloaded to cover dead image links. Phase 1 fixed the 10,000 posts before any image was checked, so the dead ones are simply left out. In a trial on 1,200 posts, about 92% of the links still worked.
- **FakeNewsNet, LIAR and ISOT are not used,** and there is no SVM baseline. The proposal listed them as possible or optional.

## What was already checked

- Both notebooks were run from start to finish on a computer, on a 1,200-post sample with real Fakeddit images and a small locally trained BERT. Every cell ran, a second run reused the saved images and gave identical results, and the `fusion.json` check passed. **Those numbers are from a trial, not your project results.**
- The app was run in a real browser with that trial model: headline only, headline with image, the explanation, and phone width.
- The automated tests pass: all 56 with the trial models. On a fresh copy without any model, 48 pass and 8 are skipped.
- The package list installs for Streamlit Cloud's Linux servers with the small CPU-only PyTorch.

Not checked, because it needs your accounts: the real Colab run on your Drive, the Hugging Face upload cell, and the Streamlit Cloud deployment.
