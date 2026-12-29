# Deployment Guide — CineSentiment AI

## 1. Verify locally
```bash
python -m pip install -r requirements.txt
python -m scripts.verify_project
python -m pytest tests/ -v
streamlit run app.py
```
Test a positive and a negative review, Compare Models, and every view.

## 2. Publish to GitHub
1. Create a repository named exactly `CSC342-Project-15511-MovieReviewSentimentAnalysis`.
2. Upload the **contents** of this folder so `app.py` is at the repository root
   (not inside an extra subfolder). Do not upload `.venv/`, `dataset/cache/`,
   secrets or API keys — `.gitignore` already excludes them.
3. Confirm `models/simple_rnn.keras`, `models/lstm.keras`,
   `models/vocabulary.json`, `results/metrics.json` and `requirements.txt`
   are present in the repository.

## 3. Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io/ and sign in with GitHub.
2. New app → select the repository and branch → main file `app.py`.
3. In Advanced settings choose **Python 3.12** (TensorFlow 2.16.1 will not
   install on Python 3.13+).
4. Deploy, watch the logs, then test classification on the public URL:
   positive sample, negative sample, Compare Models, NLP Pipeline,
   Performance view.
5. Paste the public URL into README.md, Project_Report.pdf Sections 16–17
   (regenerate with `python -m scripts.generate_report` after editing), and
   capture screenshots into `screenshots/`.
6. Keep the app accessible during evaluation on 30 December 2026.
