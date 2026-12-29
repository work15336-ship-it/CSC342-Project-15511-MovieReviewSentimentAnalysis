# 🎬 CineSentiment AI — Movie Review Sentiment Analysis (TXT-01)

**Student:** Imad Ali Shah · **Registration:** 15511
**Course:** CSC-342(L): Artificial Neural Networks and Deep Learning
**University:** City University of Science and Information Technology, Peshawar
**Department / Program:** Computer Science / BS Artificial Intelligence
**Instructor:** Muhammad Salman · **Presentation:** Wednesday, 30 December 2026

## Description
CineSentiment AI classifies an English movie review as **Positive** or **Negative**
with recurrent neural networks trained from scratch on the Stanford IMDb Large
Movie Review Dataset. Two configurations — **Simple RNN** and **LSTM** — are
trained under identical conditions and compared fairly. The deployment model
(**LSTM**, selected on validation macro F1 = 0.8557)
reached **85.07% accuracy** and macro F1
**0.8507** on the untouched official 25,000-review
IMDb test set. No keyword rules, external LLMs or pretrained sentiment models are used.

## Problem statement
Reading thousands of audience reviews by hand is slow. This system predicts
sentiment (Negative = 0, Positive = 1) plus a confidence score from raw review
text alone, so feedback can be summarized quickly. It does not judge a film's
objective quality, recommend movies, or predict star ratings, and it has no
neutral class because the dataset contains only polarized reviews.

## Main features
- Live classifier with sample reviews, TXT upload, model selector, clear button
- Side-by-side Simple RNN vs LSTM comparison on the same review
- Word-occlusion explanation (real model re-runs, not attention weights)
- Dataset Explorer, NLP Pipeline Explorer (real tokens, IDs, trained embeddings),
  Model Architecture Explorer, Performance & Comparison dashboard, Project Information
- Session history with CSV export; input validation and uncertainty warnings

## Dataset
[Stanford IMDb Large Movie Review Dataset v1.0](https://ai.stanford.edu/~amaas/data/sentiment/)
(Maas et al., 2011): 50,000 labeled reviews (25,000 official train + 25,000 official
test, balanced) plus 50,000 unlabeled reviews (excluded here). Negative = rating
≤ 4/10, Positive = rating ≥ 7/10. Archive SHA-256:
`c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe`.
Review text is the only feature. Exact duplicates and development reviews that
also appear in the official test set were removed
(99 exact duplicates,
0 conflicting,
123 official-test overlaps), then the
development pool was split 70/15/15 stratified (seed 42):
train 17,344, validation 3,717,
internal test 3,717; official test 25,000
kept as an external benchmark. Details: `dataset/dataset_information.txt`,
`results/dataset_statistics.json`.

## Sentiment classes
| ID | Class | Meaning | UI colour |
|---|---|---|---|
| 0 | Negative | Unfavorable opinion of the movie | #B91C1C |
| 1 | Positive | Favorable opinion of the movie | #15803D |

## System architecture
```mermaid
flowchart TD
    A[Stanford IMDb dataset] --> B[Cleaning, de-duplication, 70/15/15 split]
    B --> C[Training-only vocabulary, 256-token sequences]
    C --> D[Simple RNN]
    C --> E[LSTM]
    D --> F[Validation selection, frozen test evaluation]
    E --> F
    F --> G[Saved models, vocabulary, metrics, figures]
    G --> H[Streamlit: CineSentiment AI]
    H --> I[Live classification and comparison]
    G --> J[PDF report and GitHub repository]
```

## Model architectures
Both: token IDs (256) → Embedding (128, mask_zero) → **SimpleRNN/LSTM (64)** →
Dropout (0.3) → Dense (64, ReLU) → Dense (1, sigmoid). Vocabulary 20,000 learned
from the training split only; Adam lr 0.001; binary cross-entropy; batch 128;
max 15 epochs; early stopping + ReduceLROnPlateau. Prediction rule: Positive
iff p > 0.5 (ties Negative). P(Negative) = 1 − p.

## Technologies
Python 3.12 · TensorFlow/Keras · Streamlit · NumPy · Pandas · scikit-learn ·
Matplotlib · Seaborn · Plotly · ReportLab · pytest

## Folder structure
```
CSC342-Project-15511-MovieReviewSentimentAnalysis/
├── app.py                  # Streamlit app (6 views)
├── src/                    # preprocessing, data, architectures, training, inference
├── ui/                     # UI components and view helpers
├── scripts/                # train / evaluate / generate_report / verify_project
├── models/                 # simple_rnn.keras, lstm.keras, vocabulary, metadata
├── results/                # metrics, histories, comparison, figures/
├── dataset/                # dataset information + sample reviews
├── notebooks/              # model_training.ipynb
├── docs/                   # architecture, deployment, viva, presentation guides
├── tests/                  # pytest suite
├── screenshots/            # app screenshots (captured before submission)
├── Project_Report.pdf
├── PROJECT_DETAILS.txt
├── README.md
└── requirements.txt
```

## Installation
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```
Use Python 3.11 or 3.12 (TensorFlow 2.16.1 does not install on Python 3.13+).

## Training and evaluation
```bash
python -m scripts.train --mode smoke --model all   # quick check, separate artifacts
python -m scripts.train --mode full --model all    # full training + evaluation
python -m scripts.evaluate --model all             # re-verify saved models
python -m pytest tests/ -v
python -m scripts.generate_report
python -m scripts.verify_project
```
The first full run downloads the IMDb archive into `dataset/cache/` (git-ignored).

## Run the app
```bash
streamlit run app.py
```

## Actual results
| Metric | Simple RNN | LSTM |
|---|---|---|
| Validation accuracy | 0.8146 | 0.8558 |
| Validation loss | 0.4462 | 0.3636 |
| Validation macro F1 | 0.8145 | 0.8557 |
| Internal test accuracy | 0.8289 | 0.8695 |
| Internal test macro F1 | 0.8288 | 0.8694 |
| Official test accuracy | 0.8164 | 0.8507 |
| Official precision (Positive) | 0.8106 | 0.8431 |
| Official recall (Positive) | 0.8257 | 0.8618 |
| Official F1 (Positive) | 0.8181 | 0.8524 |
| Official macro F1 | 0.8164 | 0.8507 |
| Training time | 107 s | 184 s |
| Parameters | 2,576,577 | 2,613,633 |
| Median inference latency | 65.3 ms | 69.2 ms |

Deployment model: **LSTM** — best validation macro F1
(0.8557); test sets were evaluated once, after
selection. Confusion matrices, training curves and per-class metrics are in
`results/` and in the app's Performance view.

## Screenshots
Captured from the running/deployed app into `screenshots/` before submission.

## Links
- GitHub repository: `CSC342-Project-15511-MovieReviewSentimentAnalysis` — **add the public URL here after publishing**
- Live Streamlit app: **add the public URL here after deployment and testing**

## Limitations
Binary polarized labels only (no neutral class); sarcasm and mixed reviews may
be misclassified; reviews are truncated to the first 256 tokens; English movie
reviews only; the confidence score is a model score, not a calibrated
probability of correctness.

## References
- Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, ACL. https://aclanthology.org/P11-1015/
- Stanford IMDb dataset: https://ai.stanford.edu/~amaas/data/sentiment/
- TensorFlow/Keras and Streamlit documentation.
