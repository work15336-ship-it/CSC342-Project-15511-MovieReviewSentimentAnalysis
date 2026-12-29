# System Architecture — CineSentiment AI (TXT-01)

```mermaid
flowchart TD
    A[Stanford IMDb aclImdb v1.0] --> B[Validate, clean, de-duplicate]
    B --> C[70/15/15 stratified split of official train pool]
    B --> T[Official test 25,000 - untouched benchmark]
    C --> D[Training-only TextVectorization vocabulary 20,000]
    D --> E[256-token padded sequences]
    E --> F[Embedding 128]
    F --> G[Simple RNN 64]
    F --> H[Bidirectional LSTM 64x2 + pooling]
    G --> I[Dropout 0.3, Dense 64 ReLU, Sigmoid]
    H --> I
    I --> J[Validation macro-F1 selection: LSTM]
    J --> K[Frozen internal + official test evaluation]
    K --> L[Streamlit app: classifier, explorers, performance]
```

## Modules
- `src/preprocessing.py` — one shared cleaning/tokenization/encoding path for training and inference.
- `src/data_loader.py` — safe archive download/extraction, de-duplication, leakage-safe splitting.
- `src/architectures.py` — Simple RNN and LSTM builders (identical except recurrent layer).
- `src/trainer.py` — training, early stopping, selection, frozen evaluation, figures, metadata.
- `src/evaluator.py` — accuracy/precision/recall/F1/confusion matrix (p > 0.5 rule).
- `src/inference.py` — validated prediction with warnings; no fake fallback.
- `src/explainability.py` — word-occlusion sensitivity using real model re-runs.
- `app.py` + `ui/` — six-view Streamlit interface reading saved artifacts.

## Design decision: preprocessing outside the saved graph
An in-model TextVectorization string input was tested first, but Keras 3.0.5
(pinned with TensorFlow 2.16.1) cannot reload a saved `.keras` model whose
input dtype is string. The vectorizer therefore learns the vocabulary, the
vocabulary is saved to `models/vocabulary.json`, and the identical encoding
function (verified equivalent to TextVectorization by an automated check in
training) serves both training arrays and live inference. Saved models take
padded token IDs (256) and reload reliably on Streamlit Community Cloud.
