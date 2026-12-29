"""Centralized real-time inference. No keyword rules, no fake fallback:
if a trained model or the vocabulary is missing, prediction is unavailable.
"""
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import config
from .preprocessing import encode_text
from .validation import validate_review


def load_vocabulary(models_dir=config.MODELS_DIR):
    path = Path(models_dir) / "vocabulary.json"
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary not found: {path}. Train the models first.")
    vocab = json.loads(path.read_text(encoding="utf-8"))["vocabulary"]
    return vocab, {w: i for i, w in enumerate(vocab)}


def load_model(kind, models_dir=config.MODELS_DIR):
    path = Path(models_dir) / config.MODEL_FILES[kind]
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path}. "
                                "Run: python -m scripts.train --mode full --model all")
    return tf.keras.models.load_model(path)


def predict_scores(model, texts, vocab_index):
    from .preprocessing import encode_texts
    arr = encode_texts(list(texts), vocab_index, config.SEQUENCE_LENGTH)
    return model.predict(arr, batch_size=256, verbose=0).ravel().astype(float)


def predict_one(model, text, vocab_index, model_kind, model_version="final"):
    errors, warnings = validate_review(text)
    if errors:
        raise ValueError(" ".join(errors))
    ids, tokens, oov, truncated = encode_text(text, vocab_index, config.SEQUENCE_LENGTH)
    start = time.perf_counter()
    p = float(model.predict(np.array([ids], dtype="int32"), verbose=0).ravel()[0])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if not np.isfinite(p) or not (0.0 <= p <= 1.0):
        raise RuntimeError("Model returned an invalid score.")
    class_index = 1 if p > config.THRESHOLD else 0
    confidence = p if class_index == 1 else 1.0 - p
    if truncated:
        warnings.append(f"Review truncated to the first {config.SEQUENCE_LENGTH} tokens "
                        f"({len(tokens)} tokens entered).")
    if tokens and oov / max(len(tokens[:config.SEQUENCE_LENGTH]), 1) > 0.4:
        warnings.append("Many words were not in the training vocabulary; "
                        "the model is trained on English movie reviews.")
    if confidence < config.LOW_CONFIDENCE_WARNING:
        warnings.append("Low-confidence score (heuristic warning below "
                        f"{config.LOW_CONFIDENCE_WARNING:.0%}): the review may be mixed, "
                        "sarcastic or unlike the polarized training reviews.")
    return {
        "predicted_class": config.LABEL_NAMES[class_index],
        "class_index": class_index,
        "confidence": float(confidence),
        "positive_score": float(p),
        "negative_score": float(1.0 - p),
        "class_probabilities": [float(1.0 - p), float(p)],
        "selected_model": config.MODEL_LABELS[model_kind],
        "model_kind": model_kind,
        "model_version": model_version,
        "inference_time_ms": float(elapsed_ms),
        "word_count": len(tokens),
        "token_count": min(len(tokens), config.SEQUENCE_LENGTH),
        "oov_count": int(oov),
        "truncation_status": "truncated" if truncated else "full",
        "warnings": warnings,
    }
