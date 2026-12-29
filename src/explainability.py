"""Word-occlusion sensitivity: remove one word at a time and re-run the
real model. Approximate local sensitivity only - not attention weights and
not proof of the model's internal reasoning."""
import numpy as np

from . import config
from .inference import predict_scores
from .preprocessing import tokenize


def occlusion_importance(model, text, vocab_index, max_words=40):
    tokens = tokenize(text)[:config.SEQUENCE_LENGTH]
    if not tokens:
        return []
    # Analyze the most frequent distinct words first, capped for speed.
    seen, candidates = set(), []
    for tok in tokens:
        if tok not in seen:
            seen.add(tok)
            candidates.append(tok)
        if len(candidates) >= max_words:
            break
    base_text = " ".join(tokens)
    variants = [" ".join(t for t in tokens if t != word) or "movie"
                for word in candidates]
    scores = predict_scores(model, [base_text] + variants, vocab_index)
    base_p = float(scores[0])
    predicted_positive = base_p > 0.5
    base_class_score = base_p if predicted_positive else 1.0 - base_p
    rows = []
    for word, p in zip(candidates, scores[1:]):
        class_score = float(p) if predicted_positive else 1.0 - float(p)
        rows.append({"word": word,
                     "score_change": float(base_class_score - class_score),
                     "positive_score_without": float(p)})
    rows.sort(key=lambda r: r["score_change"], reverse=True)
    return rows
