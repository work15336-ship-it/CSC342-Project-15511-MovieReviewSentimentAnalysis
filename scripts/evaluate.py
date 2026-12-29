"""Re-evaluate the saved frozen models on internal + official test sets.
Usage: python -m scripts.evaluate --model all
This never retrains or tunes; it only verifies the saved artifacts.
Requires the dataset cache (downloaded automatically on first use).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.data_loader import prepare_splits  # noqa: E402
from src.evaluator import compute_metrics  # noqa: E402
from src.inference import load_model, load_vocabulary, predict_scores  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "simple_rnn", "lstm"], default="all")
    args = parser.parse_args()
    kinds = ("simple_rnn", "lstm") if args.model == "all" else (args.model,)
    _, vocab_index = load_vocabulary()
    data = prepare_splits()
    out = {}
    for kind in kinds:
        model = load_model(kind)
        out[kind] = {}
        for partition in ("validation", "internal_test", "official_test"):
            texts = [r["text"] for r in data[partition]]
            y = np.array([r["label"] for r in data[partition]])
            p = predict_scores(model, texts, vocab_index)
            m = compute_metrics(y, p)
            out[kind][partition] = m
            print(f"{config.MODEL_LABELS[kind]} {partition}: n={m['n']} "
                  f"acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
                  f"CM={m['confusion_matrix']}")
    path = config.RESULTS_DIR / "evaluation_check.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", path)
