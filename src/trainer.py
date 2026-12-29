"""Full training + frozen evaluation pipeline.

Order of operations (leakage control):
1. Split development pool 70/15/15 (official test untouched).
2. Adapt vocabulary on the training split only.
3. Train Simple RNN and LSTM with identical conditions.
4. Select the deployment model on validation macro F1 (val loss tie-break).
5. Only then evaluate both frozen models on internal + official test sets.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from . import config, data_analysis, visualization as viz
from .architectures import architecture_summary, build_model, save_inference_model
from .data_loader import prepare_splits
from .evaluator import compute_metrics
from .preprocessing import build_vectorizer, encode_texts, tokenize


class _EpochLogger(tf.keras.callbacks.Callback):
    def __init__(self):
        self.learning_rates, self.epoch_seconds = [], []
        self._start = None

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_seconds.append(time.perf_counter() - self._start)
        lr = self.model.optimizer.learning_rate
        self.learning_rates.append(float(lr.numpy() if hasattr(lr, "numpy") else lr))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _latency_ms(model, sample_ids, repeats=20):
    model.predict(sample_ids[:1], verbose=0)  # warm-up, not timed
    times = []
    for i in range(repeats):
        start = time.perf_counter()
        model.predict(sample_ids[i:i + 1], verbose=0)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def run(mode="full", kinds=("simple_rnn", "lstm")):
    smoke = mode == "smoke"
    models_dir = config.MODELS_DIR / "smoke" if smoke else config.MODELS_DIR
    results_dir = config.RESULTS_DIR / "smoke" if smoke else config.RESULTS_DIR
    figures_dir = results_dir / "figures"
    for d in (models_dir, results_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("Loading Stanford IMDb and preparing leakage-safe splits ...", flush=True)
    data = prepare_splits()
    stats = data["stats"]
    print(json.dumps(stats, indent=2), flush=True)
    if smoke:
        limits = {"train": 3000, "validation": 600, "internal_test": 600,
                  "official_test": 1000}
        for key, limit in limits.items():
            rng = np.random.RandomState(config.SEED)
            idx = rng.permutation(len(data[key]))[:limit]
            data[key] = [data[key][i] for i in sorted(idx)]

    train_texts = [r["text"] for r in data["train"]]
    print("Adapting vocabulary on training split only ...", flush=True)
    vectorizer = build_vectorizer(config.MAX_TOKENS, config.SEQUENCE_LENGTH)
    vectorizer.adapt(train_texts)
    vocab = vectorizer.get_vocabulary()
    vocab_index = {w: i for i, w in enumerate(vocab)}
    print(f"Vocabulary size: {len(vocab)}", flush=True)
    # Equivalence check: python encoding == TextVectorization encoding.
    probe = train_texts[:5] + ["I didn't like it!<br />Awful, boring film.",
                               "Tom &amp; Jerry was not great &quot;at all&quot;."]
    vec_ids = vectorizer(tf.constant(probe)).numpy()
    py_ids = encode_texts(probe, vocab_index, config.SEQUENCE_LENGTH)
    assert np.array_equal(vec_ids, py_ids), "Encoding mismatch vs TextVectorization"
    print("Encoding equivalence with TextVectorization: OK", flush=True)

    encoded, labels = {}, {}
    for key in ("train", "validation", "internal_test", "official_test"):
        encoded[key] = encode_texts([r["text"] for r in data[key]], vocab_index,
                                    config.SEQUENCE_LENGTH)
        labels[key] = np.array([r["label"] for r in data[key]], dtype="float32")

    # Dataset statistics (training pool for length/vocab findings).
    if not smoke:
        ds_stats = {
            "source_url": config.DATASET_URL,
            "archive_url": config.DATASET_ARCHIVE_URL,
            "archive_sha256": config.DATASET_ARCHIVE_SHA256,
            "original": {"labeled_reviews": 50000, "official_train": 25000,
                         "official_test": 25000, "positive": 25000, "negative": 25000,
                         "unlabeled_excluded": 50000},
            "preparation": stats,
            "training_length": data_analysis.length_stats(data["train"]),
            "vocabulary": data_analysis.vocabulary_stats(data["train"], vocab),
            "top_words_positive": data_analysis.top_words(data["train"], 1),
            "top_words_negative": data_analysis.top_words(data["train"], 0),
            "sequence_length": config.SEQUENCE_LENGTH,
            "max_tokens": config.MAX_TOKENS,
        }
        (results_dir / "dataset_statistics.json").write_text(
            json.dumps(ds_stats, indent=2), encoding="utf-8")
        viz.length_histogram(ds_stats["training_length"]["histogram"],
                             figures_dir / "review_length_distribution.png")
        viz.class_distribution({"negative": 25000, "positive": 25000},
                               figures_dir / "class_distribution.png")
        samples = []
        for label in (1, 0):
            chosen = [r for r in data["train"] if r["label"] == label][:30]
            for r in chosen:
                samples.append({"id": r["id"], "sentiment": config.LABEL_NAMES[label],
                                "word_count": len(tokenize(r["text"])),
                                "preview": " ".join(r["text"].split())[:420]})
        (config.DATASET_DIR / "sample_reviews.json").write_text(
            json.dumps(samples, indent=2), encoding="utf-8")

    (models_dir / "vocabulary.json").write_text(json.dumps(
        {"vocabulary": vocab, "max_tokens": config.MAX_TOKENS,
         "sequence_length": config.SEQUENCE_LENGTH,
         "adapted_on": "training split only"}, indent=2), encoding="utf-8")

    histories, models, durations, checkpoint_epochs = {}, {}, {}, {}
    for kind in kinds:
        label = config.MODEL_LABELS[kind]
        print(f"\n=== Training {label} ===", flush=True)
        tf.keras.utils.set_random_seed(config.SEED)
        model = build_model(kind, len(vocab))
        model.summary()
        logger = _EpochLogger()
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                             restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                 patience=2, min_lr=1e-5, verbose=1),
            logger,
        ]
        start = time.perf_counter()
        history = model.fit(
            encoded["train"], labels["train"],
            validation_data=(encoded["validation"], labels["validation"]),
            batch_size=config.BATCH_SIZE,
            epochs=2 if smoke else config.MAX_EPOCHS,
            callbacks=callbacks, verbose=2)
        durations[kind] = time.perf_counter() - start
        hist = {k: [float(x) for x in v] for k, v in history.history.items()}
        hist["learning_rate"] = logger.learning_rates
        hist["epoch_seconds"] = logger.epoch_seconds
        histories[kind] = hist
        checkpoint_epochs[kind] = int(np.argmin(hist["val_loss"])) + 1
        path = models_dir / config.MODEL_FILES[kind]
        save_inference_model(model, kind, len(vocab), path)
        models[kind] = model
        (results_dir / f"{kind}_history.json").write_text(
            json.dumps(hist, indent=2), encoding="utf-8")
        print(f"{label}: {durations[kind]:.1f}s, best epoch "
              f"{checkpoint_epochs[kind]}, saved {path}", flush=True)

    # Validation-based selection BEFORE any test evaluation.
    val_metrics = {}
    for kind in kinds:
        p = models[kind].predict(encoded["validation"], batch_size=256,
                                 verbose=0).ravel()
        val_metrics[kind] = compute_metrics(labels["validation"], p)
    selected = max(kinds, key=lambda k: (val_metrics[k]["macro_f1"],
                                         -val_metrics[k]["loss"]))
    print(f"\nSelected on validation macro F1: {config.MODEL_LABELS[selected]} "
          f"({val_metrics[selected]['macro_f1']:.4f})", flush=True)

    # Frozen evaluation on internal + official test sets.
    metrics = {"selected_model": selected,
               "selection_rule": "best validation macro F1; validation loss tie-break",
               "threshold": config.THRESHOLD, "models": {}}
    prediction_frames = []
    for kind in kinds:
        entry = {"label": config.MODEL_LABELS[kind],
                 "parameters": int(models[kind].count_params()),
                 "model_file": config.MODEL_FILES[kind],
                 "model_file_bytes": int((models_dir / config.MODEL_FILES[kind]).stat().st_size),
                 "training_seconds": float(durations[kind]),
                 "checkpoint_epoch": checkpoint_epochs[kind],
                 "epochs_run": len(histories[kind]["loss"]),
                 "architecture": architecture_summary(models[kind]),
                 "inference_latency_ms_median_single": _latency_ms(
                     models[kind], encoded["internal_test"]),
                 "validation": val_metrics[kind]}
        for partition in ("internal_test", "official_test"):
            p = models[kind].predict(encoded[partition], batch_size=256,
                                     verbose=0).ravel()
            entry[partition] = compute_metrics(labels[partition], p)
            print(f"{entry['label']} {partition}: acc "
                  f"{entry[partition]['accuracy']:.4f} macroF1 "
                  f"{entry[partition]['macro_f1']:.4f}", flush=True)
            if partition == "internal_test" and not smoke:
                frame = pd.DataFrame({
                    "id": [r["id"] for r in data[partition]],
                    "true_label": labels[partition].astype(int),
                    "positive_score": p,
                    "predicted_label": (p > 0.5).astype(int),
                    "model": kind})
                prediction_frames.append(frame)
                # Bounded error/correct examples for the app + report.
                examples = {"correct": [], "incorrect": []}
                order = np.argsort(-np.abs(p - 0.5))
                for i in order:
                    bucket = "correct" if (p[i] > 0.5) == bool(labels[partition][i]) \
                        else "incorrect"
                    if len(examples[bucket]) < 12:
                        examples[bucket].append({
                            "id": data[partition][i]["id"],
                            "true": config.LABEL_NAMES[int(labels[partition][i])],
                            "predicted": config.LABEL_NAMES[int(p[i] > 0.5)],
                            "positive_score": float(p[i]),
                            "preview": " ".join(data[partition][i]["text"].split())[:320]})
                entry["examples_internal_test"] = examples
        metrics["models"][kind] = entry

    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                              encoding="utf-8")
    if prediction_frames:
        pd.concat(prediction_frames).to_csv(results_dir / "predictions.csv", index=False)

    rows = []
    for kind in kinds:
        e = metrics["models"][kind]
        rows.append({
            "model": e["label"],
            "validation_accuracy": e["validation"]["accuracy"],
            "validation_loss": e["validation"]["loss"],
            "validation_macro_f1": e["validation"]["macro_f1"],
            "internal_test_accuracy": e["internal_test"]["accuracy"],
            "internal_test_macro_f1": e["internal_test"]["macro_f1"],
            "official_test_accuracy": e["official_test"]["accuracy"],
            "official_test_precision_positive": e["official_test"]["precision_positive"],
            "official_test_recall_positive": e["official_test"]["recall_positive"],
            "official_test_f1_positive": e["official_test"]["f1_positive"],
            "official_test_macro_f1": e["official_test"]["macro_f1"],
            "training_seconds": e["training_seconds"],
            "parameters": e["parameters"],
            "inference_latency_ms": e["inference_latency_ms_median_single"],
            "selected": kind == selected})
    pd.DataFrame(rows).to_csv(results_dir / "model_comparison.csv", index=False)

    if not smoke and len(kinds) == 2:
        _make_figures(metrics, histories, figures_dir)

    metadata = {
        "project": config.PROJECT_TITLE, "app": config.APP_NAME,
        "project_id": config.PROJECT_ID, "student": config.STUDENT,
        "registration": config.REGISTRATION, "selected_model": selected,
        "label_mapping": {"0": "Negative", "1": "Positive"},
        "threshold": config.THRESHOLD, "seed": config.SEED,
        "dataset": {"name": "Stanford IMDb Large Movie Review Dataset v1.0 (aclImdb)",
                    "source_url": config.DATASET_URL,
                    "archive_sha256": config.DATASET_ARCHIVE_SHA256,
                    "split_counts": stats["split_counts"]},
        "vocabulary_size": len(vocab),
        "vocabulary_sha256": _sha256(models_dir / "vocabulary.json"),
        "models": {kind: {"file": config.MODEL_FILES[kind],
                          "sha256": _sha256(models_dir / config.MODEL_FILES[kind]),
                          "checkpoint_epoch": checkpoint_epochs[kind],
                          "parameters": metrics["models"][kind]["parameters"]}
                   for kind in kinds},
        "config": {"max_tokens": config.MAX_TOKENS,
                   "sequence_length": config.SEQUENCE_LENGTH,
                   "embedding_dim": config.EMBEDDING_DIM,
                   "recurrent_units": config.RECURRENT_UNITS,
                   "dense_units": config.DENSE_UNITS, "dropout": config.DROPOUT,
                   "learning_rate": config.LEARNING_RATE,
                   "batch_size": config.BATCH_SIZE, "max_epochs": config.MAX_EPOCHS},
        "mode": mode,
    }
    (models_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2),
                                                    encoding="utf-8")
    print("\nDone. Metrics:", results_dir / "metrics.json", flush=True)
    return metrics


def _make_figures(metrics, histories, figures_dir):
    for kind in ("simple_rnn", "lstm"):
        label = config.MODEL_LABELS[kind]
        viz.history_plot(histories[kind], label, "accuracy",
                         figures_dir / f"{kind}_accuracy.png")
        viz.history_plot(histories[kind], label, "loss",
                         figures_dir / f"{kind}_loss.png")
        for partition, plabel in (("internal_test", "internal test"),
                                  ("official_test", "official IMDb test")):
            viz.confusion_plot(metrics["models"][kind][partition]["confusion_matrix"],
                               label, plabel,
                               figures_dir / f"{kind}_confusion_{partition}.png")
    rnn, lstm = metrics["models"]["simple_rnn"], metrics["models"]["lstm"]
    viz.comparison_bar(
        ["Validation", "Internal test", "Official test"],
        [rnn[p]["accuracy"] for p in ("validation", "internal_test", "official_test")],
        [lstm[p]["accuracy"] for p in ("validation", "internal_test", "official_test")],
        "Accuracy", "Accuracy comparison by partition",
        figures_dir / "comparison_accuracy.png", pct=True)
    viz.comparison_bar(
        ["Precision (pos)", "Recall (pos)", "F1 (pos)", "Macro F1"],
        [rnn["official_test"][k] for k in
         ("precision_positive", "recall_positive", "f1_positive", "macro_f1")],
        [lstm["official_test"][k] for k in
         ("precision_positive", "recall_positive", "f1_positive", "macro_f1")],
        "Score", "Official test precision / recall / F1",
        figures_dir / "comparison_precision_recall_f1.png", pct=True)
    viz.comparison_bar(
        ["Negative F1", "Positive F1"],
        [rnn["official_test"]["per_class"][c]["f1"] for c in ("Negative", "Positive")],
        [lstm["official_test"]["per_class"][c]["f1"] for c in ("Negative", "Positive")],
        "F1-score", "Per-class F1 (official test)",
        figures_dir / "per_class_f1.png", pct=True)
    viz.comparison_bar(["Training time"], [rnn["training_seconds"]],
                       [lstm["training_seconds"]], "Seconds",
                       "Training duration comparison",
                       figures_dir / "comparison_training_time.png")
    viz.comparison_bar(["Inference latency"],
                       [rnn["inference_latency_ms_median_single"]],
                       [lstm["inference_latency_ms_median_single"]],
                       "Median ms / review", "Inference latency comparison",
                       figures_dir / "comparison_latency.png")
