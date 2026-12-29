"""Verify submission completeness. Usage: python -m scripts.verify_project
Exit code 0 only if every required artifact exists and the saved models
load and predict. GitHub/live links are reported as pending, not failures
of the local package, because they need the student's own accounts.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from src import config  # noqa: E402

ROOT = config.ROOT
REQUIRED = [
    "app.py", "README.md", "requirements.txt", "requirements-dev.txt",
    ".gitignore", ".streamlit/config.toml", "configs/training.json",
    "dataset/dataset_information.txt", "dataset/sample_reviews.json",
    "src/preprocessing.py", "src/data_loader.py", "src/architectures.py",
    "src/trainer.py", "src/evaluator.py", "src/inference.py",
    "src/explainability.py", "scripts/train.py", "scripts/evaluate.py",
    "scripts/generate_report.py", "scripts/verify_project.py",
    "models/simple_rnn.keras", "models/lstm.keras", "models/vocabulary.json",
    "models/model_metadata.json", "notebooks/model_training.ipynb",
    "results/dataset_statistics.json", "results/model_comparison.csv",
    "results/metrics.json", "results/simple_rnn_history.json",
    "results/lstm_history.json", "results/predictions.csv",
    "docs/system_architecture.md", "docs/deployment_guide.md",
    "docs/viva_preparation.md", "docs/presentation_guide.md",
    "Project_Report.pdf", "PROJECT_DETAILS.txt",
]
FIGURES = ["simple_rnn_accuracy.png", "simple_rnn_loss.png", "lstm_accuracy.png",
           "lstm_loss.png", "simple_rnn_confusion_official_test.png",
           "lstm_confusion_official_test.png", "comparison_accuracy.png",
           "comparison_precision_recall_f1.png", "per_class_f1.png",
           "comparison_training_time.png", "comparison_latency.png"]


def main():
    failures = []
    for rel in REQUIRED:
        ok = (ROOT / rel).exists()
        print(f"{'OK  ' if ok else 'MISS'} {rel}")
        if not ok:
            failures.append(rel)
    for fig in FIGURES:
        ok = (ROOT / "results" / "figures" / fig).exists()
        print(f"{'OK  ' if ok else 'MISS'} results/figures/{fig}")
        if not ok:
            failures.append(fig)
    if not failures:
        from src.inference import load_model, load_vocabulary, predict_one
        _, vocab_index = load_vocabulary()
        for kind in ("simple_rnn", "lstm"):
            result = predict_one(load_model(kind),
                                 "A wonderful, moving film with superb acting.",
                                 vocab_index, kind)
            print(f"OK   {kind} live prediction: {result['predicted_class']} "
                  f"({result['confidence']:.3f})")
        metrics = json.loads((ROOT / "results/metrics.json").read_text())
        print(f"Selected model: {metrics['selected_model']}")
    print("\nPending student-account steps (not local failures): publish GitHub "
          f"repository {config.REPOSITORY_NAME}, deploy on Streamlit Community "
          "Cloud, paste both live links into README/report, capture screenshots.")
    if failures:
        print(f"\nFAILED: {len(failures)} missing item(s)")
        return 1
    print("\nAll local artifacts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
