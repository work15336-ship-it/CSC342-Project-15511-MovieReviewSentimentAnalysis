import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluator import compute_metrics  # noqa: E402


def test_metrics_known_fixture_and_tie_policy():
    # p=0.5 is Negative (strict > 0.5 rule), matching Keras BinaryAccuracy.
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.9, 0.5, 0.8])
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]
    assert m["accuracy"] == 0.5
    assert m["precision_positive"] == 0.5 and m["recall_positive"] == 0.5
    assert m["per_class"]["Positive"]["support"] == 2


def test_metrics_perfect():
    m = compute_metrics([0, 1], [0.01, 0.99])
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
