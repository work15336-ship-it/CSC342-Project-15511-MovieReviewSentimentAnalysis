import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from src import config  # noqa: E402
from src.inference import load_model, load_vocabulary, predict_one  # noqa: E402
from src.validation import validate_review  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (config.MODELS_DIR / "lstm.keras").exists(),
    reason="final trained models not present yet")


def test_validation_rejects_empty_and_punctuation():
    assert validate_review("")[0]
    assert validate_review("!!! ???")[0]
    assert not validate_review("A wonderful film")[0]


def test_real_prediction_contract():
    _, vocab_index = load_vocabulary()
    model = load_model("lstm")
    result = predict_one(model, "A wonderful, moving film with superb acting.",
                         vocab_index, "lstm")
    assert result["predicted_class"] in ("Positive", "Negative")
    assert abs(sum(result["class_probabilities"]) - 1.0) < 1e-6
    assert result["class_index"] == (1 if result["positive_score"] > 0.5 else 0)
    assert result["token_count"] <= config.SEQUENCE_LENGTH
    with pytest.raises(ValueError):
        predict_one(model, "   ", vocab_index, "lstm")
