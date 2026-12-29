import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from src import config  # noqa: E402
from src.architectures import build_model  # noqa: E402


def test_both_architectures_build_and_predict(tmp_path):
    for kind in ("simple_rnn", "lstm"):
        model = build_model(kind, vocab_size=1000)
        x = np.random.randint(0, 1000, size=(3, config.SEQUENCE_LENGTH), dtype="int32")
        out = model.predict(x, verbose=0)
        assert out.shape == (3, 1)
        assert np.all((out >= 0) & (out <= 1))
        path = tmp_path / f"{kind}.keras"
        model.save(path)
        reloaded = tf.keras.models.load_model(path)
        assert np.allclose(out, reloaded.predict(x, verbose=0), atol=1e-6)
