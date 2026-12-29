"""Simple RNN and LSTM architectures (identical except recurrent layer).

Input is a padded integer sequence of length 256 produced by the shared
preprocessing pipeline (src/preprocessing.py): clean -> tokenize -> map to
the training-only vocabulary -> pad/truncate. The vocabulary is saved beside
the models (models/vocabulary.json) and the same encoding function is used
in training and in the Streamlit app, verified by an equivalence test.

Note: an in-model TextVectorization string input was tested first, but
Keras 3.0.5 (pinned with TensorFlow 2.16.1) cannot reload a saved .keras
model whose input dtype is string, so the vectorizer is kept as the shared
preprocessing step instead of inside the saved graph. This keeps deployment
on Streamlit Community Cloud reliable.
"""
import tensorflow as tf

from . import config


def build_model(kind: str, vocab_size: int, compile_model: bool = True) -> tf.keras.Model:
    if kind not in ("simple_rnn", "lstm"):
        raise ValueError(f"Unknown model kind: {kind}")
    inputs = tf.keras.Input(shape=(config.SEQUENCE_LENGTH,), dtype="int32", name="token_ids")
    x = tf.keras.layers.Embedding(
        input_dim=vocab_size, output_dim=config.EMBEDDING_DIM,
        mask_zero=True, name="embedding")(inputs)
    if kind == "simple_rnn":
        x = tf.keras.layers.SimpleRNN(config.RECURRENT_UNITS, name="simple_rnn")(x)
    else:
        x = tf.keras.layers.LSTM(config.RECURRENT_UNITS, name="lstm")(x)
    x = tf.keras.layers.Dropout(config.DROPOUT, name="dropout")(x)
    x = tf.keras.layers.Dense(config.DENSE_UNITS, activation="relu", name="dense_hidden")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="sentiment_output")(x)
    model = tf.keras.Model(inputs, outputs, name=f"cinesentiment_{kind}")
    if compile_model:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5)],
        )
    return model


def save_inference_model(model, kind: str, vocab_size: int, path):
    """Save an inference-only copy (same weights, no optimizer state).

    Keras 3 otherwise stores Adam moments too, tripling the file from
    ~10 MB to ~30 MB, which slows GitHub upload and Streamlit deployment.
    Predictions of the saved copy are verified identical before returning.
    """
    import numpy as np
    copy = build_model(kind, vocab_size, compile_model=False)
    copy.set_weights(model.get_weights())
    probe = np.random.RandomState(0).randint(0, vocab_size, size=(4, config.SEQUENCE_LENGTH)).astype("int32")
    assert np.allclose(model.predict(probe, verbose=0),
                       copy.predict(probe, verbose=0), atol=1e-6)
    copy.save(path)
    return path


def architecture_summary(model) -> list:
    rows = []
    for layer in model.layers:
        try:
            out_shape = str(layer.output_shape)
        except Exception:
            out_shape = "-"
        rows.append({
            "layer": layer.name, "type": layer.__class__.__name__,
            "output_shape": out_shape, "parameters": int(layer.count_params()),
        })
    return rows
