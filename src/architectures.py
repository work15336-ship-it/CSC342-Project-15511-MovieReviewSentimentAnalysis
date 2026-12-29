"""Simple RNN baseline and Bidirectional LSTM architectures.

Configuration A (baseline): Embedding -> SimpleRNN(64) -> Dropout(0.3) ->
Dense(64, ReLU) -> Dense(1, sigmoid).

Configuration B (improved, validation-selected 29 Dec 2026): Embedding ->
SpatialDropout1D(0.2) -> Bidirectional LSTM(64, return_sequences=True) ->
concatenated global average + global max pooling -> Dropout(0.4) ->
Dense(64, ReLU) -> Dense(1, sigmoid). Published IMDb work consistently
shows bidirectional context plus pooling beats a unidirectional LSTM; on
this project's validation split it improved macro F1 from 0.8557
(unidirectional LSTM) to 0.8719, so it was adopted before any test-set
evaluation of the new configuration.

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
        x = tf.keras.layers.Dropout(config.DROPOUT, name="dropout")(x)
    else:
        x = tf.keras.layers.SpatialDropout1D(config.SPATIAL_DROPOUT,
                                             name="spatial_dropout")(x)
        # Bidirectional implemented as explicit forward/backward LSTM layers:
        # Keras 3.0.5 cannot reload a saved model using the Bidirectional
        # wrapper (LSTMCell variables are lost), verified by test. Pooling is
        # order-invariant, so go_backwards output ordering is safe here.
        forward = tf.keras.layers.LSTM(
            config.RECURRENT_UNITS, return_sequences=True, name="lstm_forward")(x)
        backward = tf.keras.layers.LSTM(
            config.RECURRENT_UNITS, return_sequences=True, go_backwards=True,
            name="lstm_backward")(x)
        x = tf.keras.layers.Concatenate(axis=-1, name="bidirectional_concat")(
            [forward, backward])
        avg = tf.keras.layers.GlobalAveragePooling1D(name="avg_pool")(x)
        mx = tf.keras.layers.GlobalMaxPooling1D(name="max_pool")(x)
        x = tf.keras.layers.Concatenate(name="concat_pool")([avg, mx])
        x = tf.keras.layers.Dropout(config.LSTM_DROPOUT, name="dropout")(x)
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
