"""Shared text standardization used identically in training and inference.

A Keras TextVectorization layer with ``standardize_text`` below learns the
vocabulary from the training split only. ``clean_text`` is the pure-Python
mirror used for encoding in training, live inference, the NLP Pipeline
explorer and the tests; both apply the same steps:
HTML breaks/entities -> lowercase -> contraction expansion (negation kept)
-> punctuation to spaces -> whitespace collapse. No stopword removal and no
stemming, so "not good" never becomes "good".
"""
import re

import tensorflow as tf

_CONTRACTIONS = [
    ("can't", "cannot"), ("won't", "will not"), ("n't", " not"),
    ("'re", " are"), ("'ve", " have"), ("'ll", " will"),
    ("'d", " would"), ("'m", " am"), ("'s", ""),
]
_HTML_ENTITIES = [("&amp;", " and "), ("&quot;", " "), ("&#39;", "'"),
                  ("&apos;", "'"), ("&lt;", " "), ("&gt;", " "), ("&nbsp;", " ")]


def clean_text(text: str) -> str:
    """Pure-Python mirror of standardize_text (same steps, same order)."""
    if text is None:
        return ""
    t = str(text).lower()
    t = re.sub(r"<\s*br\s*/?\s*>", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    for src, dst in _HTML_ENTITIES:
        t = t.replace(src, dst)
    for src, dst in _CONTRACTIONS:
        t = t.replace(src, dst)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text: str):
    cleaned = clean_text(text)
    return cleaned.split() if cleaned else []


@tf.keras.utils.register_keras_serializable(package="cinesentiment")
def standardize_text(text):
    """TensorFlow standardizer embedded in the saved Keras models."""
    t = tf.strings.lower(text)
    t = tf.strings.regex_replace(t, r"<\s*br\s*/?\s*>", " ")
    t = tf.strings.regex_replace(t, r"<[^>]+>", " ")
    for src, dst in _HTML_ENTITIES:
        t = tf.strings.regex_replace(t, re.escape(src), dst)
    for src, dst in _CONTRACTIONS:
        t = tf.strings.regex_replace(t, re.escape(src), dst)
    t = tf.strings.regex_replace(t, r"[^a-z0-9\s]", " ")
    t = tf.strings.regex_replace(t, r"\s+", " ")
    return tf.strings.strip(t)


def build_vectorizer(max_tokens=20000, sequence_length=256):
    """TextVectorization layer; adapt() must be called on training text only.

    Used to learn the vocabulary from the training split. Its encoding
    (first 256 tokens kept, post-padding with 0, [UNK]=1) is mirrored by
    encode_text() below, which is what training arrays and live inference
    both use, so there is exactly one encoding path at run time.
    """
    return tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        standardize=standardize_text,
        split="whitespace",
        output_mode="int",
        output_sequence_length=sequence_length,
        name="text_vectorization",
    )


def encode_text(text, vocab_index, sequence_length=256):
    """Clean, tokenize and map one review to a padded ID list.

    Returns (ids, tokens, oov_count, truncated). Unknown words map to 1
    ([UNK]); padding id 0 is appended at the end; reviews longer than the
    sequence length keep their first tokens (same as TextVectorization).
    """
    tokens = tokenize(text)
    ids, oov = [], 0
    for tok in tokens[:sequence_length]:
        idx = vocab_index.get(tok, 1)
        if idx == 1 and tok != "[unk]":
            oov += 1
        ids.append(idx)
    truncated = len(tokens) > sequence_length
    ids = ids + [0] * (sequence_length - len(ids))
    return ids, tokens, oov, truncated


def encode_texts(texts, vocab_index, sequence_length=256):
    import numpy as np
    arr = np.zeros((len(texts), sequence_length), dtype="int32")
    for i, t in enumerate(texts):
        arr[i], _, _, _ = encode_text(t, vocab_index, sequence_length)
    return arr
