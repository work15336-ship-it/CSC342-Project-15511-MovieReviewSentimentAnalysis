"""Build the real preprocessing stages for one review (same code as inference)."""
from src import config
from src.preprocessing import clean_text, encode_text, tokenize


def pipeline_stages(text, vocab_index):
    cleaned = clean_text(text)
    tokens = tokenize(text)
    ids, _, oov, truncated = encode_text(text, vocab_index, config.SEQUENCE_LENGTH)
    kept = tokens[:config.SEQUENCE_LENGTH]
    return {
        "raw": text, "cleaned": cleaned, "tokens": tokens, "kept_tokens": kept,
        "ids": ids, "oov_count": oov, "truncated": truncated,
        "padding_count": ids.count(0),
        "known_count": sum(1 for t in kept if t in vocab_index),
    }
