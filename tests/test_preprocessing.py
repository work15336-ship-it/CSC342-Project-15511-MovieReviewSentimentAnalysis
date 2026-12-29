import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from src.preprocessing import clean_text, encode_text, tokenize  # noqa: E402

VOCAB = {"": 0, "[unk]": 1, "not": 2, "good": 3, "film": 4, "did": 5, "like": 6}


def test_clean_html_and_contractions():
    assert clean_text("I didn't like it!<br />Awful.") == "i did not like it awful"
    assert clean_text("Tom &amp; Jerry") == "tom and jerry"
    assert "not good" in clean_text("It was NOT good.")


def test_tokenize_empty_and_punctuation():
    assert tokenize("   ") == []
    assert tokenize("!!! ???") == []


def test_encode_padding_oov_truncation():
    ids, tokens, oov, truncated = encode_text("good unknownword film", VOCAB, 6)
    assert ids == [3, 1, 4, 0, 0, 0] and oov == 1 and not truncated
    ids, tokens, oov, truncated = encode_text("good " * 10, VOCAB, 4)
    assert ids == [3, 3, 3, 3] and truncated and len(tokens) == 10
