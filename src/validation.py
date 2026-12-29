"""Input validation shared by the app and inference engine."""
from .preprocessing import tokenize

MAX_CHARS = 20000


def validate_review(text):
    """Return (errors, warnings). Errors block prediction."""
    errors, warnings = [], []
    if text is None or not str(text).strip():
        return ["Please enter a movie review first."], warnings
    if len(str(text)) > MAX_CHARS:
        errors.append(f"Review is too long ({len(str(text)):,} characters; limit {MAX_CHARS:,}).")
    tokens = tokenize(str(text))
    if not tokens:
        errors.append("The text contains no readable words (only punctuation or markup).")
    elif len(tokens) < 3:
        warnings.append("Very short review: the prediction may be unreliable.")
    return errors, warnings
