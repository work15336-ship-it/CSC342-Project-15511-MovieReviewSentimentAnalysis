"""Dataset statistics computed from the actual records (training pool for
anything that could influence hyperparameters)."""
from collections import Counter

import numpy as np

from .preprocessing import tokenize

STOP = set("the a an and or of to in is it i was for on with as by at be this that "
           "from but not have has had were are been its his her they them he she "
           "we you my me him their our your an".split())


def length_stats(records):
    counts = np.array([len(tokenize(r["text"])) for r in records], dtype=float)
    return {
        "mean_words": float(counts.mean()), "median_words": float(np.median(counts)),
        "min_words": int(counts.min()), "max_words": int(counts.max()),
        "p25_words": float(np.percentile(counts, 25)),
        "p75_words": float(np.percentile(counts, 75)),
        "p90_words": float(np.percentile(counts, 90)),
        "pct_over_256_tokens": float((counts > 256).mean() * 100),
        "histogram": _histogram(counts),
    }


def _histogram(counts, bins=(0, 50, 100, 150, 200, 256, 350, 500, 750, 1000, 100000)):
    hist, edges = np.histogram(counts, bins=list(bins))
    labels = [f"{int(edges[i])}-{int(edges[i+1]) if edges[i+1] < 100000 else '+'}"
              for i in range(len(hist))]
    return {"bins": labels, "counts": [int(x) for x in hist]}


def top_words(records, label, n=15):
    counter = Counter()
    for r in records:
        if r["label"] == label:
            counter.update(w for w in tokenize(r["text"]) if w not in STOP and len(w) > 2)
    return [{"word": w, "count": int(c)} for w, c in counter.most_common(n)]


def vocabulary_stats(train_records, vocab):
    all_tokens = Counter()
    for r in train_records:
        all_tokens.update(tokenize(r["text"]))
    vocab_set = set(vocab)
    covered = sum(c for w, c in all_tokens.items() if w in vocab_set)
    total = sum(all_tokens.values())
    return {
        "unique_training_tokens": len(all_tokens),
        "vocabulary_size": len(vocab),
        "training_token_coverage_pct": float(covered / total * 100) if total else 0.0,
    }
