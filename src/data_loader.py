"""Stanford IMDb (aclImdb v1.0) loading, de-duplication and splitting.

Official layout: 25,000 labeled train + 25,000 labeled test reviews
(12,500 positive / 12,500 negative each) plus 50,000 unlabeled reviews,
which are excluded from this supervised project. The assignment's
70/15/15 ratio is applied to the official training pool; the official
test set is kept untouched as an additional external benchmark.
"""
import hashlib
import os
import tarfile
import urllib.request
from pathlib import Path

from sklearn.model_selection import train_test_split

from . import config
from .preprocessing import clean_text

CACHE_DIR = Path(os.environ.get("IMDB_CACHE_DIR", config.ROOT / "dataset" / "cache"))


def _safe_extract(archive: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts
            if member.name.startswith("/") or ".." in parts:
                raise ValueError(f"Unsafe archive entry: {member.name}")
            # Only the four labeled folders + README are needed.
            keep = (len(parts) >= 3 and parts[0] == "aclImdb"
                    and parts[1] in ("train", "test") and parts[2] in ("pos", "neg")) \
                or member.name == "aclImdb/README"
            if keep:
                tar.extract(member, dest)


def ensure_dataset(cache_dir=CACHE_DIR) -> Path:
    """Download (once) and extract the labeled reviews; return aclImdb dir."""
    root = Path(cache_dir) / "aclImdb"
    if (root / "train" / "pos").is_dir() and len(list((root / "train" / "pos").glob("*.txt"))) == 12500:
        return root
    archive = Path(cache_dir) / "aclImdb_v1.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading {config.DATASET_ARCHIVE_URL} ...")
        urllib.request.urlretrieve(config.DATASET_ARCHIVE_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(f"Archive SHA-256: {digest}")
    _safe_extract(archive, Path(cache_dir))
    return root


def load_official(cache_dir=CACHE_DIR):
    """Return (train_records, test_records); each is dict(id, text, label)."""
    root = ensure_dataset(cache_dir)
    splits = {}
    for split in ("train", "test"):
        records = []
        for label_name, label in (("neg", 0), ("pos", 1)):
            for path in sorted((root / split / label_name).glob("*.txt")):
                text = path.read_text(encoding="utf-8", errors="strict")
                records.append({"id": f"{split}/{label_name}/{path.name}",
                                "text": text, "label": label})
        splits[split] = records
    assert len(splits["train"]) == 25000, len(splits["train"])
    assert len(splits["test"]) == 25000, len(splits["test"])
    return splits["train"], splits["test"]


def _norm_hash(text: str) -> str:
    return hashlib.sha256(clean_text(text).encode("utf-8")).hexdigest()


def prepare_splits(seed=config.SEED, cache_dir=CACHE_DIR):
    """Leakage-safe development split + untouched official test set.

    Exact-duplicate normalized reviews are removed from the development
    pool (conflicting-label duplicates removed entirely), as is any
    development review whose normalized text also appears in the official
    test set. The remaining pool is split 70/15/15, stratified, seed 42.
    """
    official_train, official_test = load_official(cache_dir)
    test_hashes = {_norm_hash(r["text"]) for r in official_test}

    seen, conflict_hashes, pool, stats = {}, set(), [], {
        "official_train": len(official_train), "official_test": len(official_test),
        "empty_removed": 0, "exact_duplicates_removed": 0,
        "conflicting_duplicates_removed": 0, "official_test_overlap_removed": 0,
    }
    for rec in official_train:
        h = _norm_hash(rec["text"])
        if not clean_text(rec["text"]):
            stats["empty_removed"] += 1
            continue
        if h in seen:
            if seen[h] != rec["label"]:
                conflict_hashes.add(h)
            stats["exact_duplicates_removed"] += 1
            continue
        seen[h] = rec["label"]
        pool.append({**rec, "hash": h})
    before = len(pool)
    pool = [r for r in pool if r["hash"] not in conflict_hashes]
    stats["conflicting_duplicates_removed"] = before - len(pool)
    before = len(pool)
    pool = [r for r in pool if r["hash"] not in test_hashes]
    stats["official_test_overlap_removed"] = before - len(pool)
    stats["development_pool"] = len(pool)

    labels = [r["label"] for r in pool]
    train, rest = train_test_split(pool, train_size=0.70, random_state=seed,
                                   stratify=labels)
    val, internal_test = train_test_split(
        rest, train_size=0.50, random_state=seed,
        stratify=[r["label"] for r in rest])
    # Disjointness check on normalized-text hashes.
    hs = [{r["hash"] for r in part} for part in (train, val, internal_test)]
    assert not (hs[0] & hs[1] or hs[0] & hs[2] or hs[1] & hs[2])
    assert not (hs[0] | hs[1] | hs[2]) & test_hashes
    stats["split_counts"] = {"train": len(train), "validation": len(val),
                             "internal_test": len(internal_test),
                             "official_test": len(official_test)}
    stats["split_class_counts"] = {
        name: {"negative": sum(1 for r in part if r["label"] == 0),
               "positive": sum(1 for r in part if r["label"] == 1)}
        for name, part in [("train", train), ("validation", val),
                           ("internal_test", internal_test),
                           ("official_test", official_test)]}
    return {"train": train, "validation": val, "internal_test": internal_test,
            "official_test": official_test, "stats": stats}
