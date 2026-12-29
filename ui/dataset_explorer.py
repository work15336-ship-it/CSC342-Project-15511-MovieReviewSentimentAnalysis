"""Dataset explorer data helpers (precomputed statistics only)."""
import pandas as pd


def split_table(ds_stats):
    counts = ds_stats["preparation"]["split_counts"]
    classes = ds_stats["preparation"]["split_class_counts"]
    labels = {"train": "Training (70%)", "validation": "Validation (15%)",
              "internal_test": "Internal test (15%)",
              "official_test": "Official IMDb test (benchmark)"}
    return pd.DataFrame([
        {"Partition": labels[k], "Reviews": counts[k],
         "Negative": classes[k]["negative"], "Positive": classes[k]["positive"]}
        for k in ("train", "validation", "internal_test", "official_test")])


def top_words_frame(ds_stats, sentiment):
    return pd.DataFrame(ds_stats[f"top_words_{sentiment}"])
