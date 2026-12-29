"""Table builders for the performance view (values come from metrics.json)."""
import pandas as pd

PARTITIONS = {"validation": "Validation", "internal_test": "Internal test",
              "official_test": "Official IMDb test"}


def comparison_table(metrics):
    rows = []
    for kind in ("simple_rnn", "lstm"):
        e = metrics["models"][kind]
        rows.append({
            "Model": e["label"] + (" ★ selected" if kind == metrics["selected_model"] else ""),
            "Val accuracy": e["validation"]["accuracy"],
            "Val macro F1": e["validation"]["macro_f1"],
            "Internal test acc": e["internal_test"]["accuracy"],
            "Official test acc": e["official_test"]["accuracy"],
            "Official macro F1": e["official_test"]["macro_f1"],
            "Precision (pos)": e["official_test"]["precision_positive"],
            "Recall (pos)": e["official_test"]["recall_positive"],
            "Train time (s)": round(e["training_seconds"], 1),
            "Parameters": e["parameters"],
            "Latency (ms)": round(e["inference_latency_ms_median_single"], 1),
        })
    return pd.DataFrame(rows)


def per_class_table(partition_metrics):
    rows = []
    for cls in ("Negative", "Positive"):
        d = partition_metrics["per_class"][cls]
        rows.append({"Sentiment class": cls, "Precision": d["precision"],
                     "Recall": d["recall"], "F1-score": d["f1"],
                     "Support": d["support"]})
    return pd.DataFrame(rows)
