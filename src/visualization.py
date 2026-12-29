"""Academic figures generated from real histories and metrics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

TEAL, GREEN, RED, GREY = "#0F766E", "#15803D", "#B91C1C", "#64748B"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 12,
                     "axes.labelsize": 10, "figure.dpi": 150})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def history_plot(history, kind_label, metric, path):
    epochs = range(1, len(history[metric]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history[metric], marker="o", color=TEAL, label=f"Training {metric}")
    ax.plot(epochs, history[f"val_{metric}"], marker="s", color=GREY,
            label=f"Validation {metric}")
    ax.set_xlabel("Epoch"); ax.set_ylabel(metric.capitalize())
    ax.set_title(f"{kind_label}: training vs validation {metric}")
    ax.grid(alpha=0.3); ax.legend()
    return _save(fig, path)


def confusion_plot(cm, kind_label, partition_label, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Teal" if False else "Blues",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"], ax=ax, cbar=False)
    ax.set_xlabel("Predicted sentiment class")
    ax.set_ylabel("Actual sentiment class")
    ax.set_title(f"{kind_label} confusion matrix ({partition_label})")
    return _save(fig, path)


def comparison_bar(labels, rnn_values, lstm_values, ylabel, title, path, pct=False):
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b1 = ax.bar(x - w / 2, rnn_values, w, label="Simple RNN", color=GREY)
    b2 = ax.bar(x + w / 2, lstm_values, w, label="Bidirectional LSTM", color=TEAL)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1%}" if pct else f"{v:.3g}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(axis="y", alpha=0.3); ax.legend()
    if pct:
        ax.set_ylim(0, 1.08)
    return _save(fig, path)


def length_histogram(hist, path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(hist["bins"], hist["counts"], color=TEAL)
    ax.set_xlabel("Words per review (training pool)")
    ax.set_ylabel("Reviews")
    ax.set_title("IMDb review-length distribution")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def class_distribution(counts, path):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(["Negative", "Positive"], [counts["negative"], counts["positive"]],
           color=[RED, GREEN])
    ax.set_ylabel("Labeled reviews")
    ax.set_title("Original labeled class distribution (50,000 reviews)")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)
