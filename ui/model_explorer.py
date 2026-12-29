"""Architecture explorer helpers."""
import pandas as pd

LAYER_PURPOSES = {
    "token_ids": "Padded token-ID sequence (256) from the shared preprocessing pipeline.",
    "embedding": "Learns a dense 128-dimension vector for each vocabulary word; padding (0) is masked.",
    "simple_rnn": "Processes tokens step by step, updating one hidden state (64 units).",
    "lstm": "Gated recurrent layer (64 units); forget/input/output gates protect long-range context.",
    "dropout": "Randomly drops 30% of activations during training to reduce overfitting.",
    "dense_hidden": "64 ReLU units combining the recurrent summary.",
    "sentiment_output": "One sigmoid neuron: p = P(Positive); P(Negative) = 1 - p.",
}


def architecture_frame(metrics, kind):
    rows = []
    for layer in metrics["models"][kind]["architecture"]:
        rows.append({"Layer": layer["layer"], "Type": layer["type"],
                     "Output shape": layer["output_shape"],
                     "Parameters": layer["parameters"],
                     "Purpose": LAYER_PURPOSES.get(layer["layer"], "")})
    return pd.DataFrame(rows)
