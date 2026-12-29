"""CineSentiment AI - Streamlit application (TXT-01).

Run from the repository root:  streamlit run app.py
The app loads the real trained Keras models in models/ and the verified
artifacts in results/. If they are missing it says so; it never invents a
prediction.
"""
import html
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from ui.components import header_banner, score_bar, sentiment_banner, token_chips  # noqa: E402
from ui.dataset_explorer import split_table, top_words_frame  # noqa: E402
from ui.model_explorer import architecture_frame  # noqa: E402
from ui.performance import PARTITIONS, comparison_table, per_class_table  # noqa: E402
from ui.pipeline_explorer import pipeline_stages  # noqa: E402

st.set_page_config(page_title="CineSentiment AI · TXT-01", page_icon="🎬",
                   layout="wide", initial_sidebar_state="expanded")
css_path = ROOT / "ui" / "styles.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>",
                unsafe_allow_html=True)

SAMPLES = {
    "Choose a sample…": "",
    "Positive example": "The acting was wonderful, the story held my attention from the "
                        "first scene and the ending was genuinely moving. A beautiful, "
                        "memorable film that I would happily watch again.",
    "Negative example": "The plot was predictable, the pacing was painfully slow and the "
                        "characters were unconvincing. I kept checking the time and the "
                        "ending felt rushed and pointless.",
    "Negated example": "I did not enjoy this film at all. It was not funny, not exciting "
                       "and never once made me care about the characters.",
    "Mixed example (stress test)": "The cinematography was stunning and the lead actor was "
                                   "excellent, but the script was weak, the middle dragged "
                                   "badly and the final act was a disappointment.",
    "Sarcastic example (stress test)": "Oh wonderful, another two hours of wooden acting "
                                       "and a plot I guessed in the first ten minutes. "
                                       "Truly a masterpiece of boredom.",
}


@st.cache_data
def load_json(path):
    p = ROOT / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource
def load_models():
    from src.inference import load_model, load_vocabulary
    vocab, vocab_index = load_vocabulary()
    models = {kind: load_model(kind) for kind in ("simple_rnn", "lstm")}
    return models, vocab, vocab_index


metrics = load_json("results/metrics.json")
ds_stats = load_json("results/dataset_statistics.json")
metadata = load_json("models/model_metadata.json")
sample_reviews = load_json("dataset/sample_reviews.json") or []
artifacts_ready = metrics is not None and (ROOT / "models" / "lstm.keras").exists()

for key, default in [("review_text", ""), ("movie_title", ""), ("history", []),
                     ("last_result", None), ("compare_result", None),
                     ("explanation", None), ("sample_choice", "Choose a sample…")]:
    st.session_state.setdefault(key, default)


def selected_kind(choice):
    if choice == "Simple RNN":
        return "simple_rnn"
    if choice == "Bidirectional LSTM":
        return "lstm"
    return metrics["selected_model"] if metrics else "lstm"


def run_prediction(text, choice):
    from src.inference import predict_one
    models, _, vocab_index = load_models()
    kind = selected_kind(choice)
    return predict_one(models[kind], text, vocab_index, kind)


def show_result(result, title=""):
    if title:
        st.caption(f"Movie (display only, not a model input): {title}")
    st.markdown(sentiment_banner(result["predicted_class"], result["confidence"]),
                unsafe_allow_html=True)
    st.markdown(score_bar("▲ Positive", result["positive_score"], "#15803D"),
                unsafe_allow_html=True)
    st.markdown(score_bar("▼ Negative", result["negative_score"], "#B91C1C"),
                unsafe_allow_html=True)
    gauge_col, donut_col = st.columns(2)
    color = "#15803D" if result["predicted_class"] == "Positive" else "#B91C1C"
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=result["confidence"] * 100,
        number={"suffix": "%", "font": {"size": 26}},
        title={"text": "Confidence", "font": {"size": 13}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, 65], "color": "#FEF3C7"},
                         {"range": [65, 90], "color": "#ECFDF5"},
                         {"range": [90, 100], "color": "#D1FAE5"}],
               "threshold": {"line": {"color": "#0F172A", "width": 2},
                             "value": 65}}))
    gauge.update_layout(height=210, margin=dict(l=18, r=18, t=42, b=8))
    gauge_col.plotly_chart(gauge, use_container_width=True)
    donut = go.Figure(go.Pie(
        labels=["Positive", "Negative"],
        values=[result["positive_score"], result["negative_score"]],
        hole=0.62, marker={"colors": ["#15803D", "#B91C1C"]},
        textinfo="label+percent", sort=False))
    donut.update_layout(height=210, margin=dict(l=8, r=8, t=42, b=8),
                        title={"text": "Score split", "x": 0.5, "font": {"size": 13}},
                        showlegend=False)
    donut_col.plotly_chart(donut, use_container_width=True)
    cols = st.columns(4)
    cols[0].metric("Model", result["selected_model"])
    cols[1].metric("Inference time", f"{result['inference_time_ms']:.0f} ms")
    cols[2].metric("Words", result["word_count"])
    cols[3].metric("Tokens used", f"{result['token_count']} / {config.SEQUENCE_LENGTH}")
    for warning in result["warnings"]:
        st.warning(warning)
    st.caption("Decision rule: Positive if p > 0.50, otherwise Negative. "
               "The model has only two classes — mixed, neutral or sarcastic "
               "reviews are forced into one of them.")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🎬 CineSentiment AI")
    st.caption(f"{config.PROJECT_ID} · {config.PROJECT_TITLE}")
    view = st.radio("View", ["Classifier", "Dataset Explorer", "NLP Pipeline",
                              "Model Architecture", "Performance & Comparison",
                              "Project Information"], label_visibility="collapsed")
    st.divider()
    st.markdown(f"**{config.STUDENT}** · {config.REGISTRATION}")
    st.caption(f"{config.COURSE}\n\nInstructor: {config.INSTRUCTOR}\n\n"
               f"Presentation: {config.PRESENTATION_DATE}")
    st.markdown("[GitHub repository](https://github.com/work15336-ship-it/"
                "CSC342-Project-15511-MovieReviewSentimentAnalysis) · "
                "[Live app](https://cinesentiment-ai-15511.streamlit.app/)")
    if artifacts_ready:
        best = metrics["models"][metrics["selected_model"]]
        st.success(f"Models loaded ✓\n\nSelected: **{best['label']}** "
                   f"(validation macro F1 {best['validation']['macro_f1']:.3f})")
    else:
        st.error("Trained models not found. Run:\n\n"
                 "`python -m scripts.train --mode full --model all`")

st.markdown(header_banner(), unsafe_allow_html=True)

if not artifacts_ready:
    st.error("The trained model artifacts are missing, so classification is unavailable. "
             "Train first with `python -m scripts.train --mode full --model all`. "
             "No placeholder predictions are shown.")
    st.stop()

best_kind = metrics["selected_model"]
best = metrics["models"][best_kind]

# ------------------------------------------------------------- classifier
if view == "Classifier":
    cols = st.columns(4)
    cols[0].metric("Labeled IMDb reviews", "50,000", "25k train / 25k test")
    cols[1].metric("Sentiment classes", "2", "Negative · Positive")
    cols[2].metric("Trained architectures", "2", "Simple RNN · LSTM")
    cols[3].metric(f"{best['label']} official-test accuracy",
                   f"{best['official_test']['accuracy']:.1%}",
                   f"macro F1 {best['official_test']['macro_f1']:.3f}")
    st.caption("Official-test figures are from the untouched 25,000-review IMDb benchmark; "
               "the deployment model was selected on validation data only.")

    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.subheader("Review workspace")
        st.text_input("Movie title (optional, display only)", key="movie_title")
        sample = st.selectbox("Sample review", list(SAMPLES), key="sample_choice")

        def _load_sample():
            st.session_state["review_text"] = SAMPLES[st.session_state["sample_choice"]]
            st.session_state["last_result"] = None

        st.button("Load sample", disabled=not SAMPLES[sample], on_click=_load_sample)
        uploaded = st.file_uploader("…or upload a .txt review", type=["txt"])
        if uploaded is not None:
            raw = uploaded.read()
            if len(raw) > 200_000:
                st.error("File too large (limit 200 KB).")
            else:
                try:
                    st.session_state["review_text"] = raw.decode("utf-8")
                    st.success(f"Loaded {uploaded.name} ({len(raw):,} bytes).")
                except UnicodeDecodeError:
                    st.error("That file is not valid UTF-8 text.")
        st.text_area("Review text (English)", key="review_text", height=190,
                     placeholder="Paste or type a movie review…")
        words = len(st.session_state["review_text"].split())
        st.caption(f"{len(st.session_state['review_text']):,} characters · {words} words")
        choice = st.radio("Model", [f"Best model ({best['label']})", "Simple RNN", "Bidirectional LSTM"],
                          horizontal=True)
        def _clear_workspace():
            # Callback runs before widgets are instantiated, so widget-key
            # session state (review_text, movie_title) can be reset safely.
            st.session_state.update(review_text="", movie_title="", last_result=None,
                                    compare_result=None, explanation=None)

        b1, b2, b3 = st.columns(3)
        analyze = b1.button("Analyze sentiment", type="primary", use_container_width=True)
        compare = b2.button("Compare models", use_container_width=True)
        b3.button("Clear", use_container_width=True, on_click=_clear_workspace)
        if analyze or compare:
            text = st.session_state["review_text"]
            try:
                with st.spinner("Running the trained neural network…"):
                    if analyze:
                        result = run_prediction(text, choice)
                        st.session_state["last_result"] = result
                        st.session_state["explanation"] = None
                        st.session_state["history"].append({
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "preview": " ".join(text.split())[:90],
                            "prediction": result["predicted_class"],
                            "confidence": round(result["confidence"], 4),
                            "model": result["selected_model"]})
                    else:
                        st.session_state["compare_result"] = {
                            kind: run_prediction(text, config.MODEL_LABELS[kind])
                            for kind in ("simple_rnn", "lstm")}
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Prediction failed. Please check the review text and try again.")

    with right:
        st.subheader("Sentiment analysis")
        if st.session_state["compare_result"]:
            comp = st.session_state["compare_result"]
            agree = comp["simple_rnn"]["predicted_class"] == comp["lstm"]["predicted_class"]
            st.info("Both models agree." if agree else
                    "The models disagree on this review — a useful viva talking point.")
            for kind in ("simple_rnn", "lstm"):
                st.markdown(f"**{config.MODEL_LABELS[kind]}**")
                show_result(comp[kind])
                st.divider()
        elif st.session_state["last_result"]:
            result = st.session_state["last_result"]
            show_result(result, st.session_state["movie_title"].strip())
            if st.button("Explain with word occlusion"):
                from src.explainability import occlusion_importance
                models, _, vocab_index = load_models()
                with st.spinner("Removing one word at a time and re-running the model…"):
                    st.session_state["explanation"] = occlusion_importance(
                        models[result["model_kind"]], st.session_state["review_text"],
                        vocab_index)
            if st.session_state["explanation"]:
                rows = st.session_state["explanation"]
                st.markdown("**Word influence (occlusion)** — how much the predicted-class "
                            "score drops when the word is removed. Approximate local "
                            "sensitivity, not attention weights.")
                frame = pd.DataFrame(rows).head(12)
                fig = px.bar(frame, x="score_change", y="word", orientation="h",
                             labels={"score_change": "Score drop when removed",
                                     "word": "Word"})
                fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10),
                                  yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Enter a review and press **Analyze sentiment**. Scores appear only "
                    "after a real prediction — nothing is pre-filled.")

    with st.expander("How the prediction works"):
        st.markdown(
            "1. **Clean** — HTML/entities removed, lowercase, contractions expanded "
            "so negation survives (*didn't → did not*).\n"
            "2. **Tokenize & map** — words become IDs from a 20,000-word vocabulary "
            "learned on the training split only; unseen words become [UNK].\n"
            "3. **Pad/truncate** — every review becomes exactly 256 token IDs.\n"
            "4. **Embed** — each ID looks up a learned 128-dimension vector.\n"
            "5. **Recurrent layer** — the Simple RNN or LSTM reads the sequence and "
            "summarizes it; dropout regularizes training.\n"
            "6. **Sigmoid output** — one score p = P(Positive); P(Negative) = 1 − p. "
            "Positive is predicted when p > 0.50.")
    if st.session_state["history"]:
        st.subheader("Session history (this browser session only)")
        hist = pd.DataFrame(st.session_state["history"])
        st.dataframe(hist, use_container_width=True, hide_index=True)
        if len(hist) > 1:
            fig = px.bar(hist, x="time", y="confidence", color="prediction",
                         color_discrete_map={"Positive": "#15803D", "Negative": "#B91C1C"},
                         title="Confidence of your predictions this session")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=44, b=10),
                              yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)
        c1, c2 = st.columns(2)
        c1.download_button("Download history CSV", hist.to_csv(index=False),
                           "cinesentiment_history.csv", "text/csv")
        if c2.button("Clear history"):
            st.session_state["history"] = []
            st.rerun()

# -------------------------------------------------------- dataset explorer
elif view == "Dataset Explorer":
    st.subheader("Dataset Explorer — Stanford IMDb Large Movie Review Dataset")
    st.markdown("Source: [ai.stanford.edu/~amaas/data/sentiment]"
                "(https://ai.stanford.edu/~amaas/data/sentiment/) · Maas et al. (2011). "
                "50,000 labeled reviews (ratings ≤4/10 = Negative, ≥7/10 = Positive; "
                "neutral ratings excluded) plus 50,000 unlabeled reviews, which this "
                "supervised project excludes. Review text is the only model feature — "
                "ratings, folder names and URLs are never fed to the network.")
    if ds_stats:
        prep = ds_stats["preparation"]
        cols = st.columns(4)
        cols[0].metric("Original labeled", "50,000")
        cols[1].metric("Development pool", f"{prep['development_pool']:,}",
                       "after de-duplication")
        cols[2].metric("Duplicates removed",
                       f"{prep['exact_duplicates_removed'] + prep['conflicting_duplicates_removed']}")
        cols[3].metric("Official-test overlap removed",
                       f"{prep['official_test_overlap_removed']}")
        st.markdown("**Partitions** — 70/15/15 stratified split of the official training "
                    "pool (seed 42); official test kept as an external benchmark.")
        st.dataframe(split_table(ds_stats), use_container_width=True, hide_index=True)
        length = ds_stats["training_length"]
        cols = st.columns(4)
        cols[0].metric("Mean length", f"{length['mean_words']:.0f} words")
        cols[1].metric("Median length", f"{length['median_words']:.0f} words")
        cols[2].metric("90th percentile", f"{length['p90_words']:.0f} words")
        cols[3].metric("Reviews over 256 tokens", f"{length['pct_over_256_tokens']:.1f}%")
        hist = length["histogram"]
        fig = px.bar(x=hist["bins"], y=hist["counts"],
                     labels={"x": "Words per review", "y": "Training reviews"},
                     title="Review-length distribution (training split)")
        st.plotly_chart(fig, use_container_width=True)
        vocab_stats = ds_stats["vocabulary"]
        st.markdown(f"Vocabulary: **{vocab_stats['vocabulary_size']:,}** tokens learned from "
                    f"the training split only (cap {config.MAX_TOKENS:,}), covering "
                    f"**{vocab_stats['training_token_coverage_pct']:.1f}%** of training "
                    f"tokens; {vocab_stats['unique_training_tokens']:,} unique training tokens.")
        c1, c2 = st.columns(2)
        for col, sentiment, color in ((c1, "positive", "#15803D"),
                                      (c2, "negative", "#B91C1C")):
            frame = top_words_frame(ds_stats, sentiment)
            fig = px.bar(frame, x="count", y="word", orientation="h",
                         title=f"Most common words — {sentiment} reviews (training)",
                         color_discrete_sequence=[color])
            fig.update_layout(yaxis=dict(autorange="reversed"), height=420)
            col.plotly_chart(fig, use_container_width=True)
    if sample_reviews:
        st.markdown("**Sample training reviews** (small representative sample shipped with "
                    "the app; the full dataset is not downloaded at startup).")
        frame = pd.DataFrame(sample_reviews)
        filt = st.selectbox("Sentiment filter", ["All", "Positive", "Negative"])
        query = st.text_input("Search samples")
        shown = frame if filt == "All" else frame[frame["sentiment"] == filt]
        if query:
            shown = shown[shown["preview"].str.contains(query, case=False, na=False)]
        st.dataframe(shown, use_container_width=True, hide_index=True)

# ------------------------------------------------------------ NLP pipeline
elif view == "NLP Pipeline":
    st.subheader("NLP Pipeline Explorer")
    st.caption("The exact preprocessing used in training and live inference — "
               "no stopword removal, no stemming, negation is preserved.")
    text = st.text_area("Review to inspect", height=130,
                        value=st.session_state["review_text"] or SAMPLES["Negated example"],
                        key="pipeline_text")
    choice = st.radio("Model for embedding/output stages",
                      [f"Best model ({best['label']})", "Simple RNN", "Bidirectional LSTM"],
                      horizontal=True, key="pipeline_model")
    if st.button("Inspect pipeline", type="primary"):
        models, vocab, vocab_index = load_models()
        stages = pipeline_stages(text, vocab_index)
        st.markdown("**01 · Raw review**")
        st.write(stages["raw"])
        st.markdown("**02 · Cleaned review** — HTML breaks/entities removed, lowercase, "
                    "contractions expanded (didn't → did not), punctuation to spaces.")
        st.code(stages["cleaned"] or "(empty)")
        st.markdown(f"**03 · Tokenized words** — {len(stages['tokens'])} tokens; "
                    f"{stages['known_count']} known, {stages['oov_count']} unknown [UNK] "
                    "in the kept sequence.")
        st.markdown(token_chips(stages["kept_tokens"], vocab_index),
                    unsafe_allow_html=True)
        st.markdown("**04–06 · Vocabulary mapping, integer sequence, padding/truncation** — "
                    f"first {config.SEQUENCE_LENGTH} tokens kept"
                    + (" (this review was truncated)" if stages["truncated"] else "")
                    + f"; {stages['padding_count']} padding zeros appended.")
        st.code(str(stages["ids"][:60]) + (" …" if len(stages["ids"]) > 60 else ""))
        kind = selected_kind(choice)
        model = models[kind]
        embedding = model.get_layer("embedding").get_weights()[0]
        shown_ids = [i for i in stages["ids"] if i != 0][:16]
        shown_words = stages["kept_tokens"][:len(shown_ids)]
        st.markdown(f"**07 · Embedding representation** — real trained "
                    f"{config.EMBEDDING_DIM}-dimension vectors from the "
                    f"{config.MODEL_LABELS[kind]} embedding layer (first "
                    f"{len(shown_ids)} tokens, first 32 dimensions shown).")
        if shown_ids:
            fig = go.Figure(go.Heatmap(z=embedding[shown_ids][:, :32],
                                       y=shown_words, colorscale="Tealgrn"))
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10),
                              xaxis_title="Embedding dimension (0–31)")
            st.plotly_chart(fig, use_container_width=True)
        with st.expander("What is an embedding?"):
            st.write("Each vocabulary word owns a learned vector. Words used in similar "
                     "sentiment contexts move to similar vectors during training, so the "
                     "recurrent layer reads meaning-bearing numbers instead of raw IDs. "
                     "Padding ID 0 is masked and contributes nothing.")
        result = run_prediction(text, choice)
        st.markdown("**08–09 · Neural network output → final sentiment class**")
        show_result(result)

# ------------------------------------------------------- model architecture
elif view == "Model Architecture":
    st.subheader("Model Architecture Explorer")
    kind_label = st.radio("Architecture", ["Simple RNN", "Bidirectional LSTM"], horizontal=True)
    kind = "simple_rnn" if kind_label == "Simple RNN" else "lstm"
    entry = metrics["models"][kind]
    if kind == "lstm":
        flow = ("Raw review → cleaning/tokenization → token IDs (256) → Embedding (128) → "
                "SpatialDropout (0.2) → Bidirectional LSTM (64 each direction, full "
                "sequence) → average + max pooling → Dropout (0.4) → Dense ReLU (64) → "
                "Sigmoid (1) → P(Positive), P(Negative) = 1 − p")
    else:
        flow = ("Raw review → cleaning/tokenization → token IDs (256) → Embedding (128) → "
                "Simple RNN (64) → Dropout (0.3) → Dense ReLU (64) → Sigmoid (1) → "
                "P(Positive), P(Negative) = 1 − p")
    st.info(flow)
    st.dataframe(architecture_frame(metrics, kind), use_container_width=True,
                 hide_index=True)
    cols = st.columns(4)
    cols[0].metric("Total parameters", f"{entry['parameters']:,}")
    cols[1].metric("Model file", f"{entry['model_file_bytes'] / 1e6:.1f} MB")
    cols[2].metric("Best epoch (val loss)", entry["checkpoint_epoch"])
    cols[3].metric("Training time", f"{entry['training_seconds']:.0f} s")
    if kind == "lstm":
        st.markdown("**LSTM cell (conceptual diagram)**")
        st.markdown(
            "| Gate | Job |\n|---|---|\n"
            "| Forget gate fₜ | Decides what to erase from the cell state |\n"
            "| Input gate iₜ | Decides what new information to store |\n"
            "| Candidate gₜ | Proposes new cell content (tanh) |\n"
            "| Cell update cₜ = fₜ·cₜ₋₁ + iₜ·gₜ | Protected long-term memory path |\n"
            "| Output gate oₜ | Decides what part of the cell becomes hₜ |\n")
        st.write("The cell state gives gradients a protected path through long reviews, "
                 "which is why an LSTM usually beats a Simple RNN on text: a plain RNN "
                 "multiplies its hidden state by the same weights at every step, so "
                 "gradients vanish (or explode) over hundreds of tokens. This model is "
                 "**bidirectional** — one LSTM reads left-to-right, another right-to-left, "
                 "so every word is judged with both past and future context (crucial for "
                 "negation like *not good*). Average + max pooling over all positions "
                 "then keeps both the overall tone and the single strongest signal, "
                 "instead of trusting only the final state. This configuration was "
                 "selected on validation macro F1 (0.872) over a unidirectional LSTM "
                 "(0.856) before test evaluation.")
    else:
        st.markdown("**Simple RNN (conceptual)** — hₜ = tanh(Wₓxₜ + Wₕhₜ₋₁ + b). One hidden "
                    "state is rewritten at every token, so early context fades in long "
                    "reviews (vanishing gradients). It is the honest baseline the LSTM "
                    "must beat under identical conditions.")
    st.markdown("Both models share the same vocabulary, sequence length, embedding size, "
                "partitions, optimizer (Adam, lr 0.001), loss (binary cross-entropy), "
                "batch size (128) and seed (42). Configuration A is the Simple RNN "
                "baseline; Configuration B is the improved Bidirectional LSTM with "
                "pooling and stronger dropout. One sigmoid output is enough for two "
                "classes: p is P(Positive) and 1 − p is P(Negative).")

# ------------------------------------------------------------- performance
elif view == "Performance & Comparison":
    st.subheader("Performance & Comparison")
    st.markdown(f"Deployment model selected on **validation macro F1**: "
                f"**{best['label']}** ({best['validation']['macro_f1']:.4f}). "
                "Test sets were evaluated once, after selection — no test tuning.")
    st.dataframe(comparison_table(metrics).style.format(
        {c: "{:.3f}" for c in comparison_table(metrics).columns
         if c not in ("Model", "Parameters", "Train time (s)", "Latency (ms)")}),
        use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    kind_label = c1.radio("Model", ["Simple RNN", "Bidirectional LSTM"], horizontal=True,
                          key="perf_model")
    partition_label = c2.radio("Evaluation partition", list(PARTITIONS.values()),
                               horizontal=True, key="perf_partition")
    kind = "simple_rnn" if kind_label == "Simple RNN" else "lstm"
    partition = [k for k, v in PARTITIONS.items() if v == partition_label][0]
    entry, pm = metrics["models"][kind], metrics["models"][kind][partition]
    cols = st.columns(5)
    cols[0].metric("Accuracy", f"{pm['accuracy']:.2%}")
    cols[1].metric("Macro precision", f"{pm['macro_precision']:.3f}")
    cols[2].metric("Macro recall", f"{pm['macro_recall']:.3f}")
    cols[3].metric("Macro F1", f"{pm['macro_f1']:.3f}")
    cols[4].metric("Loss (BCE)", f"{pm['loss']:.3f}")
    st.caption(f"n = {pm['n']:,} reviews · partition: {partition_label}")

    history = load_json(f"results/{kind}_history.json")
    if history:
        epochs = list(range(1, len(history["loss"]) + 1))
        hframe = pd.DataFrame({"epoch": epochs, "train accuracy": history["accuracy"],
                               "val accuracy": history["val_accuracy"],
                               "train loss": history["loss"],
                               "val loss": history["val_loss"]})
        c1, c2 = st.columns(2)
        fig = px.line(hframe, x="epoch", y=["train accuracy", "val accuracy"],
                      markers=True, title=f"{kind_label} accuracy by epoch")
        fig.add_vline(x=entry["checkpoint_epoch"], line_dash="dash",
                      annotation_text="best epoch")
        c1.plotly_chart(fig, use_container_width=True)
        fig = px.line(hframe, x="epoch", y=["train loss", "val loss"], markers=True,
                      title=f"{kind_label} loss by epoch")
        fig.add_vline(x=entry["checkpoint_epoch"], line_dash="dash",
                      annotation_text="best epoch")
        c2.plotly_chart(fig, use_container_width=True)
        st.caption("Early stopping (patience 3 on validation loss) restored the best "
                   "epoch; ReduceLROnPlateau halved the learning rate when validation "
                   "loss stalled. A widening train/validation gap signals overfitting.")

    mode = st.radio("Confusion matrix values", ["Counts", "Row-normalized %"],
                    horizontal=True)
    cm = pm["confusion_matrix"] if mode == "Counts" else \
        [[v * 100 for v in row] for row in pm["confusion_matrix_row_normalized"]]
    fig = px.imshow(cm, text_auto=".0f" if mode == "Counts" else ".1f",
                    x=["Predicted Negative", "Predicted Positive"],
                    y=["Actual Negative", "Actual Positive"],
                    color_continuous_scale="Tealgrn",
                    title=f"{kind_label} confusion matrix — {partition_label}")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"TN = {pm['tn']:,} (negative correctly classified) · "
                f"FP = {pm['fp']:,} (negative called positive) · "
                f"FN = {pm['fn']:,} (positive called negative) · "
                f"TP = {pm['tp']:,} (positive correctly classified).")
    st.markdown("**Per-class performance**")
    st.dataframe(per_class_table(pm).style.format(
        {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}),
        use_container_width=True, hide_index=True)

    pred_path = ROOT / "results" / "predictions.csv"
    if pred_path.exists():
        preds = pd.read_csv(pred_path)
        preds = preds[preds["model"] == kind]
        if len(preds) > 100:
            from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                         roc_auc_score, roc_curve)
            y_true, y_score = preds["true_label"], preds["positive_score"]
            fpr, tpr, _ = roc_curve(y_true, y_score)
            prec, rec, _ = precision_recall_curve(y_true, y_score)
            roc_auc = roc_auc_score(y_true, y_score)
            avg_prec = average_precision_score(y_true, y_score)
            st.markdown("**Ranking quality (internal test, saved predictions)** — "
                        "threshold-free views of how well the scores separate the classes.")
            rc1, rc2 = st.columns(2)
            fig = go.Figure()
            fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC {roc_auc:.3f})",
                            line={"color": "#0F766E", "width": 3})
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                            line={"color": "#94A3B8", "dash": "dash"})
            fig.update_layout(title=f"{kind_label} ROC curve", xaxis_title="False positive rate",
                              yaxis_title="True positive rate", height=340,
                              margin=dict(l=10, r=10, t=44, b=10))
            rc1.plotly_chart(fig, use_container_width=True)
            fig = go.Figure()
            fig.add_scatter(x=rec, y=prec, mode="lines",
                            name=f"PR (AP {avg_prec:.3f})",
                            line={"color": "#15803D", "width": 3})
            fig.update_layout(title=f"{kind_label} precision–recall curve",
                              xaxis_title="Recall", yaxis_title="Precision", height=340,
                              margin=dict(l=10, r=10, t=44, b=10))
            rc2.plotly_chart(fig, use_container_width=True)
            st.caption(f"ROC-AUC {roc_auc:.3f} and average precision {avg_prec:.3f} on "
                       f"{len(preds):,} internal-test reviews. AUC near 0.5 is chance; "
                       "higher means positive reviews reliably score above negative ones "
                       "at every threshold, not just 0.50.")

    examples = entry.get("examples_internal_test")
    if examples:
        st.markdown("**Real internal-test examples** (most confident correct and "
                    "incorrect predictions; labels are the dataset's).")
        bucket = st.radio("Examples", ["Incorrect", "Correct"], horizontal=True)
        for ex in examples[bucket.lower()]:
            st.markdown(f"- True **{ex['true']}** → predicted **{ex['predicted']}** "
                        f"(P(Positive) = {ex['positive_score']:.3f}) — "
                        f"{html.escape(ex['preview'][:220])}…")
        st.caption("Typical failure modes to discuss in viva: sarcasm, mixed opinions, "
                   "negation spread over long sentences, and reviews whose verdict "
                   "arrives after the 256-token truncation point.")

# --------------------------------------------------------- project information
else:
    st.subheader("Project Information")
    st.markdown(f"""
| Field | Detail |
|---|---|
| Project | {config.PROJECT_ID} — {config.PROJECT_TITLE} ({config.APP_NAME}) |
| Student | {config.STUDENT} · Registration {config.REGISTRATION} |
| Course | {config.COURSE} |
| University | {config.UNIVERSITY} |
| Department / Program | {config.DEPARTMENT} / {config.PROGRAM} |
| Instructor | {config.INSTRUCTOR} |
| Presentation | {config.PRESENTATION_DATE} |
| Dataset | [Stanford IMDb Large Movie Review Dataset]({config.DATASET_URL}) |
| Repository | [github.com/work15336-ship-it/{config.REPOSITORY_NAME}](https://github.com/work15336-ship-it/{config.REPOSITORY_NAME}) |
| Live app | [cinesentiment-ai-15511.streamlit.app](https://cinesentiment-ai-15511.streamlit.app/) |
""")
    st.markdown("**Problem.** Reading thousands of audience reviews by hand is slow. "
                "CineSentiment AI classifies an English movie review as Positive or "
                "Negative with a trained recurrent neural network, so analysts and "
                "platforms can summarize audience feedback quickly. It does not judge a "
                "film's objective quality, recommend movies, or predict star ratings.")
    st.markdown("**Method.** Clean text (HTML/entities, lowercase, contraction expansion, "
                "negation preserved) → training-only 20,000-word vocabulary → 256-token "
                "padded sequences → learned 128-dimension embeddings → Simple RNN or "
                "LSTM (64 units) → dropout → dense ReLU → single sigmoid output. "
                "Improvement techniques: dropout, early stopping and learning-rate "
                "reduction on plateau.")
    st.markdown("**Limitations.** Binary polarized labels only (no neutral class); "
                "sarcasm, mixed opinions and non-English or non-review text may be "
                "misclassified; reviews are truncated to the first 256 tokens; the "
                "confidence score is a model score, not a calibrated probability of "
                "being correct.")
    report = ROOT / "Project_Report.pdf"
    if report.exists():
        st.download_button("Download Project_Report.pdf", report.read_bytes(),
                           "Project_Report.pdf", "application/pdf")
    st.markdown("**References.** Maas et al. (2011), *Learning Word Vectors for "
                "Sentiment Analysis*, ACL — https://aclanthology.org/P11-1015/ · "
                "Stanford IMDb dataset page · TensorFlow/Keras and Streamlit "
                "documentation.")

st.divider()
st.caption(f"{config.COURSE} · {config.STUDENT} ({config.REGISTRATION}) · "
           f"{config.PROJECT_ID} {config.PROJECT_TITLE} · Educational demonstration — "
           "sentiment scores come from the trained models in this repository.")
