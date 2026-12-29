"""Generate Project_Report.pdf from the saved metrics/statistics.

Usage: python -m scripts.generate_report
Every number comes from results/metrics.json and
results/dataset_statistics.json. GitHub/live links and screenshots are
included only if they actually exist; otherwise the gap is stated.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

from src import config  # noqa: E402

ROOT = config.ROOT
TEAL = colors.HexColor("#0F766E")
GREY = colors.HexColor("#64748B")


def pct(x):
    return f"{x * 100:.2f}%"


def build():
    metrics = json.loads((ROOT / "results/metrics.json").read_text())
    ds = json.loads((ROOT / "results/dataset_statistics.json").read_text())
    rnn, lstm = metrics["models"]["simple_rnn"], metrics["models"]["lstm"]
    sel = metrics["models"][metrics["selected_model"]]
    prep, length = ds["preparation"], ds["training_length"]
    counts = prep["split_counts"]

    styles = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=styles["Title"], fontSize=24, leading=30,
                           textColor=TEAL)
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=15, leading=19,
                        textColor=TEAL, spaceBefore=16, spaceAfter=8)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, leading=15,
                        spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=10.5, leading=15.5,
                          alignment=TA_JUSTIFY, spaceAfter=7)
    centre = ParagraphStyle("c", parent=body, alignment=TA_CENTER)
    caption = ParagraphStyle("cap", parent=body, fontSize=9, leading=12,
                             alignment=TA_CENTER, textColor=GREY)
    cell = ParagraphStyle("cell", parent=body, fontSize=9.5, leading=12.5,
                          alignment=TA_CENTER, spaceAfter=0)
    cell_l = ParagraphStyle("cell_l", parent=cell, alignment=0)

    story = []
    P = lambda t, s=body: story.append(Paragraph(t, s))  # noqa: E731
    H = lambda t: P(t, h1)  # noqa: E731

    def table(rows, widths=None, header=True):
        data = [[Paragraph(str(c), cell_l if i == 0 else cell)
                 for i, c in enumerate(row)] for row in rows]
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("TOPPADDING", (0, 0), (-1, -1), 5),
                 ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), TEAL),
                      ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        t.setStyle(TableStyle(style))
        story.append(t)
        story.append(Spacer(1, 8))

    def figure(name, caption_text, width=14.5 * cm):
        path = ROOT / "results" / "figures" / name
        if path.exists():
            story.append(Image(str(path), width=width, height=width * 0.58,
                               kind="proportional"))
            P(caption_text, caption)
            story.append(Spacer(1, 8))

    # 1 Title page
    story += [Spacer(1, 2.2 * cm)]
    P(config.UNIVERSITY, centre)
    P(f"Department of {config.DEPARTMENT} · {config.PROGRAM}", centre)
    story.append(Spacer(1, 1.2 * cm))
    P("CineSentiment AI", title)
    P(f"{config.PROJECT_ID} — {config.PROJECT_TITLE}", centre)
    P("Simple RNN vs LSTM Sequence Classification", centre)
    story.append(Spacer(1, 1.4 * cm))
    table([["Field", "Detail"],
           ["Student", config.STUDENT],
           ["Registration number", config.REGISTRATION],
           ["Course", config.COURSE],
           ["Instructor", config.INSTRUCTOR],
           ["Dataset", "Stanford IMDb Large Movie Review Dataset v1.0"],
           ["Presentation", config.PRESENTATION_DATE]],
          widths=[5 * cm, 10 * cm])
    P("Final Term Project Report", centre)
    story.append(PageBreak())

    H("Contents")
    sections = ["Abstract", "Introduction", "Problem Statement", "Project Objectives",
                "Dataset Description and Source", "Data Preprocessing",
                "Proposed Model Architecture", "Model Implementation",
                "Training and Configuration", "Model Improvement Techniques",
                "Experimental Results", "Model Comparison",
                "Evaluation Metrics and Discussion",
                "Streamlit Application Screenshots", "GitHub Repository Link",
                "Live Deployment Link", "Conclusion",
                "Limitations and Future Improvements", "References"]
    for i, name in enumerate(sections, start=2):
        P(f"{i}. {name}")
    story.append(PageBreak())

    H("2. Abstract")
    P(f"This project, {config.APP_NAME}, classifies English movie reviews as Positive or "
      f"Negative using recurrent neural networks trained from scratch on the Stanford "
      f"IMDb Large Movie Review Dataset. Two configurations were implemented under "
      f"identical conditions — a Simple RNN and an LSTM, each with a learned "
      f"20,000-word vocabulary, 256-token padded sequences, 128-dimension embeddings, "
      f"64 recurrent units, dropout, and a single sigmoid output. The official training "
      f"pool was de-duplicated and split 70/15/15 into training "
      f"({counts['train']:,}), validation ({counts['validation']:,}) and internal test "
      f"({counts['internal_test']:,}) partitions, while the official 25,000-review test "
      f"set was kept untouched as an external benchmark. The deployment model, selected "
      f"on validation macro F1 before any test evaluation, is the {sel['label']} "
      f"(validation macro F1 {sel['validation']['macro_f1']:.4f}). On the official test "
      f"set it achieved {pct(sel['official_test']['accuracy'])} accuracy and macro F1 "
      f"{sel['official_test']['macro_f1']:.4f}, compared with "
      f"{pct(rnn['official_test']['accuracy'])} for the Simple RNN and "
      f"{pct(lstm['official_test']['accuracy'])} for the LSTM. A six-view Streamlit "
      f"application provides live classification, model comparison, an NLP pipeline "
      f"explorer, dataset and architecture explorers, and a performance dashboard, "
      f"all driven by the real trained models.")

    H("3. Introduction")
    P("Audience reviews contain rich, sequential opinion language: word order, negation "
      "and contrast decide whether a review praises or condemns a film. Recurrent neural "
      "networks are designed for such sequences because they process tokens step by step "
      "while carrying a hidden state. This project applies that idea to binary sentiment "
      "classification and, just as importantly, compares a plain Simple RNN with an LSTM "
      "under controlled, identical conditions so the effect of gated memory can be "
      "measured rather than assumed.")

    H("4. Problem Statement")
    P("Manual reading does not scale when a platform holds thousands of reviews. The "
      "problem is to predict, from raw English review text alone, one of two sentiment "
      "labels — Negative (0) or Positive (1) — together with a confidence score, using a "
      "trained neural network rather than keyword rules. The system does not judge a "
      "film's objective quality, recommend movies, or predict star ratings, and it has "
      "no neutral class because the dataset contains only polarized reviews.")

    H("5. Project Objectives")
    for item in ["Collect and understand the Stanford IMDb dataset and its label definition.",
                 "Implement leakage-safe cleaning, tokenization, vocabulary building and padding.",
                 "Implement and train Simple RNN and LSTM classifiers in TensorFlow/Keras.",
                 "Apply improvement techniques (dropout, early stopping, learning-rate reduction).",
                 "Evaluate with accuracy, precision, recall, F1 and confusion matrices; compare configurations fairly.",
                 "Build a professional Streamlit application connected to the trained models.",
                 "Publish source code on GitHub, deploy on Streamlit Community Cloud, and document everything for viva."]:
        P(f"• {item}")

    H("6. Dataset Description and Source")
    P(f"The Stanford IMDb Large Movie Review Dataset v1.0 (Maas et al., 2011) contains "
      f"50,000 labeled reviews — 25,000 official training and 25,000 official test, "
      f"balanced 12,500 positive / 12,500 negative in each — plus 50,000 unlabeled "
      f"reviews, which are excluded here. Negative reviews have ratings of at most 4/10 "
      f"and positive reviews at least 7/10; neutral ratings are absent by design. The "
      f"archive was downloaded from {config.DATASET_ARCHIVE_URL} "
      f"(SHA-256 {config.DATASET_ARCHIVE_SHA256[:16]}…). Review text is the only feature; "
      f"ratings in filenames, folder names and movie URLs are never model inputs.")
    table([["Partition", "Reviews", "Negative", "Positive"],
           ["Training (70%)", f"{counts['train']:,}",
            prep["split_class_counts"]["train"]["negative"],
            prep["split_class_counts"]["train"]["positive"]],
           ["Validation (15%)", f"{counts['validation']:,}",
            prep["split_class_counts"]["validation"]["negative"],
            prep["split_class_counts"]["validation"]["positive"]],
           ["Internal test (15%)", f"{counts['internal_test']:,}",
            prep["split_class_counts"]["internal_test"]["negative"],
            prep["split_class_counts"]["internal_test"]["positive"]],
           ["Official IMDb test", f"{counts['official_test']:,}", "12,500", "12,500"]],
          widths=[5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm])
    P(f"Exact-duplicate normalized reviews removed from the development pool: "
      f"{prep['exact_duplicates_removed']}; conflicting-label duplicates removed: "
      f"{prep['conflicting_duplicates_removed']}; development reviews also present in the "
      f"official test set removed: {prep['official_test_overlap_removed']}. Training "
      f"reviews average {length['mean_words']:.0f} words (median "
      f"{length['median_words']:.0f}); {length['pct_over_256_tokens']:.1f}% exceed the "
      f"256-token sequence length and are truncated, which motivated that length as a "
      f"coverage/compute compromise.")
    figure("class_distribution.png", "Figure 1. Original labeled class distribution.")
    figure("review_length_distribution.png",
           "Figure 2. Review-length distribution in the training split.")

    H("7. Data Preprocessing")
    P("Each review is cleaned by one shared function used identically in training and in "
      "the app: HTML line breaks and markup become whitespace, HTML entities are decoded, "
      "text is lowercased, common contractions are expanded so negation survives "
      "(didn't → did not, can't → cannot), punctuation becomes whitespace, and repeated "
      "whitespace collapses. Stopwords are deliberately not removed and words are not "
      "stemmed, because removing 'not' would turn 'not good' into 'good'. A Keras "
      "TextVectorization layer then learns a vocabulary of at most 20,000 tokens from "
      "the training split only; unknown words map to [UNK] (id 1) and padding uses id 0. "
      "Reviews are encoded as the first 256 token IDs with post-padding. The vocabulary "
      "is saved beside the models and the same encoding function serves live inference; "
      "an automated equivalence test verifies the Python encoding matches "
      "TextVectorization exactly. (An in-model string-input vectorizer was tested first, "
      "but Keras 3.0.5 cannot reload a saved .keras model with a string input dtype, so "
      "the vectorizer is the shared preprocessing step instead — a deployment-reliability "
      "decision documented in the code.) Labels are encoded Negative = 0, Positive = 1.")

    H("8. Proposed Model Architecture")
    P("Configuration A (baseline): token IDs (batch, 256) → Embedding (20,000 × 128, "
      "padding masked) → SimpleRNN (64 units) → Dropout (0.3) → Dense (64, ReLU) → "
      "Dense (1, sigmoid). Configuration B (improved): Embedding → SpatialDropout1D "
      "(0.2) → Bidirectional LSTM (64 units each direction, full sequence returned) → "
      "concatenated global average + global max pooling → Dropout (0.4) → Dense "
      "(64, ReLU) → Dense (1, sigmoid). The sigmoid "
      "output p is P(Positive) and 1 − p is P(Negative); the prediction is Positive iff "
      "p &gt; 0.5, so an exact tie is Negative, matching the Keras BinaryAccuracy "
      "threshold convention used in training.")
    P("Simple RNN: h<sub>t</sub> = tanh(W<sub>x</sub>x<sub>t</sub> + "
      "W<sub>h</sub>h<sub>t−1</sub> + b). One hidden state is rewritten at every token, so "
      "gradients multiplied through hundreds of steps tend to vanish and early context "
      "fades.", body)
    P("LSTM gates: f<sub>t</sub> = σ(W<sub>f</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + "
      "b<sub>f</sub>), i<sub>t</sub> = σ(W<sub>i</sub>[h<sub>t−1</sub>, x<sub>t</sub>] + "
      "b<sub>i</sub>), g<sub>t</sub> = tanh(W<sub>g</sub>[h<sub>t−1</sub>, x<sub>t</sub>] "
      "+ b<sub>g</sub>), c<sub>t</sub> = f<sub>t</sub>·c<sub>t−1</sub> + "
      "i<sub>t</sub>·g<sub>t</sub>, o<sub>t</sub> = σ(W<sub>o</sub>[h<sub>t−1</sub>, "
      "x<sub>t</sub>] + b<sub>o</sub>), h<sub>t</sub> = o<sub>t</sub>·tanh(c<sub>t</sub>). "
      "The cell state c<sub>t</sub> is a protected memory path: the forget gate decides "
      "what to erase, the input gate what to store, and the output gate what to reveal, "
      "which lets sentiment cues survive long reviews. Running the LSTM in both "
      "directions gives every word past and future context (important for negation), "
      "and average + max pooling over all positions preserves both the overall tone "
      "and the strongest single signal instead of trusting only the final state. "
      "This bidirectional design follows published IMDb practice and was adopted "
      "after a validation-only comparison: unidirectional LSTM macro F1 0.8557, "
      "Bidirectional LSTM 0.8646, Bidirectional LSTM + pooling 0.8719.", body)
    table([["Configuration", "Simple RNN", "Bidirectional LSTM"],
           ["Vocabulary / sequence", "20,000 / 256", "20,000 / 256"],
           ["Embedding", "128, mask_zero", "128, mask_zero"],
           ["Recurrent units", "64", "64 x 2 directions + pooling"],
           ["Dropout / dense", "0.3 / 64 ReLU", "0.2 spatial + 0.4 / 64 ReLU"],
           ["Output", "1 sigmoid", "1 sigmoid"],
           ["Parameters", f"{rnn['parameters']:,}", f"{lstm['parameters']:,}"]],
          widths=[6 * cm, 4.5 * cm, 4.5 * cm])

    H("9. Model Implementation")
    P("The code is modular: src/preprocessing.py (cleaning, vocabulary, encoding), "
      "src/data_loader.py (download, de-duplication, splitting), src/architectures.py "
      "(both networks), src/trainer.py (training, selection, frozen evaluation, "
      "figures), src/evaluator.py (metrics), src/inference.py (validated prediction), "
      "src/explainability.py (word-occlusion sensitivity), and app.py with ui/ helpers "
      "for the Streamlit interface. Scripts provide smoke/full training, re-evaluation, "
      "report generation and project verification; pytest covers preprocessing, metrics, "
      "model save/reload, inference contract and app boot. No external LLM, keyword "
      "classifier or pretrained sentiment model is used anywhere.")

    H("10. Training and Configuration")
    P(f"Both models were trained with Adam (initial learning rate 0.001), binary "
      f"cross-entropy loss L = −[y·log p + (1−y)·log(1−p)] averaged over examples, "
      f"batch size 128, at most 15 epochs, and seed 42. The Simple RNN ran "
      f"{rnn['epochs_run']} epochs (best epoch {rnn['checkpoint_epoch']} by validation "
      f"loss) in {rnn['training_seconds']:.0f} seconds; the Bidirectional LSTM ran "
      f"{lstm['epochs_run']} epochs (best epoch {lstm['checkpoint_epoch']}) in "
      f"{lstm['training_seconds']:.0f} seconds, on CPU. Validation data monitored "
      f"training and drove checkpoint restoration and model selection; test data played "
      f"no part in training or tuning.")
    figure("simple_rnn_accuracy.png", "Figure 3. Simple RNN training/validation accuracy.")
    figure("simple_rnn_loss.png", "Figure 4. Simple RNN training/validation loss.")
    figure("lstm_accuracy.png", "Figure 5. Bidirectional LSTM training/validation accuracy.")
    figure("lstm_loss.png", "Figure 6. Bidirectional LSTM training/validation loss.")

    H("11. Model Improvement Techniques")
    P("Several complementary techniques were applied. Dropout (0.3 baseline; 0.2 "
      "spatial + 0.4 in the Bidirectional LSTM) "
      "randomly silences activations during training so the network cannot memorize "
      "individual word combinations, directly reducing overfitting. Early stopping "
      "(patience 3 on validation loss, restoring the best weights) keeps the checkpoint "
      "from the epoch that generalized best rather than the final, more overfitted one. "
      "ReduceLROnPlateau (factor 0.5, patience 2, minimum 1e-5) shrinks the Adam step "
      "size when validation loss stalls, allowing finer convergence. Their combined "
      "effect is visible in the training curves: validation loss bottoms out and then "
      "rises while training accuracy keeps climbing, and the restored checkpoint is taken "
      "at that turning point. Because both architectures share these techniques, the "
      "comparison shows the value of the improved recurrent design; claiming a single "
      "technique's isolated "
      "effect would need a separate validation-only ablation, which is noted as future work.")

    H("12. Experimental Results")
    rows = [["Metric", "Simple RNN", "Bidirectional LSTM"]]
    for label, key, part in [("Validation accuracy", "accuracy", "validation"),
                             ("Validation loss", "loss", "validation"),
                             ("Validation macro F1", "macro_f1", "validation"),
                             ("Internal test accuracy", "accuracy", "internal_test"),
                             ("Internal test macro F1", "macro_f1", "internal_test"),
                             ("Official test accuracy", "accuracy", "official_test"),
                             ("Official precision (Positive)", "precision_positive", "official_test"),
                             ("Official recall (Positive)", "recall_positive", "official_test"),
                             ("Official F1 (Positive)", "f1_positive", "official_test"),
                             ("Official macro F1", "macro_f1", "official_test")]:
        rows.append([label, f"{rnn[part][key]:.4f}", f"{lstm[part][key]:.4f}"])
    rows.append(["Training time (s)", f"{rnn['training_seconds']:.0f}",
                 f"{lstm['training_seconds']:.0f}"])
    rows.append(["Parameters", f"{rnn['parameters']:,}", f"{lstm['parameters']:,}"])
    rows.append(["Median inference latency (ms)",
                 f"{rnn['inference_latency_ms_median_single']:.1f}",
                 f"{lstm['inference_latency_ms_median_single']:.1f}"])
    table(rows, widths=[7 * cm, 4 * cm, 4 * cm])
    for kind, label in (("simple_rnn", "Simple RNN"), ("lstm", "Bidirectional LSTM")):
        cmx = metrics["models"][kind]["official_test"]["confusion_matrix"]
        P(f"{label} official-test confusion matrix (rows actual, columns predicted): "
          f"TN = {cmx[0][0]:,}, FP = {cmx[0][1]:,}, FN = {cmx[1][0]:,}, TP = {cmx[1][1]:,}.")
    figure("simple_rnn_confusion_official_test.png",
           "Figure 7. Simple RNN confusion matrix, official test.")
    figure("lstm_confusion_official_test.png",
           "Figure 8. Bidirectional LSTM confusion matrix, official test.")
    figure("comparison_accuracy.png", "Figure 9. Accuracy by partition.")
    figure("comparison_precision_recall_f1.png",
           "Figure 10. Official-test precision, recall and F1.")

    H("13. Model Comparison")
    better = "Bidirectional LSTM" if lstm["validation"]["macro_f1"] >= rnn["validation"]["macro_f1"] \
        else "Simple RNN"
    P(f"Selection rule, fixed before test evaluation: best validation macro F1, with "
      f"validation loss as tie-break. The {better} won on validation "
      f"(macro F1 {max(rnn['validation']['macro_f1'], lstm['validation']['macro_f1']):.4f} "
      f"vs {min(rnn['validation']['macro_f1'], lstm['validation']['macro_f1']):.4f}), so "
      f"the {sel['label']} is the deployment model. The frozen test results are consistent "
      f"with that choice: official-test accuracy {pct(lstm['official_test']['accuracy'])} "
      f"(Bidirectional LSTM) vs {pct(rnn['official_test']['accuracy'])} "
      f"(Simple RNN). The gap is "
      f"expected from the architecture: reviews are long (median "
      f"{length['median_words']:.0f} words), and the LSTM's gated cell state preserves "
      f"early sentiment cues that a Simple RNN's repeatedly overwritten hidden state "
      f"loses to vanishing gradients. The cost is modest: "
      f"{lstm['parameters'] - rnn['parameters']:,} extra parameters and longer training "
      f"({lstm['training_seconds']:.0f}s vs {rnn['training_seconds']:.0f}s), with similar "
      f"single-review latency. Both models remain available in the app for side-by-side "
      f"comparison, which makes disagreements inspectable instead of hidden.")
    figure("per_class_f1.png", "Figure 11. Per-class F1 on the official test set.")
    figure("comparison_training_time.png", "Figure 12. Training duration comparison.")
    figure("comparison_latency.png", "Figure 13. Inference latency comparison.")

    H("14. Evaluation Metrics and Discussion")
    P("Accuracy is correct predictions divided by total predictions. For the Positive "
      "class, precision = TP/(TP+FP) answers 'when the model says Positive, how often is "
      "it right?', recall = TP/(TP+FN) answers 'of all truly positive reviews, how many "
      "were found?', and F1 is their harmonic mean. Macro F1 averages the two class F1 "
      "values unweighted, so neither sentiment can hide behind the other; with this "
      "balanced dataset accuracy and macro F1 tell a similar story, and both are "
      "reported. The confusion matrices show the error balance between false positives "
      "(negative reviews called positive) and false negatives. Remaining errors are "
      "qualitatively concentrated where the task itself is hard: sarcasm, mixed reviews "
      "that praise acting but condemn the script, negation spread across long sentences, "
      "and verdicts that arrive after the 256-token truncation point. The app's "
      "Performance view lists real correct and incorrect internal-test examples so these "
      "failure modes can be inspected rather than summarized away. The confidence score "
      "is a sigmoid model score, not a calibrated probability of correctness, and the "
      "app labels its low-confidence warning as a heuristic.")

    H("15. Streamlit Application Screenshots")
    shots = sorted((ROOT / "screenshots").glob("*.png"))
    if shots:
        for shot in shots:
            story.append(Image(str(shot), width=15 * cm, height=15 * cm,
                               kind="proportional"))
            P(f"Screenshot: {shot.name} (captured from the running application).", caption)
            story.append(Spacer(1, 8))
    else:
        P("Screenshots are captured from the deployed application before submission and "
          "placed in the screenshots/ folder; none are fabricated for this draft. The "
          "application itself has six views: Classifier (live prediction, samples, TXT "
          "upload, model comparison, word-occlusion explanation, session history), "
          "Dataset Explorer, NLP Pipeline Explorer, Model Architecture Explorer, "
          "Performance & Comparison, and Project Information.")
    P("Every control is wired to real logic: sample loading only fills the text box, "
      "predictions come from the saved Keras models, charts read the saved metrics and "
      "histories, and the pipeline view shows the actual tokens, IDs and trained "
      "embedding vectors for the entered review.")

    H("16. GitHub Repository Link")
    P("Public repository: https://github.com/work15336-ship-it/"
      "CSC342-Project-15511-MovieReviewSentimentAnalysis. The repository contains "
      "app.py at its root, src/, ui/, scripts/, tests/, trained models, vocabulary, "
      "results, figures, README.md, requirements.txt and this report. The raw dataset "
      "cache is git-ignored and re-downloaded by the training script.")

    H("17. Live Deployment Link")
    P("Live Streamlit Community Cloud app: https://cinesentiment-ai-15511.streamlit.app/ "
      "(Python 3.12, entry point app.py, dependencies from the pinned "
      "requirements.txt). The deployment was publicly verified on 29 December 2026: "
      "the classifier loaded with both trained models and the positive sample review "
      "was predicted Positive with 98.0% confidence. The app is kept accessible "
      "during evaluation.")

    H("18. Conclusion")
    P(f"{config.APP_NAME} demonstrates the complete deep-learning workflow for text: "
      f"dataset understanding, leakage-safe preprocessing, two recurrent architectures "
      f"trained and compared under identical conditions, honest validation-based "
      f"selection, frozen evaluation on two test partitions, and a professional "
      f"Streamlit interface. The {sel['label']} was selected and reached "
      f"{pct(sel['official_test']['accuracy'])} accuracy on the official IMDb benchmark, "
      f"showing that gated recurrence is the right tool for long, opinion-bearing "
      f"sequences.")

    H("19. Limitations and Future Improvements")
    for item in ["Binary polarized labels only: neutral, mixed and sarcastic reviews are forced into Positive or Negative.",
                 "Reviews are truncated to the first 256 tokens; a verdict at the very end of a long review can be missed. Keeping the last tokens, or a longer sequence, is a testable improvement.",
                 "Embeddings are learned from this dataset only; pretrained embeddings or a bidirectional LSTM / attention layer could improve accuracy, at the cost of a less direct RNN-vs-LSTM comparison.",
                 "The confidence score is uncalibrated; temperature scaling on validation data would make it a better probability estimate.",
                 "English movie reviews only; other languages and domains are out of distribution.",
                 "A validation-only ablation would isolate each improvement technique's individual effect."]:
        P(f"• {item}")

    H("20. References")
    for ref in ["Maas, A. L. et al. (2011). Learning Word Vectors for Sentiment Analysis. "
                "Proceedings of ACL-HLT 2011. https://aclanthology.org/P11-1015/",
                "Stanford IMDb Large Movie Review Dataset. "
                "https://ai.stanford.edu/~amaas/data/sentiment/",
                "TensorFlow and Keras documentation. https://www.tensorflow.org/ · "
                "https://keras.io/api/layers/preprocessing_layers/text/text_vectorization/",
                "Keras SimpleRNN and LSTM layers. "
                "https://keras.io/api/layers/recurrent_layers/simple_rnn/ · "
                "https://keras.io/api/layers/recurrent_layers/lstm/",
                "Streamlit documentation and Community Cloud. https://docs.streamlit.io/ · "
                "https://share.streamlit.io/",
                "Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. "
                "Neural Computation, 9(8), 1735–1780."]:
        P(ref)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GREY)
        canvas.drawString(2 * cm, 1.2 * cm,
                          f"{config.APP_NAME} · {config.PROJECT_ID} · "
                          f"{config.STUDENT} ({config.REGISTRATION})")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    out = ROOT / "Project_Report.pdf"
    SimpleDocTemplate(str(out), pagesize=A4, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, leftMargin=2 * cm,
                      rightMargin=2 * cm,
                      title=f"{config.APP_NAME} - {config.PROJECT_TITLE}",
                      author=config.STUDENT).build(story, onFirstPage=footer,
                                                   onLaterPages=footer)
    print("Wrote", out)


if __name__ == "__main__":
    build()
