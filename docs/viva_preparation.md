# Viva Preparation — CineSentiment AI (TXT-01)
Imad Ali Shah (15511) · CSC-342(L) · Instructor Muhammad Salman

Key numbers to know cold: train 17,344, validation 3,717,
internal test 3,717, official test 25,000;
vocabulary 20,000; sequence 256; embedding 128; recurrent units 64; dropout 0.3;
selected model Bidirectional LSTM (validation macro F1 0.8719,
official test accuracy 86.00%,
macro F1 0.8600); Simple RNN official accuracy
81.64%, LSTM 86.00%.

## Assignment viva questions
1. **Problem?** Classify an English movie review as Positive/Negative with a
   confidence score, using a trained RNN/LSTM — not keyword rules.
2. **Dataset and why?** Stanford IMDb Large Movie Review Dataset: 50,000 labeled,
   balanced, polarized reviews designed as a sentiment benchmark; raw text lets
   me demonstrate real NLP preprocessing.
3. **Inputs/outputs?** Input: raw review text only. Output: one sigmoid score
   p = P(Positive); label Positive iff p > 0.5; P(Negative) = 1 − p.
4. **Preprocessing?** HTML/entity cleanup, lowercase, contraction expansion
   (negation preserved), punctuation to spaces, tokenization, training-only
   20,000-word vocabulary, [UNK] for unknown words, first-256-token truncation,
   post-padding with masked zeros. No stopword removal or stemming.
5. **Why RNN/LSTM?** Reviews are sequences; word order and negation matter.
   Both were trained; the LSTM's gated cell state preserves long-range context.
6. **Architecture?** Token IDs (256) → Embedding 128 → SimpleRNN 64 / Bidirectional LSTM 64x2 + pooling →
   Dropout 0.3 → Dense 64 ReLU → Dense 1 sigmoid. Same everything except the
   recurrent layer, for a fair comparison.
7. **Activation functions?** tanh in the recurrent state, sigmoid in LSTM gates
   and the output (squashes to 0–1 for a probability-like score), ReLU in the
   dense layer (fast, avoids saturation).
8. **Loss?** Binary cross-entropy penalizes confident wrong predictions heavily;
   it matches a single sigmoid output with 0/1 labels.
9. **Optimizer?** Adam, lr 0.001: adaptive per-parameter steps, converges
   reliably on sparse embedding gradients; ReduceLROnPlateau refines it.
10. **Overfitting?** Training accuracy keeps rising while validation loss turns
    up — visible in my curves; the model memorizes training reviews.
11. **Improvements?** Dropout 0.3, early stopping restoring the best-validation
    epoch, and learning-rate reduction on plateau.
12. **Graphs?** Training vs validation accuracy/loss per epoch; the dashed best
    epoch is where validation loss bottomed out and weights were restored.
13. **Metrics?** Accuracy, precision, recall, F1 (positive class, macro and
    weighted), confusion matrix, loss, training time, parameters, latency.
14. **Comparison result?** LSTM selected on validation macro F1
    (0.8719); official test: Bidirectional LSTM
    86.00% vs Simple RNN
    81.64% accuracy.
15. **How does Streamlit predict?** It loads the saved .keras model and
    vocabulary (cached), encodes the review with the same preprocessing, runs
    the network, and displays p, 1 − p, label, latency and warnings.
16. **GitHub why?** Version control, public source code for the examiner, and
    the deployment source for Streamlit Cloud.
17. **Deployment?** Push to GitHub with app.py at root, deploy on Streamlit
    Community Cloud with Python 3.12 and pinned requirements, test the public URL.
18. **Limitations?** No neutral class; sarcasm/mixed reviews; 256-token
    truncation; English reviews only; uncalibrated confidence score.

## Extra questions
- **NLP?** Natural Language Processing: turning text into numbers a model can
  learn from (cleaning, tokenization, vocabulary, embeddings).
- **Tokenization/padding/vocabulary/OOV/embedding?** Splitting text into words;
  padding makes every sequence 256 long (masked zeros); vocabulary is the
  20,000-word training-only dictionary; OOV words become [UNK]; embeddings are
  learned dense vectors where similar-sentiment words end up close.
- **Vanishing gradients?** In a Simple RNN gradients are multiplied by the same
  weights every step, shrinking toward zero over long reviews, so early words
  stop influencing learning. The LSTM cell state is an additive, gated path
  that protects gradient flow.
- **LSTM gates?** Forget (erase), input (store), candidate (propose), output
  (reveal); c_t = f_t·c_(t−1) + i_t·g_t; h_t = o_t·tanh(c_t).
- **Why one output neuron?** Two classes need one probability: p and 1 − p.
  Softmax with two neurons would be equivalent but redundant.
- **Data leakage?** Letting test information influence training/selection. I
  adapted the vocabulary on training data only, selected on validation, removed
  duplicates and official-test overlaps, and evaluated test sets once, frozen.
- **Why macro F1?** It averages both class F1 scores unweighted, so a model
  cannot look good by favouring one sentiment.
- **Why no neutral class?** The dataset excludes neutral ratings (≤4 vs ≥7);
  inventing a neutral class would have no labeled training data.
- **Why might models disagree?** Different memory mechanisms weigh early vs
  late sentiment cues differently, especially on mixed or sarcastic reviews.
- **Occlusion explanation?** Remove one word, re-run the real model, measure
  the score drop. Approximate local sensitivity, not attention.
