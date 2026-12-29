# Presentation Guide — CineSentiment AI (30 December 2026)
Target: 5–7 minutes plus live demo. Keep the deployed app open before you start.

1. **Problem (30s):** thousands of reviews, manual reading does not scale;
   binary sentiment with a confidence score.
2. **Dataset (45s):** Stanford IMDb, 50,000 labeled polarized reviews;
   70/15/15 split of the training pool (17,344/3,717/3,717)
   plus the untouched official 25,000 test benchmark. Show Dataset Explorer.
3. **Live demo (90s):** analyze a new positive review, then a new negative one;
   then the negated sample. Point at both score bars, latency and warnings.
   Try the mixed sample and explain the forced binary decision honestly.
4. **Pipeline (60s):** NLP Pipeline view — cleaned text, tokens, IDs, padding,
   real embedding heatmap. Say: negation is preserved, vocabulary is training-only.
5. **Architectures (60s):** Model Architecture view; identical models except
   Simple RNN vs LSTM; explain gates and vanishing gradients in one breath each.
6. **Results (60s):** Performance view — validation selection of LSTM,
   official test accuracy 86.00% vs Simple RNN
   81.64%; walk the confusion matrix (TN/FP/FN/TP).
7. **Compare + explain (45s):** Compare Models on one review; word occlusion.
8. **Close (30s):** GitHub repository, live Streamlit link, limitations
   (no neutral class, sarcasm, truncation), future work (bidirectional LSTM,
   attention, calibration).
Fallback: if the live app is slow, use screenshots/ and results/figures/ —
never invent a prediction.
