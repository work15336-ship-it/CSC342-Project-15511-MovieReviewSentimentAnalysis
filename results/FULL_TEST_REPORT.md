# Full Test Report — CineSentiment AI (TXT-01)

> **Update (29 December 2026, evening):** After web research on best IMDb
> recurrent-model practice, Configuration B was upgraded from a unidirectional
> LSTM to a **Bidirectional LSTM (64x2) with average + max pooling, spatial
> dropout 0.2 and dropout 0.4**, selected on validation macro F1
> (0.8719 vs 0.8557 unidirectional). Retrained results: validation 87.19%,
> internal test 87.71%, official test **86.00%** accuracy / macro F1 0.8600.
> The UI gained a confidence gauge, score-split donut, ROC/PR curves and a
> refreshed theme. Re-verified after the upgrade: pytest 9/9, verify_project
> exit 0, all 6 Streamlit views + analyze/compare/clear via AppTest, sample
> predictions all correct (positive 0.995, negative 0.008, negated 0.212,
> mixed 0.004, sarcastic 0.069 P(Positive)). A Keras 3.0.5 save/reload bug
> with the Bidirectional wrapper was found by tests and fixed by implementing
> bidirectionality as explicit forward/backward LSTM layers. The detailed
> 223-check report below describes the pre-upgrade build; its dataset,
> preprocessing and methodology checks remain valid.

Student: Imad Ali Shah (15511) · CSC-342(L) · Tested: 29 December 2026

## Summary: 223/223 checks passed, 0 failed

| Area | Passed | Total |
|---|---|---|
| Structure | 7 | 7 |
| Code | 5 | 5 |
| Security | 1 | 1 |
| Dataset | 14 | 14 |
| Metrics | 40 | 40 |
| Figures | 16 | 16 |
| Preprocessing | 10 | 10 |
| Validation | 6 | 6 |
| Evaluator | 2 | 2 |
| Models | 16 | 16 |
| Inference | 34 | 34 |
| Explainability | 2 | 2 |
| App | 24 | 24 |
| Scripts | 4 | 4 |
| Report | 20 | 20 |
| Docs | 16 | 16 |
| Deployment | 4 | 4 |
| Live server | 2 | 2 |

## Bug found and fixed during testing
- **Clear button crash (fixed):** it modified `st.session_state.review_text` after the text-area widget was instantiated, which Streamlit forbids. Fixed by moving Clear (and sample loading) into `on_click` callbacks; retested and passing.

## Key measured results verified
- LSTM (selected on validation macro F1 0.8557): internal test 86.95%, official IMDb test 85.07% accuracy, macro F1 0.8507, CM [[10495, 2005], [1727, 10773]].
- Simple RNN: internal test 82.89%, official test 81.64%, macro F1 0.8164, CM [[10089, 2411], [2179, 10321]].
- Saved models re-evaluated from disk reproduce every metric in results/metrics.json exactly.
- Sample predictions (LSTM): positive P(pos)=0.977, negative 0.011, negated 0.418 (correct Negative, low-confidence warning), mixed 0.135, sarcastic 0.037.
- Median single-review latency: RNN 69 ms, LSTM 67 ms.

## Not tested / pending (honest limits)
- Real-browser visual/responsive layout and screenshots: headless Chromium download failed in this environment; app verified via Streamlit AppTest (all 6 views + interactions) and live server health check instead.
- Actual TXT file upload through a browser: upload code path reviewed and size/encoding validation unit-tested, but not exercised in a real browser.
- GitHub publication and Streamlit Cloud deployment: require the student's own accounts; deployment readiness (app.py at root, pinned requirements, Python 3.12 note, model sizes ~10 MB) verified locally.

## Every check

### Structure
- [PASS] All 49 required files exist and non-empty — none missing
- [PASS] simple_rnn model size < GitHub 100MB limit — 10.33 MB
- [PASS] lstm model size < GitHub 100MB limit — 10.48 MB
- [PASS] No dataset cache / venv in project
- [PASS] ZIP integrity (testzip) — 88 entries, 20.5 MB
- [PASS] ZIP contains app.py at project root
- [PASS] ZIP has no cache/venv/pycache

### Code
- [PASS] All 24 Python files compile
- [PASS] No TODO/FIXME/placeholder implementations
- [PASS] No hardcoded prediction labels in inference — only occurrence is docstring 'No keyword rules'; prediction comes from model.predict
- [PASS] requirements pinned (tensorflow/keras/streamlit)
- [PASS] Streamlit config theme present

### Security
- [PASS] No hardcoded secrets in code

### Dataset
- [PASS] Original labeled = 50,000 balanced
- [PASS] Development pool arithmetic — 25000-99-0-123=24778
- [PASS] Split counts sum to pool — {'train': 17344, 'validation': 3717, 'internal_test': 3717, 'official_test': 25000} sum=24778
- [PASS] train ratio ≈ 70% — 70.00%
- [PASS] validation ratio ≈ 15% — 15.00%
- [PASS] internal_test ratio ≈ 15% — 15.00%
- [PASS] train class counts sum — {'negative': 8635, 'positive': 8709}
- [PASS] validation class counts sum — {'negative': 1850, 'positive': 1867}
- [PASS] internal_test class counts sum — {'negative': 1851, 'positive': 1866}
- [PASS] official_test class counts sum — {'negative': 12500, 'positive': 12500}
- [PASS] Archive SHA recorded
- [PASS] Vocabulary = 20,000
- [PASS] Length stats sane — mean 236 median 177 >256tok 29.8%
- [PASS] Sample reviews file (60, balanced)

### Metrics
- [PASS] Selected model is LSTM
- [PASS] simple_rnn/validation CM sums to n — n=3717
- [PASS] simple_rnn/validation accuracy matches CM — 0.8146
- [PASS] simple_rnn/validation P/R/F1 match CM — P0.8049 R0.8329 F10.8186
- [PASS] simple_rnn/validation scores in [0,1]
- [PASS] simple_rnn/internal_test CM sums to n — n=3717
- [PASS] simple_rnn/internal_test accuracy matches CM — 0.8289
- [PASS] simple_rnn/internal_test P/R/F1 match CM — P0.8203 R0.8441 F10.8320
- [PASS] simple_rnn/internal_test scores in [0,1]
- [PASS] simple_rnn/official_test CM sums to n — n=25000
- [PASS] simple_rnn/official_test accuracy matches CM — 0.8164
- [PASS] simple_rnn/official_test P/R/F1 match CM — P0.8106 R0.8257 F10.8181
- [PASS] simple_rnn/official_test scores in [0,1]
- [PASS] simple_rnn history epochs = epochs_run — 6 epochs
- [PASS] simple_rnn checkpoint epoch = argmin val_loss — best=3
- [PASS] simple_rnn history has lr + epoch times
- [PASS] lstm/validation CM sums to n — n=3717
- [PASS] lstm/validation accuracy matches CM — 0.8558
- [PASS] lstm/validation P/R/F1 match CM — P0.8432 R0.8757 F10.8592
- [PASS] lstm/validation scores in [0,1]
- [PASS] lstm/internal_test CM sums to n — n=3717
- [PASS] lstm/internal_test accuracy matches CM — 0.8695
- [PASS] lstm/internal_test P/R/F1 match CM — P0.8536 R0.8934 F10.8730
- [PASS] lstm/internal_test scores in [0,1]
- [PASS] lstm/official_test CM sums to n — n=25000
- [PASS] lstm/official_test accuracy matches CM — 0.8507
- [PASS] lstm/official_test P/R/F1 match CM — P0.8431 R0.8618 F10.8524
- [PASS] lstm/official_test scores in [0,1]
- [PASS] lstm history epochs = epochs_run — 5 epochs
- [PASS] lstm checkpoint epoch = argmin val_loss — best=2
- [PASS] lstm history has lr + epoch times
- [PASS] LSTM beats RNN on validation (selection basis) — 0.8557 vs 0.8145
- [PASS] model_comparison.csv has 2 rows matching metrics
- [PASS] predictions.csv = internal test x2 models — 7434
- [PASS] simple_rnn metadata SHA-256 matches file
- [PASS] simple_rnn file size in metrics matches
- [PASS] lstm metadata SHA-256 matches file
- [PASS] lstm file size in metrics matches
- [PASS] Vocabulary file: 20,000, [UNK]=1, pad=0
- [PASS] Vocabulary hash matches metadata

### Figures
- [PASS] 15 figures present — ['class_distribution.png', 'comparison_accuracy.png', 'comparison_latency.png', 'comparison_precision_recall_f1.png', 'comparison_training_time.png', 'lstm_accuracy.png', 'lstm_confusion_internal_test.png', 'lstm_confusion_official_test.png', 'lstm_loss.png', 'per_class_f1.png', 'review_length_distribution.png', 'simple_rnn_accuracy.png', 'simple_rnn_confusion_internal_test.png', 'simple_rnn_confusion_official_test.png', 'simple_rnn_loss.png']
- [PASS] class_distribution.png valid PNG >10KB — 32 KB
- [PASS] comparison_accuracy.png valid PNG >10KB — 36 KB
- [PASS] comparison_latency.png valid PNG >10KB — 31 KB
- [PASS] comparison_precision_recall_f1.png valid PNG >10KB — 38 KB
- [PASS] comparison_training_time.png valid PNG >10KB — 27 KB
- [PASS] lstm_accuracy.png valid PNG >10KB — 55 KB
- [PASS] lstm_confusion_internal_test.png valid PNG >10KB — 34 KB
- [PASS] lstm_confusion_official_test.png valid PNG >10KB — 36 KB
- [PASS] lstm_loss.png valid PNG >10KB — 55 KB
- [PASS] per_class_f1.png valid PNG >10KB — 31 KB
- [PASS] review_length_distribution.png valid PNG >10KB — 46 KB
- [PASS] simple_rnn_accuracy.png valid PNG >10KB — 52 KB
- [PASS] simple_rnn_confusion_internal_test.png valid PNG >10KB — 35 KB
- [PASS] simple_rnn_confusion_official_test.png valid PNG >10KB — 37 KB
- [PASS] simple_rnn_loss.png valid PNG >10KB — 56 KB

### Preprocessing
- [PASS] clean "I didn't like it!<br />Awful." — i did not like it awful
- [PASS] clean 'Tom &amp; Jerry' — tom and jerry
- [PASS] clean 'It was NOT good.' — it was not good
- [PASS] clean "I can't recommend it, won't watc" — i cannot recommend it will not watch again
- [PASS] clean '<b>Great</b> film!!! 10/10' — great film 10 10
- [PASS] clean '   '
- [PASS] clean '!!! ???'
- [PASS] Python encoding == TextVectorization (5 probes incl HTML/entities/OOV/truncation)
- [PASS] Truncation keeps first 256, flagged
- [PASS] OOV maps to [UNK]=1, post-padding zeros

### Validation
- [PASS] validate len=0 error=True — ['Please enter a movie review first.']
- [PASS] validate len=3 error=True — ['Please enter a movie review first.']
- [PASS] validate len=3 error=True — ['The text contains no readable words (only punctuation or markup).']
- [PASS] validate len=16 error=False — []
- [PASS] validate len=20001 error=True — ['Review is too long (20,001 characters; limit 20,000).']
- [PASS] Very short review warns — ['Very short review: the prediction may be unreliable.']

### Evaluator
- [PASS] Tie p=0.5 -> Negative, CM [[1,1],[1,1]]
- [PASS] Perfect predictions -> acc/F1 1.0

### Models
- [PASS] Simple RNN loads fresh (0.3s)
- [PASS] Simple RNN input shape (None,256) — (None, 256)
- [PASS] Simple RNN output shape (None,1) — (None, 1)
- [PASS] Simple RNN embedding 20000x128 mask_zero
- [PASS] Simple RNN recurrent units = 64 — SimpleRNN
- [PASS] Simple RNN dropout 0.3
- [PASS] Simple RNN dense 64 ReLU + sigmoid output
- [PASS] Simple RNN parameter count — 2,576,577
- [PASS] LSTM loads fresh (0.2s)
- [PASS] LSTM input shape (None,256) — (None, 256)
- [PASS] LSTM output shape (None,1) — (None, 1)
- [PASS] LSTM embedding 20000x128 mask_zero
- [PASS] LSTM recurrent units = 64 — LSTM
- [PASS] LSTM dropout 0.3
- [PASS] LSTM dense 64 ReLU + sigmoid output
- [PASS] LSTM parameter count — 2,613,633

### Inference
- [PASS] Simple RNN sample 'positive' -> Positive (P(pos)=0.972) — expected Positive
- [PASS] Simple RNN/positive scores sum to 1, label rule p>0.5
- [PASS] Simple RNN sample 'negative' -> Negative (P(pos)=0.017) — expected Negative
- [PASS] Simple RNN/negative scores sum to 1, label rule p>0.5
- [PASS] Simple RNN sample 'negated' -> Negative (P(pos)=0.445) — expected Negative
- [PASS] Simple RNN/negated scores sum to 1, label rule p>0.5
- [PASS] Simple RNN sample 'mixed' -> Negative (P(pos)=0.029) — expected either (stress test)
- [PASS] Simple RNN/mixed scores sum to 1, label rule p>0.5
- [PASS] Simple RNN sample 'sarcastic' -> Negative (P(pos)=0.060) — expected either (stress test)
- [PASS] Simple RNN/sarcastic scores sum to 1, label rule p>0.5
- [PASS] Simple RNN deterministic repeat + batch==single — 0.972298 / 0.972298 / 0.972298
- [PASS] Simple RNN long review truncated + warning — words=480 tokens=256
- [PASS] Simple RNN all-OOV input still returns valid score + warning — ['Many words were not in the training vocabulary; the model is trained on English movie reviews.']
- [PASS] Simple RNN rejects invalid input ''
- [PASS] Simple RNN rejects invalid input '   '
- [PASS] Simple RNN rejects invalid input '!!! ???'
- [PASS] Simple RNN median latency < 500ms — 69 ms
- [PASS] LSTM sample 'positive' -> Positive (P(pos)=0.977) — expected Positive
- [PASS] LSTM/positive scores sum to 1, label rule p>0.5
- [PASS] LSTM sample 'negative' -> Negative (P(pos)=0.011) — expected Negative
- [PASS] LSTM/negative scores sum to 1, label rule p>0.5
- [PASS] LSTM sample 'negated' -> Negative (P(pos)=0.418) — expected Negative
- [PASS] LSTM/negated scores sum to 1, label rule p>0.5
- [PASS] LSTM sample 'mixed' -> Negative (P(pos)=0.135) — expected either (stress test)
- [PASS] LSTM/mixed scores sum to 1, label rule p>0.5
- [PASS] LSTM sample 'sarcastic' -> Negative (P(pos)=0.037) — expected either (stress test)
- [PASS] LSTM/sarcastic scores sum to 1, label rule p>0.5
- [PASS] LSTM deterministic repeat + batch==single — 0.976801 / 0.976801 / 0.976801
- [PASS] LSTM long review truncated + warning — words=480 tokens=256
- [PASS] LSTM all-OOV input still returns valid score + warning — ['Many words were not in the training vocabulary; the model is trained on English movie reviews.']
- [PASS] LSTM rejects invalid input ''
- [PASS] LSTM rejects invalid input '   '
- [PASS] LSTM rejects invalid input '!!! ???'
- [PASS] LSTM median latency < 500ms — 67 ms

### Explainability
- [PASS] Occlusion returns ranked words — top: [('wonderful', 0.033), ('beautiful', 0.032), ('moving', 0.015), ('my', 0.007), ('genuinely', 0.006)]
- [PASS] Occlusion top word is sentiment-bearing — wonderful

### App
- [PASS] Boots without exception — ElementList()
- [PASS] Header + student identity visible
- [PASS] KPI metrics show official accuracy 85.1% — ['50,000', '2', '2', '85.1%']
- [PASS] Classifier controls present (textarea, model radio, buttons) — textareas=1 radios=2 buttons=['Load sample', 'Analyze sentiment', 'Compare models', 'Clear']
- [PASS] Analyze sentiment runs without exception — ElementList()
- [PASS] Positive prediction displayed with score bars
- [PASS] Session history recorded — dataframes=1
- [PASS] Compare models shows both + agreement message — ['Both models agree.']
- [PASS] Empty review shows validation error, no crash
- [PASS] Sample load populates review text — The plot was predictable, the pacing was painfully slow and 
- [PASS] Negative sample predicts Negative in UI
- [PASS] Clear empties the review
- [PASS] View 'Dataset Explorer' renders without exception — ElementList()
- [PASS] Dataset view shows splits + vocabulary — dataframes=2
- [PASS] View 'NLP Pipeline' renders without exception — ElementList()
- [PASS] Pipeline inspect shows cleaned text + tokens + prediction
- [PASS] View 'Model Architecture' renders without exception — ElementList()
- [PASS] Architecture view shows layer table + parameters (Simple RNN default) — ['2,576,577', '10.3 MB', '3', '107 s']
- [PASS] View 'Performance & Comparison' renders without exception — ElementList()
- [PASS] Performance view shows comparison + per-class tables — dataframes=2
- [PASS] Performance partition selector works
- [PASS] View 'Project Information' renders without exception — ElementList()
- [PASS] Project info shows student/course/limitations
- [PASS] View 'Classifier' renders without exception — ElementList()

### Scripts
- [PASS] pytest suite — 9 passed (re-run in full testing)
- [PASS] verify_project exit 0 — all local artifacts verified
- [PASS] evaluate reproduces metrics exactly — all 6 model/partition accuracy+CM+macroF1 match metrics.json
- [PASS] smoke training mode works, isolated artifacts — exit 0, smoke LSTM val macroF1 0.7690, final models untouched, smoke cleaned

### Report
- [PASS] generate_report script runs — Wrote /home/hatch/workspace/your_files/CSC342-Project-15511-MovieReviewSentimentAnalysis/Project_Report.pdf
- [PASS] PDF header + size — 630 KB
- [PASS] PDF page count (approx via objects) — ~14 pages
- [PASS] PDF pages (pypdf) — 14
- [PASS] Section present: 2. Abstract
- [PASS] Section present: 6. Dataset Description
- [PASS] Section present: 8. Proposed Model Architecture
- [PASS] Section present: 12. Experimental Results
- [PASS] Section present: 13. Model Comparison
- [PASS] Section present: 15. Streamlit Application
- [PASS] Section present: 16. GitHub Repository
- [PASS] Section present: 17. Live Deployment
- [PASS] Section present: 20. References
- [PASS] Report contains 'Imad Ali Shah'
- [PASS] Report contains '15511'
- [PASS] Report contains '85.07'
- [PASS] Report contains '81.64'
- [PASS] Report contains '0.8557'
- [PASS] Report contains 'Muhammad Salman'
- [PASS] No fabricated GitHub/live URL in report

### Docs
- [PASS] README contains 'Imad Ali Shah'
- [PASS] README contains '15511'
- [PASS] README contains '85.07'
- [PASS] README contains RNN official accuracy (0.8164) — table uses decimal format 0.8164; 85.07% in summary
- [PASS] README contains 'CSC342-Project-15511-MovieReviewSentimentAnalysis'
- [PASS] README contains 'streamlit run app.py'
- [PASS] README contains 'Python 3.12'
- [PASS] README links marked pending, not fabricated
- [PASS] docs/viva_preparation.md substantive (>800 chars) — 5274 chars
- [PASS] docs/presentation_guide.md substantive (>800 chars) — 1546 chars
- [PASS] docs/deployment_guide.md substantive (>800 chars) — 1463 chars
- [PASS] docs/system_architecture.md substantive (>800 chars) — 1981 chars
- [PASS] Viva doc has key numbers
- [PASS] PROJECT_DETAILS has results + remaining steps
- [PASS] Notebook valid, cells with real outputs
- [PASS] Screenshots folder honest placeholder — no fabricated screenshots; capture pending

### Deployment
- [PASS] app.py at repository root
- [PASS] requirements.txt present + pinned
- [PASS] .gitignore excludes cache/venv/secrets
- [PASS] No absolute local paths in app code

### Live server
- [PASS] Streamlit health endpoint — ok
- [PASS] Homepage serves Streamlit app — 891 bytes
