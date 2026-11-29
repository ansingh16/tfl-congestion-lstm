# Evaluation report

Site: `data/raw/df_4374.parquet`  |  Test samples: 15,194  |  Features: 22

One-step-ahead congestion forecast (next 15-minute interval), evaluated on a chronologically held-out test set.

Congested share by split: train 5.4% | val 16.2% | **test 23.7%**. The split is chronological and congestion rises over the period, so the figures below are measured against the test prevalence rather than the site-wide average.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **LSTM (forecast)** | 0.878 | 0.666 | 0.972 | 0.791 |
| Majority class | 0.763 | 0.000 | 0.000 | 0.000 |
| Rush-hour rule | 0.769 | 0.517 | 0.385 | 0.441 |
| Speed threshold* | 0.985 | 1.000 | 0.937 | 0.967 |

LSTM average precision (PR-AUC): **0.902** vs no-skill baseline of 0.237.

\* The speed-threshold baseline predicts congestion from the *current* interval's average speed, which is what defines the label. It is a sanity check on labelling, not a forecasting competitor: the LSTM and the time-based baselines only use information available before the predicted interval.
