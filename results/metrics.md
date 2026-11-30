# Evaluation report

Site: `data/raw/df_4374.parquet`  |  Test samples: 15,194  |  Features: 22

One-step-ahead congestion forecast (next 15-minute interval), evaluated on a chronologically held-out test set.

Congested share by split: train 5.4% | val 16.2% | **test 23.7%**. The split is chronological and congestion rises over the period, so the figures below are measured against the test prevalence rather than the site-wide average.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **LSTM (forecast)** | 0.922 | 0.781 | 0.935 | 0.851 |
| LSTM, cut-off 0.85 from validation | 0.933 | 0.840 | 0.887 | 0.863 |
| Majority class | 0.763 | 0.000 | 0.000 | 0.000 |
| Rush-hour rule | 0.769 | 0.517 | 0.385 | 0.441 |
| Speed threshold* | 0.985 | 1.000 | 0.937 | 0.967 |

The LSTM row uses a 0.5 cut-off on P(congested); the row below it uses the cut-off that maximises F1 on the validation set. Class imbalance is corrected once, in the loss.

LSTM average precision (PR-AUC): **0.906** vs no-skill baseline of 0.237.

\* The speed-threshold baseline predicts congestion from the *current* interval's average speed, which is what defines the label. It is a sanity check on labelling, not a forecasting competitor: the LSTM and the time-based baselines only use information available before the predicted interval.
