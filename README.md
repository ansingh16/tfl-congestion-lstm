# M25 Congestion Prediction with LSTM on National Highways WebTRIS Sensor Data

[![CI](https://github.com/ansingh16/tfl-congestion-lstm/actions/workflows/ci.yml/badge.svg)](https://github.com/ansingh16/tfl-congestion-lstm/actions/workflows/ci.yml)

A PyTorch LSTM that forecasts traffic congestion on the M25 motorway from real
National Highways sensor data, served through the WebTRIS API. Each motorway checkpoint reports traffic
volume and average speed every 15 minutes; the model reads a 4-hour window of
recent history and predicts whether the **next** interval will be congested
(average speed below 30 mph).

Congestion is the minority class — roughly 10% of intervals at a busy site, far
fewer at a quiet one — so the project is built around imbalance-aware
evaluation: the LSTM is benchmarked against majority-class, rush-hour, and
speed-threshold baselines rather than reported on accuracy alone.

## Results

Trained on a single busy checkpoint (`data/raw/df_4374.parquet`) with a
chronological 70/15/15 split. Metrics are on the held-out test set of **15,194**
windows (22 features each). Full report: [`results/metrics.md`](results/metrics.md).

**Check the class balance before reading the table.** Congestion is ~10% of
intervals at this site overall, but it is not spread evenly through time and the
split is chronological, so each split sees a different balance:

| Split | Congested share |
|---|---|
| Train (first 70%) | 5.4% |
| Validation (next 15%) | 16.2% |
| **Test (last 15%)** | **23.7%** |

The model therefore trains on one class balance and is evaluated on another
roughly 4.4x more congested. Every figure below is against a **23.7%** positive
rate, which is what the majority-class baseline's 0.763 accuracy and the 0.237
no-skill PR-AUC are both restating. The site-wide ~10% is the right number for
describing the road, and the wrong one for reading these results.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **LSTM (one-step forecast)** | 0.922 | 0.781 | **0.935** | **0.851** |
| LSTM, cut-off 0.85 tuned on validation | 0.933 | 0.840 | 0.887 | 0.863 |
| Majority class | 0.763 | 0.000 | 0.000 | 0.000 |
| Rush-hour rule | 0.769 | 0.517 | 0.385 | 0.441 |
| Speed threshold\* | 0.985 | 1.000 | 0.937 | 0.967 |

LSTM average precision (PR-AUC): **0.906** vs a no-skill baseline of 0.237. The first
LSTM row uses a 0.5 cut-off on P(congested); the second uses the cut-off that maximises
F1 on the validation set, applied unchanged to test.

**Every label is a measured speed.** An earlier version filled sensor gaps of any length
by interpolation. The test period contains a 12-day outage (31 October to 12 November
2024, broken by a few hours of data), so about 1,150 test labels, 7% of the set, came from a
straight line drawn between its edges, and 45% of those were scored as congested. Gaps of up
to an hour are still filled as inputs, longer ones are left out, and no window is scored on
an interpolated interval. [`notebooks/02_sensor_gaps.ipynb`](notebooks/02_sensor_gaps.ipynb)
shows the outage and how the one-hour limit was chosen. With the gaps handled, the test set
lost 537 windows and its congested share fell from 25.6% to 23.7%; the earlier figures
(recall 0.977, F1 0.765, PR-AUC 0.893) are superseded.

**The class imbalance is corrected once.** Earlier versions corrected it twice: a
`WeightedRandomSampler` drew congested windows about 18 times as often as their 5.4%
training share, and the cross-entropy loss then weighted each one about 18 times as heavily
again. The model called 34.6% of test windows congested against a true 23.7%. Retraining
each option with the same seed:

| Class weights | Precision | Recall | F1 | PR-AUC | Predicted congested |
|---|---|---|---|---|---|
| Sampler and loss (earlier) | 0.666 | 0.972 | 0.791 | 0.902 | 34.6% |
| Sampler only | 0.815 | 0.907 | 0.859 | 0.902 | 26.4% |
| **Loss only (now)** | 0.781 | 0.935 | 0.851 | 0.906 | 28.4% |
| None | 0.910 | 0.778 | 0.839 | 0.921 | 20.3% |

Ranking quality barely moved (PR-AUC 0.90 to 0.92): weighting twice shifted where the 0.5
cut-off fell, and the double-weighted model needed a cut-off of 0.97 to match the others.
Training with no weights ranks slightly better but misses more congestion at 0.5, because
training is only 5.4% congested. The loss now carries the weights alone, `Config` raises an
error if the sampler is switched on as well, and the report adds a validation-tuned cut-off.
Each option was trained once, so gaps of 0.01 to 0.02 between the last three rows are within
run-to-run noise.

\* The speed-threshold rule predicts congestion from the *current* interval's
average speed — which is exactly what defines the label. It is a sanity check on
labelling, **not** a forecasting competitor: the LSTM and the time-based rules
only use information available *before* the predicted interval.

| Training history | Precision–recall |
|---|---|
| ![Training history](results/training_history.png) | ![PR curve](results/pr_curve.png) |

| Confusion matrix | Accuracy by hour of day |
|---|---|
| ![Confusion matrix](results/confusion_matrix.png) | ![Per-hour accuracy](results/per_hour_accuracy.png) |

The per-hour breakdown shows where the model struggles. Accuracy is lowest in the
evening peak (0.82 at 18:00, 0.77 at 19:00) while recall stays near 1.0, so the errors
there are false alarms rather than missed congestion. Missed congestion clusters at the
start of the morning peak instead: at 07:00 recall is 0.70, with 63 of the 234 missed
test windows in that one hour, as the model calls the onset of a jam late.

## Data Pipeline

```
WebTRIS API (pytris)  ->  raw parquet (per checkpoint)  ->  feature engineering  ->  sliding windows  ->  LSTM
```

1. **Fetch** — `notebooks/data_fetch.py` pulls up to 3 years of 15-minute traffic
   reports for ~90 M25 checkpoints via `pytris`, a client for the WebTRIS API, in parallel with
   exponential-backoff retries. Each site is saved as a parquet file in `data/raw/`.
2. **Feature engineering** — `TrafficDataProcessor` (`src/traffic_congestion/data.py`)
   turns one site's parquet into a feature frame:
   - Core signals: Total Volume, Avg mph, placed on a regular 15-minute grid.
     Sensor dropouts (blank or 0) are interpolated only when they last an hour or
     less; longer outages stay missing, and windows that touch them are skipped.
   - Lag features at 15 / 30 / 60 min (volume and speed).
   - Rolling mean and std over 1 h / 2 h / 4 h windows.
   - Time features: hour of day, day of week.
   - Target: `congestion = 1` when Avg mph < 30.

   That gives **22 features** per interval; the column order is frozen at build
   time so training and inference always agree.
3. **Sequence creation** — `TrafficDataset` forms sliding windows (default 16
   intervals = 4 h). Each window's label is the congestion flag of the interval
   *immediately after* it, so there is no leakage from the predicted step.
4. **Splitting** — chronological train/val/test split (default 70/15/15) by time,
   never shuffled across the boundary. An optional `WeightedRandomSampler`
   (`handle_imbalance`) can rebalance the training loader, but it is off by default
   because the loss already weights the classes.

## Model

`TrafficNet` (`src/traffic_congestion/model.py`):

```
Input (seq_len x 22 features)
  -> LSTM (hidden_size=64, num_layers=2, dropout=0.2)
  -> last hidden state
  -> Linear -> ReLU -> Dropout -> Linear
  -> 2-class logits
```

Training (`ModelTrainer` in `train.py`) uses Adam with weight decay,
`ReduceLROnPlateau` scheduling, class-weighted cross-entropy for the imbalance
(`use_class_weights`), and early stopping on validation loss. The config refuses to
weight both the sampler and the loss, which would correct the imbalance twice. All hyperparameters live in typed
dataclasses in `config.py` (`DataConfig` / `ModelConfig` / `TrainConfig`).

## Project Structure

```
.
|-- src/traffic_congestion/
|   |-- data.py        # TrafficDataProcessor, TrafficDataset
|   |-- model.py       # TrafficNet (LSTM)
|   |-- train.py       # ModelTrainer (loop, scheduler, early stopping)
|   |-- evaluate.py    # metrics, baselines, plotting
|   `-- config.py      # DataConfig / ModelConfig / TrainConfig
|-- scripts/
|   `-- generate_results.py   # train one site, write results/
|-- tests/             # pytest: data pipeline, model, training loop
|-- results/           # metrics.md + evaluation plots
|-- notebooks/
|   |-- data_fetch.py             # parallel WebTRIS data collection
|   |-- Data_exploration.ipynb    # exploratory analysis
|   `-- 02_sensor_gaps.ipynb      # sensor outages and the gap rule
|-- data/raw/          # parquet per checkpoint (gitignored)
|-- .github/workflows/ci.yml
|-- pyproject.toml
`-- requirements.txt
```

## How to Run

### Install

```bash
pip install -e ".[dev]"        # package + pytest/ruff
```

### Fetch data (optional)

The WebTRIS API is public and needs no key. To download the data:

```bash
python notebooks/data_fetch.py   # downloads M25 checkpoints into data/raw/
```

### Train and generate the evaluation report

```bash
PYTHONPATH=src python scripts/generate_results.py --site data/raw/df_4374.parquet
```

This trains the LSTM, evaluates on the held-out test set, and writes
`metrics.md` plus all plots to `results/`.

### Train programmatically

```python
from traffic_congestion import Config, ModelTrainer, TrafficDataProcessor, TrafficNet

cfg = Config()
proc = TrafficDataProcessor("data/raw/df_4374.parquet")
proc.prepare_site_data(speed_threshold=cfg.data.speed_threshold)

train_loader, val_loader, test_loader, info = proc.create_loaders_from_df(
    seq_len=cfg.data.seq_len, batch_size=cfg.data.batch_size
)

model = TrafficNet(input_size=len(info["feature_cols"]))
trainer = ModelTrainer(model)
trainer.train_model(train_loader, val_loader, epochs=cfg.train.epochs)
```

### Test

```bash
pytest
```

## Tech Stack

- **PyTorch** — LSTM model, training loop, sequence data loading
- **pandas / NumPy** — feature engineering
- **scikit-learn** — metrics (precision/recall/F1, confusion matrix, PR-AUC)
- **matplotlib** — evaluation plots
- **pytris**: client for National Highways' WebTRIS API, used for data collection
- **pytest / ruff** — tests and linting, run in GitHub Actions CI
