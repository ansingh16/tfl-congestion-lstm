"""Data loading, feature engineering, and sequence batching for the WebTRIS M25
congestion dataset.

The raw data is one parquet file per motorway checkpoint, recorded at 15-minute
intervals. ``TrafficDataProcessor`` turns a single site's parquet into a feature
frame and chronological train/val/test ``DataLoader``s. ``TrafficDataset`` wraps
the feature frame into sliding-window sequences for the LSTM.
"""

from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


class TrafficDataset(Dataset):
    """Sliding-window sequences over a feature frame.

    Each sample is ``seq_len`` consecutive rows of features; its label is the
    congestion flag of the row immediately after the window, so the model
    predicts the next interval from the recent history.

    ``starts`` lists the first row of each window to use. By default every
    window whose inputs are all known and whose label was measured is used, so a
    window never reaches into a sensor outage (see ``usable_starts``).
    """

    def __init__(self, df, feature_cols, target_col, seq_len=16, starts=None):
        self.seq_len = seq_len
        self.features = df[feature_cols].values.astype(np.float32)
        self.targets = df[target_col].values.astype(np.float32)
        self.starts = usable_starts(self.features, self.targets, seq_len) if starts is None else (
            np.asarray(starts, dtype=int))

    @property
    def labels(self):
        """The label of every window, in order."""
        return self.targets[self.starts + self.seq_len].astype(int)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = self.starts[idx]
        X = self.features[start : start + self.seq_len]
        y = int(self.targets[start + self.seq_len])
        return torch.from_numpy(X), torch.tensor(y, dtype=torch.long)


def usable_starts(features, targets, seq_len):
    """First rows of the windows whose inputs are all known and whose label is not missing."""
    known = ~np.isnan(features).any(axis=1)
    if len(known) <= seq_len:
        return np.array([], dtype=int)
    inputs_known = np.lib.stride_tricks.sliding_window_view(known, seq_len)[:-1].all(axis=1)
    label_known = ~np.isnan(targets[seq_len:])
    return np.flatnonzero(inputs_known & label_known)


def fill_short_gaps(series, max_gap):
    """Interpolate runs of missing values no longer than ``max_gap``; leave longer ones missing."""
    missing = series.isna()
    run_length = missing.groupby((missing != missing.shift()).cumsum()).transform("size")
    long_gap = missing & (run_length > max_gap)
    return series.interpolate(limit_area="inside").mask(long_gap)


class TrafficDataProcessor:
    """Load and feature-engineer a single checkpoint's traffic time series."""

    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.feature_cols = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.info = None

    def prepare_site_data(
        self, speed_threshold=30, lags=(1, 2, 4), roll_windows=(4, 8, 16), max_gap=4
    ):
        """Build the feature frame for one site, on a regular 15-minute grid.

        Parameters
        ----------
        speed_threshold : int
            Average speed (mph) below which an interval is labelled congested.
        lags : tuple of int
            Lag offsets in 15-minute steps (1=15min, 2=30min, 4=1h).
        roll_windows : tuple of int
            Rolling-window sizes in 15-minute steps (4=1h, 8=2h, 16=4h).
        max_gap : int
            Longest run of missing intervals filled by interpolation (4=1h). Longer
            gaps are sensor outages and stay missing, so no window uses them.

        Gaps (notebook 02): a missing reading is a blank or a zero, and some
        intervals have no row at all. Each reading goes in the slot its interval
        ends in, so a missing row becomes a missing value. Lags and rolling windows
        are built on that grid, so a feature that reaches into an outage is missing
        too. ``congestion`` is only set where the speed was measured; interpolated
        values can be inputs but never labels.
        """
        print(f"Preprocessing data for site {self.filepath}")

        raw = pd.read_parquet(self.filepath)
        ends = pd.to_datetime(
            raw["Report Date"].str.split("T").str[0] + raw["Time Period Ending"],
            format="%Y-%m-%d%H:%M:%S",
        )
        # An interval ending 14:29:00 or 14:29:59 is the slot ending 14:30.
        df = pd.DataFrame(
            {
                "time": ends.dt.ceil("15min"),
                "Total Volume": self._to_reading(raw["Total Volume"]),
                "Avg mph": self._to_reading(raw["Avg mph"]),
            }
        )
        # Where two rows share a slot (off-grid extras, the repeated clock-change
        # hour), keep the one with more readings.
        df["readings"] = df[["Total Volume", "Avg mph"]].notna().sum(axis=1)
        df = df.sort_values(["time", "readings"], ascending=[True, False], kind="stable")
        df = df.drop_duplicates("time").set_index("time").drop(columns="readings")
        df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="15min"))
        df.index.name = "time"

        measured = df["Avg mph"].notna()
        df["Total Volume"] = fill_short_gaps(df["Total Volume"], max_gap)
        df["Avg mph"] = fill_short_gaps(df["Avg mph"], max_gap)

        # Lag features (recent volume/speed).
        for lag in lags:
            df[f"volume_lag{lag}"] = df["Total Volume"].shift(lag)
            df[f"speed_lag{lag}"] = df["Avg mph"].shift(lag)

        # Rolling mean/std over the recent past.
        for window in roll_windows:
            df[f"volume_roll_mean_{window}"] = df["Total Volume"].rolling(window).mean()
            df[f"volume_roll_std_{window}"] = df["Total Volume"].rolling(window).std()
            df[f"speed_roll_mean_{window}"] = df["Avg mph"].rolling(window).mean()
            df[f"speed_roll_std_{window}"] = df["Avg mph"].rolling(window).std()

        # Temporal context.
        df["hour"] = df.index.hour
        df["dayofweek"] = df.index.day_of_week

        # Target: congestion flag for the current interval, where it was measured.
        df["congestion"] = (df["Avg mph"] < speed_threshold).astype(float).where(measured)

        # Lags and rolling windows leave NaNs at the head of the series. Gaps
        # inside the series stay, so that time steps remain 15 minutes apart.
        complete = df.notna().all(axis=1)
        df = df.loc[complete.idxmax():]

        self.df = df
        # Freeze the feature order at build time so the model always receives
        # columns in this exact order, independent of any later reordering.
        self.feature_cols = [c for c in df.columns if c != "congestion"]
        outage = df[self.feature_cols].isna().any(axis=1) | df["congestion"].isna()
        print(f"Data processed. Shape: {df.shape}; {outage.sum():,} slots missing inputs or label")
        print(f"Congestion distribution: {Counter(df['congestion'].dropna().astype(int))}")
        return df

    @staticmethod
    def _to_reading(col):
        """Numeric reading; blanks and zeros (how WebTRIS records a dropout) become missing."""
        values = pd.to_numeric(col, errors="coerce")
        return values.where(values > 0)

    def create_loaders_from_df(
        self,
        target_col="congestion",
        seq_len=48,
        splits=(0.7, 0.15, 0.15),
        batch_size=64,
        shuffle_train=True,
        num_workers=0,
        handle_imbalance=False,
    ):
        """Chronologically split into train/val/test ``DataLoader``s.

        The split is by time (no shuffling across the boundary) to avoid leaking
        future intervals into training. When ``handle_imbalance`` is set, the
        training loader draws samples with a ``WeightedRandomSampler`` weighted
        by inverse class frequency. Leave it off when the loss is class-weighted,
        or the imbalance is corrected twice.
        """
        if self.df is None:
            raise RuntimeError("Call prepare_site_data() before create_loaders_from_df().")

        # Use the frozen feature order from prepare_site_data so train/val/test
        # (and any later inference) all present columns identically.
        feature_cols = [c for c in self.feature_cols if c != target_col]

        assert abs(sum(splits) - 1.0) < 1e-6, "splits must sum to 1.0"
        n_rows = len(self.df)
        if n_rows <= seq_len:
            raise ValueError("Not enough rows for the given seq_len")

        # Windows that touch an outage are left out; the rest are split in time order.
        starts = usable_starts(
            self.df[feature_cols].values.astype(np.float32),
            self.df[target_col].values.astype(np.float32),
            seq_len,
        )
        n_samples = len(starts)
        n_train = int(n_samples * splits[0])
        n_val = int(n_samples * splits[1])
        n_test = n_samples - n_train - n_val
        if n_train <= 0 or n_val < 0 or n_test < 0:
            raise ValueError("Split sizes too small; adjust seq_len or splits")

        split_starts = {
            "train": starts[:n_train],
            "val": starts[n_train : n_train + n_val],
            "test": starts[n_train + n_val :],
        }
        train_ds, val_ds, test_ds = (
            TrafficDataset(self.df, feature_cols, target_col, seq_len, starts=split_starts[name])
            for name in ("train", "val", "test")
        )

        if handle_imbalance:
            train_labels = train_ds.labels
            class_counts = Counter(train_labels.tolist())
            total = sum(class_counts.values())
            class_weights = {cls: total / count for cls, count in class_counts.items()}
            print(f"Class distribution in training: {class_counts}")
            print(f"Class weights: {class_weights}")

            sample_weights = [class_weights[label] for label in train_labels]
            sampler = WeightedRandomSampler(
                weights=sample_weights, num_samples=len(sample_weights), replacement=True
            )
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers
            )
        else:
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers
            )

        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )

        def rows(ds):
            # First input row to last label row of a split (positions in self.df).
            return (int(ds.starts[0]), int(ds.starts[-1] + seq_len)) if len(ds) else (None, None)

        info = {
            "n_rows": n_rows,
            "n_windows": n_rows - seq_len,
            "n_samples": n_samples,
            "n_train_samples": len(train_ds),
            "n_val_samples": len(val_ds),
            "n_test_samples": len(test_ds),
            "train_rows_range": rows(train_ds),
            "val_rows_range": rows(val_ds),
            "test_rows_range": rows(test_ds),
            # Positions in self.df of each split's labels, for baselines and prevalence.
            "train_label_rows": train_ds.starts + seq_len,
            "val_label_rows": val_ds.starts + seq_len,
            "test_label_rows": test_ds.starts + seq_len,
            "feature_cols": feature_cols,
        }

        self.train_loader, self.val_loader, self.test_loader, self.info = (
            train_loader,
            val_loader,
            test_loader,
            info,
        )
        return train_loader, val_loader, test_loader, info
