"""Sensor gaps: short dropouts are filled, outages are left out (notebook 02)."""

import numpy as np
import pandas as pd
from conftest import _make_raw_frame

from traffic_congestion import TrafficDataProcessor, TrafficDataset


def _processor(tmp_path, raw):
    path = tmp_path / "df_gaps.parquet"
    raw.to_parquet(path)
    return TrafficDataProcessor(str(path))


def _blank(raw, rows):
    raw.loc[rows, ["Avg mph", "Total Volume"]] = ""
    return raw


def test_short_gap_is_filled_but_never_a_label(tmp_path):
    raw = _blank(_make_raw_frame(), [100, 101])
    proc = _processor(tmp_path, raw)
    df = proc.prepare_site_data(max_gap=4)

    assert not df[proc.feature_cols].isna().any().any()
    # The two blank slots are interpolated as inputs, but their labels stay unknown.
    assert df["congestion"].isna().sum() == 2
    ds = TrafficDataset(df, proc.feature_cols, "congestion", seq_len=8)
    labels = df["congestion"].values[ds.starts + 8]
    assert not np.isnan(labels).any()


def test_long_gap_stays_missing_and_no_window_touches_it(tmp_path):
    raw = _blank(_make_raw_frame(), list(range(200, 230)))
    proc = _processor(tmp_path, raw)
    df = proc.prepare_site_data(max_gap=4)
    seq_len = 8

    gap = df["Avg mph"].isna().to_numpy()
    assert gap.sum() == 30
    ds = TrafficDataset(df, proc.feature_cols, "congestion", seq_len=seq_len)
    known = ~df[proc.feature_cols].isna().any(axis=1).to_numpy()
    for start in ds.starts:
        assert known[start : start + seq_len].all()
        assert not gap[start + seq_len]
    # Rolling features reach 16 slots past the gap, so those windows go too.
    assert len(ds) < len(df) - seq_len - 30


def test_missing_rows_become_gaps_on_the_grid(tmp_path):
    raw = _make_raw_frame().drop(index=range(300, 310))
    proc = _processor(tmp_path, raw)
    df = proc.prepare_site_data(max_gap=4)

    steps = np.diff(df.index.values).astype("timedelta64[m]").astype(int)
    assert (steps == 15).all()
    assert df["Avg mph"].isna().sum() == 10


def test_slots_align_and_duplicates_keep_the_reading(tmp_path):
    raw = _make_raw_frame()
    # Some intervals end at :59 seconds; the same slot either way.
    raw.loc[50, "Time Period Ending"] = raw.loc[50, "Time Period Ending"][:6] + "59"
    # A repeated slot (as at the clock change), the blank copy first.
    blank = raw.loc[[60]].assign(**{"Avg mph": "", "Total Volume": ""})
    raw = pd.concat([raw.loc[:59], blank, raw.loc[60:]], ignore_index=True)
    proc = _processor(tmp_path, raw)
    df = proc.prepare_site_data()

    assert not df["Avg mph"].isna().any()
    assert df.index.is_unique
    assert len(df) == 500 - 15
