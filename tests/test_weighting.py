"""Class imbalance is corrected once, and the decision cut-off is tuned on validation."""

import numpy as np
import pytest

from traffic_congestion import Config, DataConfig, TrainConfig
from traffic_congestion.evaluate import tune_threshold


def test_default_config_weights_once():
    cfg = Config()
    assert cfg.train.use_class_weights
    assert not cfg.data.handle_imbalance


def test_sampler_and_loss_weights_together_are_rejected():
    with pytest.raises(ValueError, match="twice"):
        Config(data=DataConfig(handle_imbalance=True), train=TrainConfig(use_class_weights=True))


def test_sampler_alone_is_allowed():
    Config(data=DataConfig(handle_imbalance=True), train=TrainConfig(use_class_weights=False))


def test_default_loaders_do_not_resample(raw_parquet):
    from traffic_congestion import TrafficDataProcessor

    proc = TrafficDataProcessor(raw_parquet)
    proc.prepare_site_data()
    train_loader, *_ = proc.create_loaders_from_df(seq_len=8, batch_size=16)
    assert not hasattr(train_loader.sampler, "weights")


def test_tune_threshold_separates_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    t = tune_threshold(y, p)
    assert 0.3 < t <= 0.7
    assert ((p >= t).astype(int) == y).all()
