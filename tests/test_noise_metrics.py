import numpy as np
import pytest

from wbjtt.metrics import group_metrics
from wbjtt.noise import flip_labels


def test_flip_count_and_mask():
    labels = np.array([0, 1] * 50)
    noisy, is_flipped = flip_labels(labels, 0.1, seed=3)
    assert is_flipped.sum() == 10
    assert (noisy[is_flipped] != labels[is_flipped]).all()
    assert (noisy[~is_flipped] == labels[~is_flipped]).all()


def test_flip_is_deterministic_per_seed():
    labels = np.zeros(1000, dtype=int)
    a, _ = flip_labels(labels, 0.05, seed=1)
    b, _ = flip_labels(labels, 0.05, seed=1)
    c, _ = flip_labels(labels, 0.05, seed=2)
    assert (a == b).all() and (a != c).any()


def test_zero_rate_is_identity():
    labels = np.array([0, 1, 1, 0])
    noisy, is_flipped = flip_labels(labels, 0.0, seed=0)
    assert (noisy == labels).all() and not is_flipped.any()


def test_rejects_rate_at_half():
    with pytest.raises(ValueError):
        flip_labels(np.zeros(4, dtype=int), 0.5, seed=0)


def test_group_metrics():
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    preds = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    m = group_metrics(preds, labels, groups, train_group_counts=[3, 1, 0, 0])
    assert m["group_acc"]["landbird_water"] == 0.5
    assert m["worst_group_acc"] == 0.5
    assert m["mean_acc"] == 0.75
    assert m["weighted_acc"] == pytest.approx(0.75 * 1.0 + 0.25 * 0.5)


def test_group_metrics_ignores_absent_group():
    m = group_metrics([0, 1], [0, 0], [0, 1], train_group_counts=[1, 1, 1, 1])
    assert np.isnan(m["group_acc"]["waterbird_land"])
    assert m["worst_group_acc"] == 0.0
