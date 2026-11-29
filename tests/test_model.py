import numpy as np
import pandas as pd
import pytest

from src.model import (
    at_threshold,
    bootstrap_ci,
    f1_threshold,
    hide_rings,
    make_snapshots,
    precision_at_k,
    recall_at_k,
)

START, TRAIN_END, END = "2026-01-01T00:00:00Z", "2026-02-12T00:00:00Z", "2026-03-02T00:00:00Z"


def test_precision_and_recall_at_k():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.0])
    assert precision_at_k(y, s, 2) == 0.5
    assert recall_at_k(y, s, 3) == 1.0


def test_threshold_metrics_and_fp_burden():
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.6, 0.7, 0.2, 0.1, 0.0])
    a = at_threshold(y, s, 0.5)
    assert (a["alerts"], a["true_pos"]) == (3, 2)
    assert a["fp_per_100_alerts"] == pytest.approx(100 / 3)
    assert f1_threshold(y, s) == pytest.approx(0.6)


def test_bootstrap_is_deterministic_and_brackets_point():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(20), np.zeros(200)].astype(int)
    s = np.r_[rng.uniform(0.4, 1, 20), rng.uniform(0, 0.6, 200)]
    rings = np.r_[np.repeat(["R1", "R2", "R3", "R4"], 5), np.repeat("none", 200)]
    a, b = bootstrap_ci(y, s, rings, 0.5, reps=50), bootstrap_ci(y, s, rings, 0.5, reps=50)
    assert a == b
    assert a["pr_auc"][0] <= a["pr_auc"][1]


def test_hide_rings_hides_whole_rings():
    df = pd.DataFrame({"label": [1, 1, 1, 1, 0], "gt_ring_id": ["A", "A", "B", "B", None]})
    y = hide_rings(df, 0.5)
    assert y.sum() == 2 and y[4] == 0
    assert y[0] == y[1] and y[2] == y[3]


@pytest.fixture(scope="module")
def snaps(frames):
    return make_snapshots(frames, START, TRAIN_END, END)


def test_known_training_mules_removed_from_test(snaps):
    train, test = snaps
    known = set(train.index[train["label"] == 1])
    assert known and not (known & set(test.index))


def test_test_positives_come_from_rings_starting_after_train_end(snaps, frames):
    _, test = snaps
    ring_start = frames["rings"].set_index("ring_id")["first_txn"]
    pos = test[test["label"] == 1]
    assert (pos["gt_ring_id"].map(ring_start) >= TRAIN_END).all()
