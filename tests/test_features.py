import numpy as np
import pandas as pd
import pytest

from src import schema as S
from src.features import RULES, attach_labels, build_features, feature_columns

END = "2026-02-10T00:00:00Z"


@pytest.fixture(scope="module")
def feats(frames):
    return build_features(frames, end=END)


def test_about_forty_features_and_all_rules(feats):
    cols = feature_columns(feats)
    assert 40 <= len(cols) <= 60
    assert set(RULES) <= set(feats.columns)
    assert np.isfinite(feats[cols].to_numpy()).all()


def test_no_future_leak(frames, feats):
    """Deleting or scrambling everything after END must not change any feature."""
    tx = frames["transactions"]
    future = pd.to_datetime(tx[S.TIMESTAMP]) >= pd.Timestamp(END)
    scrambled = tx.copy()
    scrambled.loc[future, S.AMOUNT] = scrambled.loc[future, S.AMOUNT] * 7 + 1
    scrambled.loc[future, S.RECEIVER] = scrambled.loc[future, S.SENDER].values[::-1]
    again = build_features({**frames, "transactions": scrambled}, end=END)
    pd.testing.assert_frame_equal(feats, again)


def test_labels_not_used(frames, feats):
    """Shuffling every gt_* column must not change any feature."""
    tx = frames["transactions"].copy()
    rng = np.random.default_rng(0)
    for c in [c for c in tx.columns if c.startswith("gt_")]:
        tx[c] = rng.permutation(tx[c].to_numpy())
    again = build_features({**frames, "transactions": tx}, end=END)
    pd.testing.assert_frame_equal(feats, again)


def test_deterministic(frames, feats):
    pd.testing.assert_frame_equal(feats, build_features(frames, end=END))


def test_population_excludes_cash_agents_and_unopened_accounts(frames, feats):
    acc = frames["accounts"].set_index("account_id")
    assert not (acc.loc[feats.index, "account_type"] == "cash_agent").any()
    assert (pd.to_datetime(acc.loc[feats.index, "created_at"]) < pd.Timestamp(END)).all()


def test_future_mules_not_labelled_positive(frames, feats):
    df = attach_labels(feats, frames, END)
    ring_start = frames["rings"].set_index("ring_id")["first_txn"]
    pos = df[df["label"] == 1]
    assert (pos[S.GT_RING_ID].map(ring_start) < END).all()
    assert set(df["label_status"]) <= {"mule", "future_mule", "legit"}


def test_pass_through_ratio_matches_hand_count(frames, feats):
    tx = frames["transactions"]
    tx = tx[pd.to_datetime(tx[S.TIMESTAMP]) < pd.Timestamp(END)]
    aid = feats.index[feats["in_amount"] > 0][0]
    expected = tx.loc[tx[S.SENDER] == aid, S.AMOUNT].sum() / tx.loc[tx[S.RECEIVER] == aid, S.AMOUNT].sum()
    assert feats.loc[aid, "pass_through_ratio"] == pytest.approx(min(expected, 10))
