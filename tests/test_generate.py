import pandas as pd

from src import schema as S
from src.generate import GenConfig, Generator, frame_hash
from tests.conftest import SMALL


def test_shared_schema_columns_first_and_exact(frames):
    assert list(frames["transactions"].columns[:6]) == S.SHARED_COLUMNS


def test_labels_are_all_gt_prefixed(frames):
    tx = frames["transactions"]
    assert set(S.drop_ground_truth(tx).columns) == set(S.SHARED_COLUMNS + [S.DEVICE, S.IP])


def test_txn_ids_unique_and_types_valid(frames):
    tx = frames["transactions"]
    assert tx[S.TXN_ID].is_unique
    assert set(tx[S.TYPE]) <= set(S.TXN_TYPES)
    assert (tx[S.AMOUNT] > 0).all()


def test_timestamps_iso_utc_sorted_and_in_period(frames, small_cfg):
    ts = frames["transactions"][S.TIMESTAMP]
    assert ts.str.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$").all()
    parsed = pd.to_datetime(ts)
    assert parsed.is_monotonic_increasing
    start = pd.Timestamp(small_cfg.start, tz="UTC")
    assert parsed.min() >= start
    assert parsed.max() < start + pd.Timedelta(days=small_cfg.days)


def test_same_seed_is_byte_identical(frames, small_cfg):
    again = Generator(small_cfg).run()
    for name, df in frames.items():
        assert frame_hash(df) == frame_hash(again[name]), name


def test_different_seed_differs(frames):
    other = Generator(GenConfig(**{**SMALL, "seed": 7})).run()
    assert frame_hash(other["transactions"]) != frame_hash(frames["transactions"])


def test_every_typology_injected_with_victims_and_fraud(frames, small_cfg):
    rings = frames["rings"]
    assert sorted(rings["typology"].unique()) == sorted(S.TYPOLOGIES)
    assert (rings.groupby("typology").size() == small_cfg.rings_per_typology).all()
    assert (rings["n_victims"] > 0).all()
    assert (rings["n_fraud_txns"] > 0).all()


def test_fraud_txns_only_touch_ring_members_or_cash_agents(frames):
    tx, acc, members = frames["transactions"], frames["accounts"], frames["ring_members"]
    fraud = tx[tx[S.GT_IS_FRAUD] == 1]
    allowed = set(members["account_id"]) | set(acc.loc[acc.account_type == "cash_agent",
                                                       "account_id"])
    assert set(fraud[S.SENDER]) <= allowed
    assert set(fraud[S.RECEIVER]) <= allowed
    # every fraud txn has a ring id that matches its typology
    ring_typ = dict(zip(frames["rings"]["ring_id"], frames["rings"]["typology"], strict=True))
    assert (fraud[S.GT_RING_ID].map(ring_typ) == fraud[S.GT_TYPOLOGY]).all()


def test_dormant_mules_silent_before_ring(frames):
    tx, acc = frames["transactions"], frames["accounts"]
    first_seen = pd.concat([
        tx[[S.SENDER, S.TIMESTAMP]].rename(columns={S.SENDER: "a"}),
        tx[[S.RECEIVER, S.TIMESTAMP]].rename(columns={S.RECEIVER: "a"}),
    ]).groupby("a")[S.TIMESTAMP].min()
    rings = frames["rings"].set_index("ring_id")
    dormant = acc[(acc[S.GT_TYPOLOGY] == "dormant_then_active") & (acc[S.GT_IS_MULE] == 1)]
    # Each dormant ring has sleepers plus exactly one non-dormant exit mule (with camouflage).
    for rid, members in dormant.groupby(S.GT_RING_ID):
        early = [a for a in members["account_id"] if first_seen[a] < rings.loc[rid, "first_txn"]]
        assert len(early) <= 1, (rid, early)
        assert len(members) - len(early) >= 3


def test_look_alikes_present(frames):
    roles = set(frames["accounts"][S.GT_ROLE])
    assert {"shopkeeper", "trader", "chit_organizer", "remitter", "family_member",
            "dormant_legit"} <= roles


def test_evasion_changes_only_how_rings_move_money(frames):
    from src.adversarial import legit_fingerprint
    base_cfg = GenConfig(**SMALL)
    # Long delays from early on push many forwards past the period end: the hardest case for
    # keeping the main random stream (and so the legit world) unchanged.
    ev = Generator(GenConfig(**{**SMALL, "evasion_delay_h": 96.0, "evasion_split": 4,
                                "evasion_hops": 2, "evasion_from_day": 5})).run()
    assert legit_fingerprint(ev["transactions"]).equals(legit_fingerprint(frames["transactions"]))
    vic = lambda f: f["ring_members"][f["ring_members"].role == "victim"].reset_index(drop=True)  # noqa: E731
    assert vic(ev).equals(vic(frames))
    hops = ev["accounts"][ev["accounts"][S.GT_ROLE] == "mule_hop"]
    assert len(hops) > 0 and (hops[S.GT_IS_MULE] == 1).all()
    # original account ids are untouched: every baseline account still exists unchanged
    base_acc = frames["accounts"].set_index("account_id")
    ev_acc = ev["accounts"].set_index("account_id").loc[base_acc.index]
    pd.testing.assert_frame_equal(base_acc, ev_acc)
    # evaded rings move money in more, smaller payments
    assert ev["transactions"][S.GT_IS_FRAUD].sum() > frames["transactions"][S.GT_IS_FRAUD].sum()
    assert base_cfg.evasion_hops == 0
