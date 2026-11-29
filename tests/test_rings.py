import networkx as nx
import pandas as pd

from src import db
from src.rings import cluster, ring_recall, suspicious_graph


def _tx(rows):
    df = pd.DataFrame(rows, columns=["sender_id", "receiver_id", "amount", "device_id"])
    df["txn_id"] = [f"T{i}" for i in range(len(df))]
    df["timestamp"] = "2026-04-01T00:00:00Z"
    df["type"] = "P2P"
    df["t"] = 0
    return df


def test_suspicious_graph_keeps_only_components_with_a_seed():
    tx = _tx([("A", "B", 100, "d1"), ("C", "D", 100, "d2"), ("E", "F", 100, "d3")])
    scores = pd.Series({"A": 0.9, "B": 0.2, "C": 0.2, "D": 0.2, "E": 0.01, "F": 0.9})
    g, seeds = suspicious_graph(tx, scores, seed_thr=0.5, grow_thr=0.1)
    assert seeds == {"A", "F"}
    assert set(g.nodes) == {"A", "B", "F"}  # C-D has no seed; E is below the grow threshold


def test_shared_device_links_accounts():
    tx = _tx([("A", "X", 10, "dev"), ("B", "Y", 10, "dev")])
    scores = pd.Series({"A": 0.9, "B": 0.9, "X": 0.0, "Y": 0.0})
    g, _ = suspicious_graph(tx, scores, 0.5, 0.5)
    assert g.has_edge("A", "B") and g["A"]["B"]["kind"] == "device"


def test_cluster_is_deterministic_and_splits_big_components():
    g = nx.Graph()
    for k in range(3):  # three dense cliques joined by single weak links -> one big component
        nodes = [f"N{k}{i}" for i in range(6)]
        g.add_edges_from(((u, v) for i, u in enumerate(nodes) for v in nodes[i + 1:]), weight=5.0)
    g.add_edge("N00", "N10", weight=0.1)
    g.add_edge("N10", "N20", weight=0.1)
    a, b = cluster(g), cluster(g)
    assert a == b
    assert len(a) == 3 and sorted(len(c) for c in a) == [6, 6, 6]


def test_ring_recall_full_partial_and_split():
    accounts = pd.DataFrame({
        "account_id": ["m1", "m2", "m3", "m4", "x"],
        "gt_is_mule": [1, 1, 1, 1, 0],
        "gt_ring_id": ["R1", "R1", "R2", "R2", None],
    })
    rings = pd.DataFrame({"ring_id": ["R1", "R2"], "typology": ["a", "b"],
                          "first_txn": ["2026-04-01T00:00:00Z"] * 2, "victim_loss": [10.0, 30.0]})
    tables = {"accounts": accounts, "rings": rings}
    groups, kinds = [["m1", "m2", "x"], ["m3"]], ["ring", "single"]
    res = ring_recall(groups, kinds, tables, pd.Index(["m1", "m2", "m3", "m4", "x"]))
    pr = res["per_ring"].set_index("ring_id")
    assert pr.at["R1", "full_same_record"] and pr.at["R1", "partial"]
    assert not pr.at["R2", "full_any_record"] and pr.at["R2", "partial"]
    assert res["account_precision"] == 0.75


def test_db_round_trip(tmp_path):
    engine = db.get_engine(tmp_path / "t.db")
    db.reset_case_tables(engine)
    with db.session(engine) as s:
        r = db.Ring(ring_id="RG-0001", kind="ring", risk_score=0.9, max_score=0.95, n_members=2,
                    total_amount=100.0, cash_out_amount=50.0, inbound_external_amount=80.0,
                    n_victims_est=3, n_shared_devices=1, first_txn=None, last_txn=None)
        r.members.append(db.RingMember(account_id="A1", score=0.9))
        s.add(r)
        s.add(db.Case(case_id="CASE-0001", ring_id="RG-0001", priority=1))
        s.commit()
    with db.session(engine) as s:
        got = s.get(db.Ring, "RG-0001")
        assert got.members[0].account_id == "A1"
        assert s.get(db.Case, "CASE-0001").status == "open"
