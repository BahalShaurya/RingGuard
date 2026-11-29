import networkx as nx
import pandas as pd

from src import schema as S
from src.graph import build_link_graph, build_money_graph, ordered_subgraph


def test_money_graph_totals_match_transactions(frames):
    tx, acc = frames["transactions"], frames["accounts"]
    g = build_money_graph(tx, acc)
    assert g.number_of_nodes() == len(acc)
    assert sum(d["count"] for *_, d in g.edges(data=True)) == len(tx)
    assert round(sum(d["amount"] for *_, d in g.edges(data=True)), 2) == round(tx[S.AMOUNT].sum(), 2)


def test_cutoff_excludes_future(frames):
    tx, acc = frames["transactions"], frames["accounts"]
    cutoff = "2026-02-01T00:00:00Z"
    g = build_money_graph(tx, acc, cutoff=cutoff)
    assert all(d["last"] < cutoff for *_, d in g.edges(data=True))
    n_before = (pd.to_datetime(tx[S.TIMESTAMP]) < pd.Timestamp(cutoff)).sum()
    assert sum(d["count"] for *_, d in g.edges(data=True)) == n_before


def test_link_graph_is_bipartite_accounts_vs_devices_ips(frames):
    g = build_link_graph(frames["transactions"], frames["accounts"], frames["account_devices"])
    for u, v in g.edges():
        kinds = {g.nodes[u]["kind"], g.nodes[v]["kind"]}
        assert "account" in kinds and len(kinds) == 2


def test_shared_device_ring_members_are_linked(frames):
    g = build_link_graph(frames["transactions"], frames["accounts"], frames["account_devices"])
    acc = frames["accounts"]
    ring = acc[acc[S.GT_TYPOLOGY] == "shared_device_cluster"].groupby(S.GT_RING_ID)
    for _, members in ring:
        ids = list(members["account_id"])
        # all members of a shared-device ring are within 2 hops (account-device-account)
        sub = ordered_subgraph(g, ids + [n for a in ids for n in g.neighbors(a)
                                         if g.nodes[n]["kind"] == "device"])
        assert nx.is_connected(sub)


def test_ordered_subgraph_is_sorted_copy(frames):
    g = build_money_graph(frames["transactions"], frames["accounts"])
    nodes = list(g.nodes)[::7][::-1]
    h = ordered_subgraph(g, nodes)
    assert list(h.nodes) == sorted(nodes)
    assert not nx.is_frozen(h)
    h.add_node("new")  # a real copy, not a view
    assert "new" not in g
