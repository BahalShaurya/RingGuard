"""Build RingGuard's graphs from the transaction tables.

Two graphs, kept separate because they mean different things:
- money graph  (nx.DiGraph): account -> account, one edge per ordered pair, aggregated with
  total amount, count and first/last time. This is what flow features (PageRank, betweenness,
  pass-through) run on.
- link graph   (nx.Graph): account -- device and account -- ip, bipartite. Two accounts that
  touch the same device or IP are two hops apart. This is what shared-device features run on.

`cutoff` builds the graphs only from transactions strictly before a time, so features for a
training window never see the future.

Determinism: nodes and edges are inserted in sorted order, and `ordered_subgraph` builds a real
copy with sorted nodes instead of a NetworkX subgraph view (whose iteration order can follow
set order).

Run:  python -m src.graph      (prints a summary of the full-period graphs)
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

from src import schema as S

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_tables(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    names = ["transactions", "accounts", "account_devices", "rings", "ring_members"]
    return {n: pd.read_parquet(data_dir / f"{n}.parquet") for n in names}


def _before(tx: pd.DataFrame, cutoff: str | None) -> pd.DataFrame:
    if cutoff is None:
        return tx
    return tx[pd.to_datetime(tx[S.TIMESTAMP]) < pd.Timestamp(cutoff)]


def build_money_graph(tx: pd.DataFrame, accounts: pd.DataFrame,
                      cutoff: str | None = None) -> nx.DiGraph:
    tx = _before(tx, cutoff)
    g = nx.DiGraph()
    for row in accounts.sort_values("account_id").itertuples(index=False):
        g.add_node(row.account_id, kind="account", account_type=row.account_type)
    agg = (tx.groupby([S.SENDER, S.RECEIVER], sort=True)
             .agg(amount=(S.AMOUNT, "sum"), count=(S.TXN_ID, "size"),
                  first=(S.TIMESTAMP, "min"), last=(S.TIMESTAMP, "max"))
             .reset_index())
    for r in agg.itertuples(index=False):
        g.add_edge(r.sender_id, r.receiver_id, amount=float(r.amount), count=int(r.count),
                   first=r.first, last=r.last)
    return g


def build_link_graph(tx: pd.DataFrame, accounts: pd.DataFrame, account_devices: pd.DataFrame,
                     cutoff: str | None = None) -> nx.Graph:
    """Bipartite account--device / account--ip graph.

    With a cutoff, links come only from transactions before it: the account_devices registry is
    static (it already holds devices a ring only starts sharing later), so using it would leak the
    future. Without a cutoff (full-period analysis) the registry is merged in as well.
    """
    tx = _before(tx, cutoff)
    g = nx.Graph()
    for aid in sorted(accounts["account_id"]):
        g.add_node(aid, kind="account")

    seen = (tx.groupby([S.SENDER, S.DEVICE]).size().rename("count").reset_index()
              .rename(columns={S.SENDER: "account_id"}))
    parts = [seen] if cutoff is not None else [
        account_devices[["account_id", S.DEVICE]].assign(count=0), seen]
    dev_edges = (pd.concat(parts).groupby(["account_id", S.DEVICE], sort=True)["count"]
                   .sum().reset_index())
    ip_edges = (tx.groupby([S.SENDER, S.IP], sort=True).size().rename("count").reset_index()
                  .rename(columns={S.SENDER: "account_id"}))

    for node in sorted(set(dev_edges[S.DEVICE])):
        g.add_node(node, kind="device")
    for node in sorted(set(ip_edges[S.IP])):
        g.add_node(node, kind="ip")
    for r in dev_edges.itertuples(index=False):
        g.add_edge(r.account_id, r.device_id, kind="uses_device", count=int(r.count))
    for r in ip_edges.itertuples(index=False):
        g.add_edge(r.account_id, r.ip_id, kind="uses_ip", count=int(r.count))
    return g


def ordered_subgraph(g: nx.Graph, nodes) -> nx.Graph:
    """Independent copy of g induced on `nodes`, with nodes and edges in sorted order."""
    keep = sorted(set(nodes) & set(g.nodes))
    keep_set = set(keep)
    h = g.__class__()
    for n in keep:
        h.add_node(n, **g.nodes[n])
    for u in keep:
        nbrs = g.successors(u) if g.is_directed() else g.neighbors(u)
        for v in sorted(nbrs):
            if v in keep_set and (g.is_directed() or u <= v):
                h.add_edge(u, v, **g.edges[u, v])
    return h


def summarize(money: nx.DiGraph, link: nx.Graph, accounts: pd.DataFrame) -> str:
    mule = dict(zip(accounts["account_id"], accounts[S.GT_IS_MULE], strict=True))
    kinds = pd.Series(dict(link.nodes(data="kind"))).value_counts()
    edge_kinds = pd.Series([d["kind"] for _, _, d in link.edges(data=True)]).value_counts()
    wcc = sorted((len(c) for c in nx.weakly_connected_components(money)), reverse=True)

    def shared_neighbours(kind: str) -> pd.Series:
        counts = {}
        for n, k in link.nodes(data="kind"):
            if k == kind:
                counts[n] = link.degree(n)
        return pd.Series(counts)

    dev_deg, ip_deg = shared_neighbours("device"), shared_neighbours("ip")
    # Accounts that share at least one device with another account, split by label.
    sharers = {a for d in dev_deg[dev_deg > 1].index for a in link.neighbors(d)}
    share_by_label = pd.Series({a: mule[a] for a in sharers}).value_counts()
    n_mules = sum(mule.values())

    lines = [
        "Money graph (account -> account, aggregated)",
        f"  nodes: {money.number_of_nodes():,}   edges: {money.number_of_edges():,}",
        f"  weakly connected components: {len(wcc):,}   largest: {wcc[0]:,}   "
        f"isolated accounts: {sum(1 for s in wcc if s == 1):,}",
        f"  total amount on edges: INR {sum(d['amount'] for *_, d in money.edges(data=True)):,.0f}",
        "",
        "Link graph (account -- device / ip)",
        "  nodes by kind:  " + ", ".join(f"{k}={v:,}" for k, v in kinds.items()),
        "  edges by kind:  " + ", ".join(f"{k}={v:,}" for k, v in edge_kinds.items()),
        f"  devices used by >1 account: {(dev_deg > 1).sum():,}   max accounts on one device: "
        f"{dev_deg.max()}",
        f"  ips used by >1 account: {(ip_deg > 1).sum():,}   max accounts on one ip: {ip_deg.max()}",
        f"  accounts sharing a device: {len(sharers):,}  "
        f"(mules {share_by_label.get(1, 0):,} of {n_mules:,}, legit {share_by_label.get(0, 0):,})",
    ]
    return "\n".join(lines)


def main() -> None:
    t = load_tables()
    money = build_money_graph(t["transactions"], t["accounts"])
    link = build_link_graph(t["transactions"], t["accounts"], t["account_devices"])
    print(summarize(money, link, t["accounts"]))


if __name__ == "__main__":
    main()
