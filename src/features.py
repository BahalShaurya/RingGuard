"""Account-level behavioural and graph features, computed as of a time window.

`build_features(tables, start, end)` uses only transactions with start <= timestamp < end, so a
feature row never contains information from after `end`. Ground-truth columns are dropped from
the transactions before anything is computed.

Scored population: individual, merchant and business accounts that exist before `end`
(cash agents are infrastructure, not customers).

Run:  python -m src.features      (training-period features -> data/features_train.parquet)
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from src import schema as S
from src.graph import ordered_subgraph

DAY, HOUR = 86_400, 3_600
IST_OFFSET = 19_800
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
SCORED_TYPES = ["individual", "merchant", "business"]
BETWEENNESS_K = 256  # sampled sources for approximate betweenness (seeded, deterministic)


def to_secs(ts) -> pd.Series:
    return ((pd.to_datetime(pd.Series(ts)) - EPOCH).dt.total_seconds()).astype("int64")


def window(tx: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    tx = S.drop_ground_truth(tx).copy()
    tx["t"] = to_secs(tx[S.TIMESTAMP]).values
    lo = to_secs([start]).iloc[0] if start else -np.inf
    hi = to_secs([end]).iloc[0] if end else np.inf
    return tx[(tx["t"] >= lo) & (tx["t"] < hi)].reset_index(drop=True)


def _safe_div(a, b):
    return a / b.where(b > 0)


# ---------------------------------------------------------------------------- flow features
def flow_features(tx: pd.DataFrame, idx: pd.Index) -> pd.DataFrame:
    f = pd.DataFrame(index=idx)
    inn, out = tx.groupby(S.RECEIVER), tx.groupby(S.SENDER)
    f["in_count"] = inn.size()
    f["out_count"] = out.size()
    f["in_amount"] = inn[S.AMOUNT].sum()
    f["out_amount"] = out[S.AMOUNT].sum()
    f["in_amount_max"] = inn[S.AMOUNT].max()
    f["out_amount_max"] = out[S.AMOUNT].max()
    f["in_amount_mean"] = inn[S.AMOUNT].mean()
    f["out_amount_mean"] = out[S.AMOUNT].mean()
    f["in_unique_senders"] = inn[S.SENDER].nunique()
    f["out_unique_receivers"] = out[S.RECEIVER].nunique()
    f = f.fillna(0)
    f["pass_through_ratio"] = _safe_div(f["out_amount"], f["in_amount"]).clip(upper=10).fillna(0)
    f["net_flow_ratio"] = _safe_div(f["in_amount"] - f["out_amount"],
                                    f["in_amount"] + f["out_amount"]).fillna(0)
    f["fan_in_ratio"] = _safe_div(f["in_unique_senders"], f["in_count"]).fillna(0)

    def typed(direction, ttype):
        key = S.SENDER if direction == "out" else S.RECEIVER
        return tx[tx[S.TYPE] == ttype].groupby(key)[S.AMOUNT]

    f["cashout_count"] = typed("out", "CASH_OUT").size().reindex(idx).fillna(0)
    f["cashout_share"] = _safe_div(typed("out", "CASH_OUT").sum().reindex(idx).fillna(0),
                                   f["out_amount"]).fillna(0)
    f["salary_in_share"] = _safe_div(typed("in", "SALARY").sum().reindex(idx).fillna(0),
                                     f["in_amount"]).fillna(0)
    f["p2p_in_share"] = _safe_div(typed("in", "P2P").sum().reindex(idx).fillna(0),
                                  f["in_amount"]).fillna(0)
    f["p2m_out_share"] = _safe_div(typed("out", "P2M").sum().reindex(idx).fillna(0),
                                   f["out_amount"]).fillna(0)
    f["bill_count"] = typed("out", "BILL").size().reindex(idx).fillna(0)
    outs = tx[[S.SENDER, S.AMOUNT]]
    f["round_amount_share"] = ((outs[S.AMOUNT] % 100 == 0).groupby(outs[S.SENDER]).mean()
                               .reindex(idx).fillna(0))
    return f


# ---------------------------------------------------------------------------- timing features
def timing_features(tx: pd.DataFrame, accounts: pd.DataFrame, idx: pd.Index,
                    start_t: float, end_t: float) -> pd.DataFrame:
    f = pd.DataFrame(index=idx)

    # Hold time: for each outbound payment, seconds since the account's latest inbound payment.
    ev_in = (tx[[S.RECEIVER, "t"]].rename(columns={S.RECEIVER: "acct"})
             .assign(t_in=lambda d: d["t"]).sort_values(["t", "acct"], kind="mergesort"))
    ev_out = (tx[[S.SENDER, "t"]].rename(columns={S.SENDER: "acct"})
              .sort_values(["t", "acct"], kind="mergesort"))
    m = pd.merge_asof(ev_out, ev_in, on="t", by="acct", direction="backward")
    m["hold"] = m["t"] - m["t_in"]
    g = m.dropna(subset=["hold"]).groupby("acct")["hold"]
    f["hold_median_h"] = g.median() / HOUR
    f["hold_min_h"] = g.min() / HOUR
    f["out_within_1h_share"] = (m["hold"] < HOUR).groupby(m["acct"]).mean()
    f[["hold_median_h", "hold_min_h"]] = f[["hold_median_h", "hold_min_h"]].fillna(
        (end_t - start_t) / HOUR)  # never forwarded anything: hold = whole window
    f["out_within_1h_share"] = f["out_within_1h_share"].fillna(0)

    ev = pd.concat([ev_in[["acct", "t"]], ev_out[["acct", "t"]]]).sort_values(
        ["acct", "t"], kind="mergesort")
    day = ev["t"] // DAY
    f["active_days"] = day.groupby(ev["acct"]).nunique()
    per_day = ev.groupby([ev["acct"], day]).size()
    f["busiest_day_share"] = per_day.groupby(level=0).max() / ev.groupby("acct").size()

    created = to_secs(accounts.set_index("account_id")["created_at"]).reindex(idx)
    created.index = idx
    observed_from = pd.Series(np.maximum(created.values, start_t), index=idx)
    first = ev.groupby("acct")["t"].min().reindex(idx)
    f["account_age_days"] = (end_t - created) / DAY
    f["first_activity_delay_days"] = ((first - observed_from) / DAY).fillna((end_t - observed_from) / DAY)
    gaps = ev.groupby("acct")["t"].diff()
    f["max_gap_days"] = np.maximum(gaps.groupby(ev["acct"]).max().reindex(idx).fillna(0) / DAY,
                                   f["first_activity_delay_days"])
    f["new_account"] = (created >= start_t).astype(int) if np.isfinite(start_t) else 0

    hour_ist = ((ev_out["t"] + IST_OFFSET) % DAY) / HOUR
    f["night_out_share"] = (hour_ist < 6).groupby(ev_out["acct"]).mean()

    bucket = tx["t"] // (3 * DAY)
    f["max_senders_3d"] = tx.groupby([S.RECEIVER, bucket])[S.SENDER].nunique().groupby(level=0).max()
    f["max_receivers_3d"] = tx.groupby([S.SENDER, bucket])[S.RECEIVER].nunique().groupby(level=0).max()
    # Same, but only person-to-person transfers and cash-outs (shop/bill payments are not fan-out).
    p2p = tx[S.TYPE].isin(["P2P", "CASH_OUT"])
    f["max_p2p_receivers_3d"] = (tx[p2p].groupby([S.SENDER, bucket[p2p]])[S.RECEIVER].nunique()
                                 .groupby(level=0).max())
    return f.fillna(0)


# ---------------------------------------------------------------------------- device / ip features
def link_features(tx: pd.DataFrame, idx: pd.Index) -> pd.DataFrame:
    """Only devices/IPs actually seen in the window (the static registry would leak the future)."""
    f = pd.DataFrame(index=idx)
    for col, name in [(S.DEVICE, "device"), (S.IP, "ip")]:
        pairs = tx[[S.SENDER, col]].drop_duplicates()
        share = pairs.groupby(col)[S.SENDER].nunique()
        pairs = pairs.assign(share=pairs[col].map(share))
        f[f"n_{name}s"] = pairs.groupby(S.SENDER).size()
        f[f"{name}_share_max"] = pairs.groupby(S.SENDER)["share"].max()
        # Accounts reachable through a shared device / small (non-carrier) IP.
        small = pairs[pairs["share"] <= 10]
        nb = small.merge(small[[S.SENDER, col]], on=col, suffixes=("", "_nb"))
        nb = nb[nb[S.SENDER] != nb[f"{S.SENDER}_nb"]]
        f[f"{name}_neighbours"] = nb.groupby(S.SENDER)[f"{S.SENDER}_nb"].nunique()
    top_ip = tx.groupby([S.SENDER, S.IP]).size().groupby(level=0).max()
    f["top_ip_share"] = top_ip / tx.groupby(S.SENDER).size()
    return f.fillna(0)


# ---------------------------------------------------------------------------- graph features
def graph_features(tx: pd.DataFrame, idx: pd.Index, base: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=idx)
    agg = tx.groupby([S.SENDER, S.RECEIVER], sort=True)[S.AMOUNT].sum().reset_index()
    g = nx.DiGraph()
    g.add_nodes_from(sorted(set(agg[S.SENDER]) | set(agg[S.RECEIVER]) | set(idx)))
    g.add_weighted_edges_from(agg.itertuples(index=False, name=None), weight="amount")

    f["pagerank"] = pd.Series(nx.pagerank(g, weight="amount"))
    u = ordered_subgraph(g.to_undirected(as_view=False), g.nodes)
    f["clustering"] = pd.Series(nx.clustering(u))
    f["betweenness"] = pd.Series(nx.betweenness_centrality(
        g, k=min(BETWEENNESS_K, g.number_of_nodes()), seed=0, normalized=True))

    # Reciprocity: share of counterparties that money flows to AND from (circular flows).
    edges = set(zip(agg[S.SENDER], agg[S.RECEIVER], strict=True))
    agg["back"] = [(r, s) in edges for s, r in zip(agg[S.SENDER], agg[S.RECEIVER], strict=True)]
    f["reciprocity"] = agg.groupby(S.SENDER)["back"].mean()
    # Amount-weighted: share of outgoing money that goes to someone who also pays me.
    f["reciprocal_amount_share"] = ((agg[S.AMOUNT] * agg["back"]).groupby(agg[S.SENDER]).sum()
                                    / agg.groupby(S.SENDER)[S.AMOUNT].sum())

    out_deg = pd.Series(dict(g.out_degree()))
    agg["succ_out_deg"] = agg[S.RECEIVER].map(out_deg)
    f["two_hop_out_reach"] = agg.groupby(S.SENDER)["succ_out_deg"].sum()

    # Neighbourhood: do my receivers/senders themselves pass money straight on / cash out?
    pt, cs = base["pass_through_ratio"], base["cashout_share"]
    w = agg[S.AMOUNT]
    for side, key, other in [("succ", S.SENDER, S.RECEIVER), ("pred", S.RECEIVER, S.SENDER)]:
        nb_pt = agg[other].map(pt).fillna(0)
        f[f"{side}_pass_through_wmean"] = (nb_pt * w).groupby(agg[key]).sum() / w.groupby(agg[key]).sum()
    # Circular flows: loops (A->B->C->A) among pass-through accounts. Restricting to accounts that
    # forward 80-125% of a meaningful inflow keeps ordinary friend loops out.
    cand = base.index[base["pass_through_ratio"].between(0.8, 1.25) & (base["in_amount"] >= 5_000)]
    cand_set = set(cand)
    strong = agg[(agg[S.AMOUNT] >= 2_000) & agg[S.SENDER].isin(cand_set) & agg[S.RECEIVER].isin(cand_set)]
    cg = nx.DiGraph()
    cg.add_nodes_from(sorted(cand_set))
    cg.add_edges_from(zip(strong[S.SENDER], strong[S.RECEIVER], strict=True))
    scc_size = {n: len(c) for c in nx.strongly_connected_components(cg) for n in c}
    f["pass_through_cycle_size"] = pd.Series(scc_size).where(lambda s: s >= 2, 0)
    f["succ_cashout_wmean"] =((agg[S.RECEIVER].map(cs).fillna(0) * w).groupby(agg[S.SENDER]).sum()
                               / w.groupby(agg[S.SENDER]).sum())
    return f.reindex(idx).fillna(0)


# ---------------------------------------------------------------------------- rules
RULES = {
    # name: (description, function of the feature frame). Thresholds are fixed domain priors,
    # written before looking at any results, and never tuned on the test period.
    "R1_rapid_pass_through": ("forwards 80-120% of inflow, mostly within 1h of receiving",
                              lambda f: f.pass_through_ratio.between(0.8, 1.2)
                              & (f.out_within_1h_share >= 0.5) & (f.in_amount >= 10_000)),
    "R2_fan_in": ("non-merchant receiving from >=6 distinct senders in a 3-day bucket",
                  lambda f: (f.max_senders_3d >= 6) & (f.is_merchant == 0) & (f.is_business == 0)),
    "R3_fan_out": ("P2P/cash-out to >=4 distinct receivers in a 3-day bucket, passing on >=70%",
                   lambda f: (f.max_p2p_receivers_3d >= 4) & (f.pass_through_ratio >= 0.7)),
    "R4_short_hold": ("median hold time under 2h over at least 3 outbound payments",
                      lambda f: (f.hold_median_h < 2) & (f.out_count >= 3)),
    "R5_cash_out_heavy": ("individual sending >=50% of outflow to cash-out",
                          lambda f: (f.cashout_share >= 0.5) & (f.is_merchant == 0) & (f.is_business == 0)),
    "R6_shared_device": ("a device used by >=3 accounts",
                         lambda f: f.device_share_max >= 3),
    "R7_dormant_burst": ("silent >=30 days, then >=50% of activity on one day",
                         lambda f: (f.max_gap_days >= 30) & (f.busiest_day_share >= 0.5)),
    "R8_circular": ("on a money loop (>=3 accounts) made only of pass-through accounts",
                    lambda f: f.pass_through_cycle_size >= 3),
}


def apply_rules(f: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame({name: fn(f).astype(int) for name, (_, fn) in RULES.items()}, index=f.index)
    r["rules_fired"] = r.sum(axis=1)
    return r


# ---------------------------------------------------------------------------- assembly
def build_features(tables: dict, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    accounts = tables["accounts"]
    tx = window(tables["transactions"], start, end)
    start_t = to_secs([start]).iloc[0] if start else float(tx["t"].min())
    end_t = to_secs([end]).iloc[0] if end else float(tx["t"].max() + 1)
    created = to_secs(accounts["created_at"])
    pop = accounts[accounts["account_type"].isin(SCORED_TYPES) & (created.values < end_t)]
    idx = pd.Index(sorted(pop["account_id"]), name="account_id")

    flow = flow_features(tx, idx)
    f = pd.concat([flow,
                   timing_features(tx, accounts, idx, start_t, end_t),
                   link_features(tx, idx),
                   graph_features(tx, idx, flow)], axis=1)
    types = pop.set_index("account_id")["account_type"].reindex(idx)
    f["is_merchant"] = (types == "merchant").astype(int)
    f["is_business"] = (types == "business").astype(int)
    f = f.astype(float)
    return pd.concat([f, apply_rules(f)], axis=1)


FEATURE_COLUMNS_EXCLUDE = set(RULES) | {"rules_fired"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURE_COLUMNS_EXCLUDE and not c.startswith("gt_")
            and c not in ("label", "label_status")]


def attach_labels(feats: pd.DataFrame, tables: dict, end: str) -> pd.DataFrame:
    """label=1: mule whose ring had started before `end` (knowable then).
    label_status='future_mule': mule whose ring starts later; at `end` it looks legit."""
    acc = tables["accounts"].set_index("account_id")
    ring_start = tables["rings"].set_index("ring_id")["first_txn"]
    mule = acc[S.GT_IS_MULE].reindex(feats.index).fillna(0).astype(int)
    started = acc[S.GT_RING_ID].map(ring_start).reindex(feats.index) < end
    out = feats.copy()
    out["label"] = (mule.eq(1) & started.fillna(False)).astype(int)
    out["label_status"] = np.where(out["label"] == 1, "mule",
                                   np.where(mule.eq(1), "future_mule", "legit"))
    out[S.GT_ROLE] = acc[S.GT_ROLE].reindex(feats.index)
    out[S.GT_RING_ID] = acc[S.GT_RING_ID].reindex(feats.index)
    return out
