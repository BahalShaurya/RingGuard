"""Phase 5: group flagged accounts into rings, write ring records to SQLite, measure ring recall.

1. Seeds  = test accounts with XGBoost score >= the F1 threshold (chosen on training).
   Growers = accounts with score >= the lower "grow" threshold (90% recall on training OOF).
2. Suspicious graph: seeds + growers, linked by money between them or by a shared device
   (devices used by <= 10 accounts; carrier-grade IPs are ignored because thousands share them).
   Components that contain no seed are dropped.
3. Components larger than LOUVAIN_MIN are split with seeded Louvain. Lone seeds become
   "single" cases.
4. Ring records (risk, money moved, estimated victims, timeline) go to data/ringguard.db.
5. Ring-level recall is measured against ground-truth rings that start in the test period.

Run:  python -m src.rings      (after python -m src.model)
"""
from __future__ import annotations

import json
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd

from src import audit, db
from src import schema as S
from src.features import RULES, window
from src.graph import DATA_DIR, load_tables, ordered_subgraph
from src.model import MODELS, REPORTS, window_days
from src.splits import DATA_END, TRAIN_END

LOUVAIN_MIN = 12
DEVICE_MAX_ACCOUNTS = 10
VICTIM_LOOKBACK = 3 * 86_400


def test_window_start() -> str:
    return (pd.Timestamp(DATA_END) - window_days()).strftime("%Y-%m-%dT%H:%M:%SZ")


def suspicious_graph(tx: pd.DataFrame, scores: pd.Series, seed_thr: float,
                     grow_thr: float) -> tuple[nx.Graph, set]:
    cand = set(scores.index[scores >= min(seed_thr, grow_thr)])
    seeds = set(scores.index[scores >= seed_thr])
    g = nx.Graph()
    g.add_nodes_from(sorted(cand))

    money = tx[tx[S.SENDER].isin(cand) & tx[S.RECEIVER].isin(cand)]
    agg = money.groupby([S.SENDER, S.RECEIVER], sort=True)[S.AMOUNT].sum()
    for (u, v), amt in agg.items():
        if u == v:
            continue
        w = float(np.log1p(amt))
        if g.has_edge(u, v):
            g[u][v]["weight"] += w
        else:
            g.add_edge(u, v, weight=w, kind="money")

    pairs = tx[[S.SENDER, S.DEVICE]].drop_duplicates()
    share = pairs.groupby(S.DEVICE)[S.SENDER].nunique()
    small = pairs[pairs[S.DEVICE].map(share) <= DEVICE_MAX_ACCOUNTS]
    small = small[small[S.SENDER].isin(cand)]
    for _dev, accts in small.groupby(S.DEVICE, sort=True)[S.SENDER]:
        accts = sorted(accts)
        for i, u in enumerate(accts):
            for v in accts[i + 1:]:
                if g.has_edge(u, v):
                    g[u][v]["weight"] += 3.0
                else:
                    g.add_edge(u, v, weight=3.0, kind="device")

    keep = set()
    for comp in nx.connected_components(g):
        if comp & seeds:
            keep |= comp
    return ordered_subgraph(g, keep), seeds


def cluster(g: nx.Graph) -> list[list[str]]:
    """Connected components; big ones split by seeded Louvain. Deterministic order."""
    groups = []
    for comp in sorted((sorted(c) for c in nx.connected_components(g)), key=lambda c: c[0]):
        if len(comp) > LOUVAIN_MIN:
            sub = ordered_subgraph(g, comp)
            parts = nx.community.louvain_communities(sub, weight="weight", seed=0, resolution=1.0)
            groups.extend(sorted(sorted(p) for p in parts))
        else:
            groups.append(comp)
    return sorted(groups, key=lambda c: c[0])


def ring_record(rid: str, members: list[str], tx: pd.DataFrame, scores: pd.Series,
                feats: pd.DataFrame, acc_type: pd.Series) -> tuple[dict, pd.DataFrame]:
    mset = set(members)
    s_in, r_in = tx[S.SENDER].isin(mset), tx[S.RECEIVER].isin(mset)
    flows = tx[s_in | r_in].copy()
    flows["flow"] = np.select(
        [s_in[flows.index] & r_in[flows.index],
         s_in[flows.index] & (flows[S.TYPE] == "CASH_OUT"),
         r_in[flows.index]],
        ["internal", "cash_out", "inbound_external"], default="outbound_external")
    # Anchor the ring's active window on the most suspicious evidence available:
    # money moving between members > fast forwards (within 1h of an inflow) > cash-outs.
    anchors = flows[flows["flow"] == "internal"]
    if anchors.empty:
        ins = flows.loc[flows["flow"] == "inbound_external", "t"].to_numpy()
        outs = flows[flows["flow"].isin(["cash_out", "outbound_external"])]
        if len(ins):
            prev_in = np.searchsorted(np.sort(ins), outs["t"].to_numpy(), side="right") - 1
            gap = outs["t"].to_numpy() - np.where(prev_in >= 0, np.sort(ins)[prev_in.clip(0)], -np.inf)
            anchors = outs[gap < 3_600]
    if anchors.empty:
        anchors = flows[flows["flow"] == "cash_out"]
    if anchors.empty:
        anchors = flows
    lo, hi = anchors["t"].min() - VICTIM_LOOKBACK, anchors["t"].max() + 86_400
    timeline = flows[flows["t"].between(lo, hi)]
    core = timeline[timeline["flow"].isin(["internal", "cash_out"])]
    inbound = timeline[timeline["flow"] == "inbound_external"]
    inbound = inbound[inbound[S.SENDER].map(acc_type) == "individual"]

    pairs = tx[s_in][[S.SENDER, S.DEVICE]].drop_duplicates()
    shared_devs = int((pairs.groupby(S.DEVICE)[S.SENDER].nunique() >= 2).sum())
    member_rules = {m: [r for r in RULES if feats.at[m, r] == 1] for m in members}
    rule_counts = Counter(r for rs in member_rules.values() for r in rs)
    sc = scores.reindex(members)
    rec = {
        "ring_id": rid, "kind": "ring" if len(members) > 1 else "single",
        "risk_score": float(sc.mean()), "max_score": float(sc.max()), "n_members": len(members),
        "total_amount": float(core[S.AMOUNT].sum()),
        "cash_out_amount": float(core.loc[core["flow"] == "cash_out", S.AMOUNT].sum()),
        "inbound_external_amount": float(inbound[S.AMOUNT].sum()),
        "n_victims_est": int(inbound[S.SENDER].nunique()), "n_shared_devices": shared_devs,
        "first_txn": timeline[S.TIMESTAMP].min() if len(timeline) else None,
        "last_txn": timeline[S.TIMESTAMP].max() if len(timeline) else None,
        "top_rules": ", ".join(f"{r} x{n}" for r, n in rule_counts.most_common(4)),
        "_member_rules": member_rules,
    }
    return rec, timeline.assign(ring_id=rid)


def ring_recall(groups: list[list[str]], kinds: list[str], tables: dict,
                test_index: pd.Index) -> dict:
    acc = tables["accounts"].set_index("account_id")
    rings = tables["rings"].set_index("ring_id")
    test_rings = rings[rings["first_txn"] >= TRAIN_END]
    where = {a: i for i, g in enumerate(groups) for a in g}
    rows = []
    for rid in sorted(test_rings.index):
        mules = sorted(acc.index[(acc[S.GT_RING_ID] == rid) & (acc[S.GT_IS_MULE] == 1)])
        mules = [m for m in mules if m in test_index]
        hit = [where[m] for m in mules if m in where]
        in_rings = [where[m] for m in mules if m in where and kinds[where[m]] == "ring"]
        rows.append({
            "ring_id": rid, "typology": test_rings.at[rid, "typology"], "n_mules": len(mules),
            "mules_found": len(hit),
            "full_same_record": bool(mules) and len(hit) == len(mules) and len(set(hit)) == 1,
            "full_any_record": bool(mules) and len(hit) == len(mules),
            "partial": len(hit) > 0,
            "found_in_multi_account_ring": len(in_rings) > 0,
            "victim_loss": float(test_rings.at[rid, "victim_loss"]),
        })
    per_ring = pd.DataFrame(rows)

    mule = acc[S.GT_IS_MULE]
    rec_rows = []
    for g, k in zip(groups, kinds, strict=True):
        frac = float(mule.reindex(g).fillna(0).mean())
        rec_rows.append({"kind": k, "n": len(g), "mule_frac": frac, "true_ring": frac >= 0.5})
    recs = pd.DataFrame(rec_rows)
    members = [a for g in groups for a in g]
    return {"per_ring": per_ring, "records": recs,
            "account_precision": float(mule.reindex(members).fillna(0).mean()),
            "accounts_flagged": len(members)}


def main() -> None:
    tables = load_tables()
    meta = json.loads((MODELS / "xgb_meta.json").read_text())
    scored = pd.read_parquet(DATA_DIR / "scores_test.parquet")
    feats = pd.read_parquet(DATA_DIR / "snap_test.parquet")
    scores = scored["score_xgboost"]
    tx = window(tables["transactions"], test_window_start(), DATA_END)
    acc_type = tables["accounts"].set_index("account_id")["account_type"]

    g, seeds = suspicious_graph(tx, scores, meta["threshold"], meta["grow_threshold"])
    groups = cluster(g)
    order = sorted(range(len(groups)),
                   key=lambda i: (-float(scores.reindex(groups[i]).mean()), groups[i][0]))
    groups = [groups[i] for i in order]

    engine = db.get_engine()
    db.reset_case_tables(engine)
    records = []
    with db.session(engine) as s:
        for i, members in enumerate(groups, start=1):
            rid = f"RG-{i:04d}"
            rec, timeline = ring_record(rid, members, tx, scores, feats, acc_type)
            member_rules = rec.pop("_member_rules")
            ring = db.Ring(**rec)
            for m in members:
                ring.members.append(db.RingMember(account_id=m, score=float(scores[m]),
                                                  rules_fired=", ".join(member_rules[m])))
            s.add(ring)
            s.add(db.Case(case_id=f"CASE-{i:04d}", ring_id=rid, priority=i))
            for r in timeline.sort_values([S.TIMESTAMP, S.TXN_ID]).itertuples(index=False):
                s.add(db.RingTxn(ring_id=rid, txn_id=r.txn_id, timestamp=r.timestamp,
                                 sender_id=r.sender_id, receiver_id=r.receiver_id,
                                 amount=float(r.amount), type=r.type, flow=r.flow))
            records.append(rec)
        audit.append(s, actor="system", action="cases_rebuilt", entity_type="pipeline",
                     entity_id="rings", payload={"records": len(records),
                                                 "seed_threshold": meta["threshold"],
                                                 "grow_threshold": meta["grow_threshold"]})
        s.commit()

    kinds = [r["kind"] for r in records]
    res = ring_recall(groups, kinds, tables, scored.index)
    write_report(res, records, g, seeds, meta)


def write_report(res: dict, records: list[dict], g: nx.Graph, seeds: set, meta: dict) -> None:
    pr, recs = res["per_ring"], res["records"]
    n = len(pr)
    rings_only = recs[recs["kind"] == "ring"]
    metrics = {
        "test_rings": n,
        "full_same_record": int(pr["full_same_record"].sum()),
        "full_any_record": int(pr["full_any_record"].sum()),
        "partial": int(pr["partial"].sum()),
        "found_in_multi_account_ring": int(pr["found_in_multi_account_ring"].sum()),
        "records": len(recs), "multi_account_rings": len(rings_only),
        "singles": int((recs["kind"] == "single").sum()),
        "ring_record_precision": float(rings_only["true_ring"].mean()) if len(rings_only) else None,
        "account_precision_in_records": res["account_precision"],
        "accounts_in_records": res["accounts_flagged"],
        "victim_loss_partially_recovered_share": float(pr.loc[pr["partial"], "victim_loss"].sum()
                                                       / pr["victim_loss"].sum()),
    }
    (REPORTS / "phase5_ring_metrics.json").write_text(json.dumps(metrics, indent=2), newline="\n")
    by_typ = pr.groupby("typology").agg(rings=("ring_id", "size"), mules=("n_mules", "sum"),
                                        found=("mules_found", "sum"),
                                        full=("full_same_record", "sum"), partial=("partial", "sum"))
    top = pd.DataFrame(records)[["ring_id", "kind", "n_members", "risk_score", "total_amount",
                                 "n_victims_est", "n_shared_devices", "first_txn", "top_rules"]].head(12)

    def pct(k):
        return f"{metrics[k]} of {n} ({metrics[k] / n:.0%})"

    lines = [
        "# Phase 5: ring clustering and ring-level recall (test period)",
        "",
        "Generated by `python -m src.rings`. Do not edit by hand.",
        "",
        f"- Seed threshold {meta['threshold']:.3f} (F1 on train OOF), grow threshold "
        f"{meta['grow_threshold']:.3f} (90% recall on train OOF)",
        f"- Suspicious graph: {g.number_of_nodes()} accounts ({len(seeds)} seeds), "
        f"{g.number_of_edges()} links",
        f"- Records: {metrics['records']} ({metrics['multi_account_rings']} multi-account rings, "
        f"{metrics['singles']} single-account cases)",
        "",
        "## Ring-level recall (ground-truth rings starting after the train cutoff)",
        f"- Fully recovered in ONE record: {pct('full_same_record')}",
        f"- Fully recovered across records: {pct('full_any_record')}",
        f"- At least partly recovered: {pct('partial')}",
        f"- Share of test-period victim loss in partly recovered rings: "
        f"{metrics['victim_loss_partially_recovered_share']:.0%}",
        "",
        "## Precision",
        f"- Multi-account ring records that are mostly mules: "
        f"{metrics['ring_record_precision']:.0%}" if metrics["ring_record_precision"] is not None else "",
        f"- Accounts in records that are mules: {metrics['account_precision_in_records']:.0%} "
        f"of {metrics['accounts_in_records']}",
        "",
        "## By typology",
        "```", by_typ.to_string(), "```",
        "",
        "## Top of the alert queue",
        "```", top.to_string(index=False, float_format="{:.2f}".format), "```",
        "",
        "Note: n_victims_est counts distinct outside individuals who paid members during the ring's "
        "active window. Ordinary friends can be included, so treat it as an upper bound.",
    ]
    text = "\n".join(lines)
    (REPORTS / "phase5_rings.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
