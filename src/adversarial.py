"""Phase 11: adversarial robustness WITHOUT retraining.

The same test-period rings (same victims, same mules, same legitimate world) are regenerated with
evasion: extra delays, split amounts, extra mule hops, and all three combined. The model and
thresholds trained in Phase 4 are reused unchanged.

Read ring-level recall on the ORIGINAL mules. Account-level PR-AUC over all mules can RISE under
the hops scenario, because the added intermediaries are brand-new accounts with nothing but
fraud flow, which are easy to score, while the original ring members get harder to connect.

Run:  python -m src.adversarial      (after python -m src.model; writes
                                       reports/phase11_adversarial.md and .json)
"""
from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src import schema as S
from src.features import attach_labels, build_features, window
from src.generate import GenConfig, Generator
from src.model import MODELS, REPORTS
from src.rings import cluster, ring_recall, suspicious_graph, test_window_start
from src.splits import DATA_END, TRAIN_END

SCENARIOS = {
    "baseline": {},
    "delays (+24-48h per hop)": {"evasion_delay_h": 48.0},
    "split amounts (2-5 parts)": {"evasion_split": 5},
    "extra hops (1-2 new mules)": {"evasion_hops": 2},
    "all three combined": {"evasion_delay_h": 48.0, "evasion_split": 5, "evasion_hops": 2},
}


def legit_fingerprint(tx: pd.DataFrame) -> pd.DataFrame:
    """Non-fraud transactions without txn_id (ids shift when fraud rows are added)."""
    cols = [S.TIMESTAMP, S.SENDER, S.RECEIVER, S.AMOUNT, S.TYPE, S.DEVICE, S.IP]
    return (tx.loc[tx[S.GT_IS_FRAUD] == 0, cols]
              .sort_values(cols, kind="mergesort").reset_index(drop=True))


def run_scenario(cfg: GenConfig, model: xgb.XGBClassifier, meta: dict) -> tuple[dict, dict]:
    tables = Generator(cfg).run()
    feats = build_features(tables, start=test_window_start(), end=DATA_END)
    df = attach_labels(feats, tables, DATA_END)
    acc = tables["accounts"].set_index("account_id")
    rings = tables["rings"].set_index("ring_id")
    train_rings = set(rings.index[rings["first_txn"] < TRAIN_END])
    df = df[~(df[S.GT_RING_ID].isin(train_rings) & (df["label"] == 1))]

    score = pd.Series(model.predict_proba(df[meta["features"]].to_numpy(float))[:, 1], index=df.index)
    y = df["label"].to_numpy(int)
    hop = (acc[S.GT_ROLE].reindex(df.index) == "mule_hop").to_numpy()
    tx = window(tables["transactions"], test_window_start(), DATA_END)
    g, _ = suspicious_graph(tx, score, meta["threshold"], meta["grow_threshold"])
    groups = cluster(g)
    kinds = ["ring" if len(c) > 1 else "single" for c in groups]

    original = {**tables, "accounts": tables["accounts"][tables["accounts"][S.GT_ROLE] != "mule_hop"]}
    res_orig = ring_recall(groups, kinds, original, df.index)
    res_all = ring_recall(groups, kinds, tables, df.index)
    po, pa = res_orig["per_ring"], res_all["per_ring"]
    alert = score.to_numpy() >= meta["threshold"]
    n_alert = int(alert.sum())
    tp = int((alert & (y == 1)).sum())
    keep = ~hop
    out = {
        "test_rings": int(len(po)),
        "hop_mules_added": int(hop.sum()),
        "account_pr_auc_all_mules": float(average_precision_score(y, score)),
        "account_pr_auc_original_mules": float(average_precision_score(y[keep], score.to_numpy()[keep])),
        "recall_original_mules_at_threshold": float((alert & (y == 1) & keep).sum()
                                                    / max(1, (y[keep] == 1).sum())),
        "alerts": n_alert, "fp_per_100_alerts": 100 * (n_alert - tp) / n_alert if n_alert else float("nan"),
        "rings_full_one_record": int(po["full_same_record"].sum()),
        "rings_full_any_record": int(po["full_any_record"].sum()),
        "rings_partial": int(po["partial"].sum()),
        "rings_full_one_record_incl_hops": int(pa["full_same_record"].sum()),
        "victim_loss_partial_share": float(po.loc[po["partial"], "victim_loss"].sum()
                                           / po["victim_loss"].sum()),
    }
    return out, {"tables": tables}


def inflated(results: dict, margin: float = 0.01) -> list[str]:
    """Scenarios where PR-AUC over all mules flatters the model: it exceeds PR-AUC on the
    original mules by more than `margin` (the added hop mules are easy, new accounts)."""
    return [k for k, r in results.items()
            if r["account_pr_auc_all_mules"] - r["account_pr_auc_original_mules"] > margin]


def main() -> None:
    meta = json.loads((MODELS / "xgb_meta.json").read_text())
    model = xgb.XGBClassifier()
    model.load_model(MODELS / "xgb.json")

    results, base_legit, base_victims = {}, None, None
    for name, overrides in SCENARIOS.items():
        cfg = replace(GenConfig(), **overrides)
        print(f"=== {name}", flush=True)
        res, extra = run_scenario(cfg, model, meta)
        t = extra["tables"]
        legit = legit_fingerprint(t["transactions"])
        victims = t["ring_members"][t["ring_members"]["role"] == "victim"].reset_index(drop=True)
        if base_legit is None:
            base_legit, base_victims = legit, victims
        res["legit_world_identical_to_baseline"] = bool(legit.equals(base_legit))
        res["victims_identical_to_baseline"] = bool(victims.equals(base_victims))
        results[name] = res
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)

    (REPORTS / "phase11_adversarial.json").write_text(json.dumps(results, indent=2), newline="\n")
    write_report(results)


def write_report(results: dict) -> None:
    base = results["baseline"]
    n = base["test_rings"]
    rows = []
    for name, r in results.items():
        rows.append({
            "scenario": name,
            "rings full (1 record)": f"{r['rings_full_one_record']}/{n}",
            "rings full (any)": f"{r['rings_full_any_record']}/{n}",
            "rings partly": f"{r['rings_partial']}/{n}",
            "orig-mule recall@thr": f"{r['recall_original_mules_at_threshold']:.2f}",
            "PR-AUC orig mules": f"{r['account_pr_auc_original_mules']:.3f}",
            "PR-AUC all mules": f"{r['account_pr_auc_all_mules']:.3f}",
            "hop mules": r["hop_mules_added"],
            "FP/100 alerts": f"{r['fp_per_100_alerts']:.1f}",
            "legit world same": "yes" if r["legit_world_identical_to_baseline"] else "NO",
        })
    tbl = pd.DataFrame(rows).to_string(index=False)
    worst = min(results.items(), key=lambda kv: kv[1]["rings_full_one_record"])
    rises = inflated(results)
    lines = [
        "# Phase 11: adversarial robustness (no retraining)",
        "",
        "Generated by `python -m src.adversarial`. Do not edit by hand.",
        "",
        "The same rings that start after the training cutoff are regenerated with evasion. The "
        "legitimate world and the rings' victims are checked to be identical to the baseline. "
        "The Phase 4 model and thresholds are reused unchanged. Ring recall counts only each "
        "ring's ORIGINAL mules, so scenarios are comparable.",
        "",
        "```", tbl, "```",
        "",
        f"Largest drop in full recovery: **{worst[0]}**, {worst[1]['rings_full_one_record']}/{n} "
        f"rings fully recovered in one record, against {base['rings_full_one_record']}/{n} at "
        "baseline.",
        "",
        "## Warning: account-level PR-AUC can mislead here",
        "Extra hops add brand-new mule accounts that carry nothing but fraud flow. They are easy "
        "to score, so PR-AUC over all mules can stay flat or rise while the original ring members "
        "become harder to connect. Judge robustness by ring-level recall and by PR-AUC on the "
        "original mules, not by PR-AUC over all mules.",
        "",
        ("Seen in this run: " + "; ".join(
            f"{k} (PR-AUC {results[k]['account_pr_auc_all_mules']:.3f} over all mules vs "
            f"{results[k]['account_pr_auc_original_mules']:.3f} on the original mules)"
            for k in rises) + ".") if rises else
        "In this run no scenario showed PR-AUC over all mules above PR-AUC on the original "
        "mules, but the risk remains in general.",
        "",
        "Limits: one seed, a small number of test rings; evasion is simulated by the same "
        "generator that made the training data.",
    ]
    text = "\n".join(lines)
    (REPORTS / "phase11_adversarial.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
