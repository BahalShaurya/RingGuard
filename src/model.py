"""Phase 4: time-split training and honest evaluation.

Train snapshot: features from [DATA_START, TRAIN_END), labels = mules whose ring started before
TRAIN_END (knowable at that time). Test snapshot: a window of the SAME length ending at DATA_END.
Test positives are only mules of rings that start on/after TRAIN_END; accounts already known as
mules in training are removed from the test set (they would be already actioned, and keeping
them would inflate the score).

Thresholds are chosen on out-of-fold predictions inside the training snapshot (folds grouped by
ring so a ring never sits on both sides). Nothing is tuned on the test snapshot.

Run:  python -m src.model        (writes models/, data/scores_test.parquet,
                                   reports/phase4_model.md, reports/phase4_metrics.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import attach_labels, build_features, feature_columns
from src.graph import DATA_DIR, load_tables
from src.splits import DATA_END, DATA_START, TRAIN_END

ROOT = Path(__file__).resolve().parent.parent
MODELS, REPORTS = ROOT / "models", ROOT / "reports"
SEED = 42
KS = [25, 50, 100, 200]
XGB_PARAMS = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                  eval_metric="aucpr", random_state=SEED, n_jobs=1, tree_method="hist")


# ---------------------------------------------------------------------------- snapshots
def window_days() -> pd.Timedelta:
    return pd.Timestamp(TRAIN_END) - pd.Timestamp(DATA_START)


def make_snapshots(tables: dict, data_start: str, train_end: str, data_end: str):
    """Train and test feature snapshots of equal window length; known mules removed from test."""
    length = pd.Timestamp(train_end) - pd.Timestamp(data_start)
    train = attach_labels(build_features(tables, start=data_start, end=train_end), tables, train_end)
    test_start = (pd.Timestamp(data_end) - length).strftime("%Y-%m-%dT%H:%M:%SZ")
    test = attach_labels(build_features(tables, start=test_start, end=data_end), tables, data_end)
    known = set(train.index[train["label"] == 1])
    return train, test[~test.index.isin(known)].copy()


def hide_rings(train: pd.DataFrame, frac: float, seed: int = SEED) -> np.ndarray:
    """Labels as if `frac` of training rings were never discovered (whole rings set to 0)."""
    rng = np.random.default_rng(seed)
    rings = sorted(train.loc[train["label"] == 1, "gt_ring_id"].unique())
    hidden = set(rng.choice(rings, int(round(frac * len(rings))), replace=False))
    y = train["label"].to_numpy(int).copy()
    y[train["gt_ring_id"].isin(hidden).to_numpy() & (y == 1)] = 0
    return y


def snapshots(tables: dict, cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_path, te_path = DATA_DIR / "snap_train.parquet", DATA_DIR / "snap_test.parquet"
    manifest = (DATA_DIR / "manifest.json").read_text() if (DATA_DIR / "manifest.json").exists() else ""
    stamp = DATA_DIR / "snap_stamp.txt"
    if cache and tr_path.exists() and te_path.exists() and stamp.exists() \
            and stamp.read_text() == manifest:
        return pd.read_parquet(tr_path), pd.read_parquet(te_path)

    train, test = make_snapshots(tables, DATA_START, TRAIN_END, DATA_END)
    train.to_parquet(tr_path)
    test.to_parquet(te_path)
    stamp.write_text(manifest, newline="\n")
    return train, test


# ---------------------------------------------------------------------------- metrics
def precision_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    order = np.lexsort((np.arange(len(s)), -s))[:k]  # stable tiebreak by position
    return float(y[order].mean())


def recall_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    order = np.lexsort((np.arange(len(s)), -s))[:k]
    return float(y[order].sum() / max(1, y.sum()))


def f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


def recall_threshold(y: np.ndarray, s: np.ndarray, target: float) -> float:
    """Highest threshold whose recall on (y, s) is still >= target."""
    pos = np.sort(s[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[max(0, k - 1)])


def at_threshold(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    alert = s >= thr
    tp = int((alert & (y == 1)).sum())
    n = int(alert.sum())
    return {"threshold": thr, "alerts": n, "true_pos": tp,
            "precision": tp / n if n else float("nan"), "recall": tp / max(1, int(y.sum())),
            "fp_per_100_alerts": 100 * (n - tp) / n if n else float("nan")}


def bootstrap_ci(y: np.ndarray, s: np.ndarray, rings: np.ndarray, thr: float,
                 reps: int = 300) -> dict:
    """95% CI by resampling whole rings (positives are clustered by ring) and negatives."""
    rng = np.random.default_rng(SEED)
    pos_rings = np.array(sorted(set(rings[y == 1])))
    by_ring = {r: np.flatnonzero((y == 1) & (rings == r)) for r in pos_rings}
    neg = np.flatnonzero(y == 0)
    aps, recs, precs = [], [], []
    for _ in range(reps):
        pick = rng.choice(pos_rings, len(pos_rings), replace=True)
        idx = np.concatenate([np.concatenate([by_ring[r] for r in pick]),
                              rng.choice(neg, len(neg), replace=True)])
        yy, ss = y[idx], s[idx]
        aps.append(average_precision_score(yy, ss))
        a = at_threshold(yy, ss, thr)
        recs.append(a["recall"])
        precs.append(a["precision"])

    def ci(v):
        return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

    return {"pr_auc": ci(aps), "recall": ci(recs), "precision": ci(precs), "reps": reps,
            "rings": int(len(pos_rings))}


def evaluate(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    out = {"pr_auc": float(average_precision_score(y, s)), "base_rate": float(y.mean()),
           "positives": int(y.sum()), "n": int(len(y))}
    for k in KS:
        out[f"precision@{k}"] = precision_at_k(y, s, k)
        out[f"recall@{k}"] = recall_at_k(y, s, k)
    out["at_threshold"] = at_threshold(y, s, thr)
    return out


# ---------------------------------------------------------------------------- models
def groups_for(df: pd.DataFrame) -> np.ndarray:
    ring = df["gt_ring_id"].where(df["label"] == 1)
    return np.where(ring.notna(), ring.astype(str), df.index.astype(str))


def rules_score(df: pd.DataFrame) -> np.ndarray:
    """Baseline 1: number of rules fired (ties broken by the precise rules R1/R4/R7)."""
    strong = df[["R1_rapid_pass_through", "R4_short_hold", "R7_dormant_burst"]].sum(axis=1)
    return (df["rules_fired"] + 0.1 * strong).to_numpy(float)


def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5,
                                                              class_weight="balanced"))


def make_xgb(y: np.ndarray):
    pos = max(1, int(y.sum()))
    return xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=float(np.sqrt((len(y) - pos) / pos)))


def oof_scores(make, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in cv.split(X, y, groups):
        m = make(y[tr]) if make is make_xgb else make()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    return oof


def main() -> None:
    tables = load_tables()
    train, test = snapshots(tables)
    cols = feature_columns(train)
    Xtr, ytr = train[cols].to_numpy(float), train["label"].to_numpy(int)
    Xte, yte = test[cols].to_numpy(float), test["label"].to_numpy(int)
    groups = groups_for(train)

    results, scores = {}, {}
    # Baseline 1: rules. Threshold "fires >= 1 rule" is fixed a priori; also F1-threshold on train.
    s_tr, s_te = rules_score(train), rules_score(test)
    results["rules"] = {"train_oof": evaluate(ytr, s_tr, f1_threshold(ytr, s_tr)),
                        "test": evaluate(yte, s_te, f1_threshold(ytr, s_tr))}
    scores["rules"] = s_te

    for name, make in [("logreg", make_logreg), ("xgboost", make_xgb)]:
        oof = oof_scores(make, Xtr, ytr, groups)
        thr = f1_threshold(ytr, oof)
        model = make(ytr) if make is make_xgb else make()
        model.fit(Xtr, ytr)
        s = model.predict_proba(Xte)[:, 1]
        results[name] = {"train_oof": evaluate(ytr, oof, thr), "test": evaluate(yte, s, thr)}
        scores[name] = s
        if name == "xgboost":
            MODELS.mkdir(exist_ok=True)
            model.save_model(MODELS / "xgb.json")
            (MODELS / "xgb_meta.json").write_text(json.dumps(
                {"features": cols, "threshold": thr, "grow_threshold": recall_threshold(ytr, oof, 0.9),
                 "params": XGB_PARAMS, "train_end": TRAIN_END}, indent=2), newline="\n")
            pd.DataFrame({"oof": oof, "label": ytr}, index=train.index).to_parquet(
                DATA_DIR / "oof_train.parquet")
            xgb_model = model

    # Sensitivity: 30% of training rings never discovered (labels incomplete, as in reality).
    y_hidden = hide_rings(train, 0.3)
    oof = oof_scores(make_xgb, Xtr, y_hidden, groups)
    thr = f1_threshold(y_hidden, oof)
    m = make_xgb(y_hidden)
    m.fit(Xtr, y_hidden)
    s = m.predict_proba(Xte)[:, 1]
    results["xgboost_70pct_labels"] = {"train_oof": evaluate(y_hidden, oof, thr),
                                       "test": evaluate(yte, s, thr)}
    scores["xgboost_70pct_labels"] = s

    rings_te = test["gt_ring_id"].fillna("none").astype(str).to_numpy()
    for name in results:
        thr = results[name]["test"]["at_threshold"]["threshold"]
        results[name]["test_ci95"] = bootstrap_ci(yte, scores[name], rings_te, thr)

    # SHAP on the test snapshot.
    explainer = shap.TreeExplainer(xgb_model)
    sv = explainer.shap_values(Xte)
    shap_df = pd.DataFrame(sv, index=test.index, columns=cols)
    shap_df.to_parquet(DATA_DIR / "shap_test.parquet")
    global_imp = shap_df.abs().mean().sort_values(ascending=False)

    out = test[["label", "label_status", "gt_role", "gt_ring_id"]].copy()
    for k, v in scores.items():
        out[f"score_{k}"] = v
    out.to_parquet(DATA_DIR / "scores_test.parquet")

    # False positives among the top 100 XGBoost alerts: who are they?
    top = out.sort_values("score_xgboost", ascending=False, kind="mergesort").head(100)
    fp_roles = top[top["label"] == 0]["gt_role"].value_counts()

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "phase4_metrics.json").write_text(json.dumps(results, indent=2), newline="\n")
    write_report(results, train, test, global_imp, fp_roles)


def write_report(results, train, test, global_imp, fp_roles) -> None:
    rows = []
    for model, r in results.items():
        for split in ["train_oof", "test"]:
            m = r[split]
            t = m["at_threshold"]
            rows.append({"model": model, "split": split, "PR-AUC": m["pr_auc"],
                         "P@50": m["precision@50"], "P@100": m["precision@100"],
                         "R@100": m["recall@100"], "R@200": m["recall@200"],
                         "thr_alerts": t["alerts"], "thr_precision": t["precision"],
                         "thr_recall": t["recall"], "FP/100 alerts": t["fp_per_100_alerts"]})
    tbl = pd.DataFrame(rows)
    te = results["xgboost"]["test"]
    ci_rows = [{"model": m, "rings": r["test_ci95"]["rings"],
                "PR-AUC 95% CI": "{:.3f} - {:.3f}".format(*r["test_ci95"]["pr_auc"]),
                "precision 95% CI": "{:.3f} - {:.3f}".format(*r["test_ci95"]["precision"]),
                "recall 95% CI": "{:.3f} - {:.3f}".format(*r["test_ci95"]["recall"])}
               for m, r in results.items()]
    ci_txt = pd.DataFrame(ci_rows).to_string(index=False)
    lines = [
        "# Phase 4: model and honest evaluation",
        "",
        "Generated by `python -m src.model`. Do not edit by hand.",
        "",
        f"- Train snapshot: {DATA_START} -> {TRAIN_END}: {len(train):,} accounts, "
        f"{int(train['label'].sum())} mules (base rate {train['label'].mean():.4f})",
        f"- Test snapshot (same window length, ends {DATA_END}): {len(test):,} accounts, "
        f"{int(test['label'].sum())} mules from rings starting after {TRAIN_END} "
        f"(base rate {test['label'].mean():.4f}); training-known mules removed",
        "- Thresholds: F1-optimal on out-of-fold TRAIN predictions (ring-grouped 5-fold), "
        "then applied unchanged to test",
        "- `xgboost_70pct_labels`: same model trained as if 30% of training rings were never "
        "discovered (their mules labelled 0); test still uses true labels",
        "",
        "## Results",
        "```", tbl.to_string(index=False, float_format="{:.3f}".format), "```",
        "",
        "Test uncertainty (bootstrap over whole rings, 300 reps; threshold fixed from train):",
        "```", ci_txt, "```",
        "",
        f"Difficulty check: XGBoost test PR-AUC = {te['pr_auc']:.3f} "
        f"({'TOO EASY: fix the generator before reporting' if te['pr_auc'] >= 0.95 else 'not near 0.99'}).",
        "",
        "## Top SHAP drivers (mean |SHAP| on test)",
        "```", global_imp.head(15).to_string(float_format="{:.3f}".format), "```",
        "",
        "## Who are the false positives in the top 100 XGBoost alerts?",
        "```", fp_roles.to_string() if len(fp_roles) else "(none)", "```",
    ]
    text = "\n".join(lines)
    (REPORTS / "phase4_model.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
