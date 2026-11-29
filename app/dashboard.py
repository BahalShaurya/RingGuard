"""RingGuard analyst dashboard.

Run:  streamlit run app/dashboard.py      (after python -m src.pipeline)

Prototype: no login. The analyst name typed in the sidebar is recorded in the audit log as given.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from pyvis.network import Network  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.exc import IntegrityError  # noqa: E402

from src import assistant, audit, cases, db  # noqa: E402
from src.features import RULES  # noqa: E402

DATA = ROOT / "data"
FLOW_COLOURS = {"inbound_external": "#4c78a8", "internal": "#e45756", "cash_out": "#f58518",
                "outbound_external": "#9d9d9d"}

st.set_page_config(page_title="RingGuard", layout="wide")


@st.cache_resource
def _engine_for(path: str):
    return db.get_engine(Path(path))


def engine():
    return _engine_for(str(db.default_path()))  # cache per database file


@st.cache_data
def load_explanations() -> tuple[pd.DataFrame, pd.DataFrame]:
    shap_path, feat_path = DATA / "shap_test.parquet", DATA / "snap_test.parquet"
    if not shap_path.exists() or not feat_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    return pd.read_parquet(shap_path), pd.read_parquet(feat_path)


def queue(kind: str, status: str, limit: int) -> pd.DataFrame:
    with db.session(engine()) as s:
        q = select(db.Ring, db.Case).join(db.Case, db.Case.ring_id == db.Ring.ring_id)
        if kind != "all":
            q = q.where(db.Ring.kind == kind)
        if status != "all":
            q = q.where(db.Case.status == status)
        rows = s.execute(q.order_by(db.Case.priority).limit(limit)).all()
        return pd.DataFrame([{
            "priority": c.priority, "ring_id": r.ring_id, "case_id": c.case_id, "kind": r.kind,
            "members": r.n_members, "risk": round(r.risk_score, 3),
            "money_moved_inr": r.total_amount, "victims_est": r.n_victims_est,
            "shared_devices": r.n_shared_devices, "status": c.status, "first_txn": r.first_txn,
            "top_rules": r.top_rules} for r, c in rows])


def ring_detail(ring_id: str):
    with db.session(engine()) as s:
        r = s.get(db.Ring, ring_id)
        members = pd.DataFrame([{"account_id": m.account_id, "score": m.score,
                                 "rules_fired": m.rules_fired} for m in r.members])
        txns = pd.DataFrame([{
            "txn_id": t.txn_id, "timestamp": t.timestamp, "sender_id": t.sender_id,
            "receiver_id": t.receiver_id, "amount": t.amount, "type": t.type, "flow": t.flow}
            for t in s.execute(select(db.RingTxn).where(db.RingTxn.ring_id == ring_id)
                               .order_by(db.RingTxn.timestamp, db.RingTxn.txn_id)).scalars()])
        case = s.execute(select(db.Case).where(db.Case.ring_id == ring_id)).scalar_one()
        info = {k: getattr(r, k) for k in ["ring_id", "kind", "risk_score", "n_members",
                                           "total_amount", "cash_out_amount",
                                           "inbound_external_amount", "n_victims_est",
                                           "n_shared_devices", "first_txn", "last_txn"]}
        info.update(case_id=case.case_id, status=case.status)
    return info, members.sort_values("score", ascending=False), txns


def ring_graph_html(members: pd.DataFrame, txns: pd.DataFrame) -> str:
    net = Network(height="520px", width="100%", directed=True, bgcolor="#ffffff",
                  font_color="#222222", cdn_resources="in_line")
    net.barnes_hut(spring_length=140)
    score = dict(zip(members["account_id"], members["score"], strict=True))
    agg = (txns.groupby(["sender_id", "receiver_id", "flow"], sort=True)["amount"]
           .agg(["sum", "count"]).reset_index())
    nodes = sorted(set(agg["sender_id"]) | set(agg["receiver_id"]) | set(score))
    for n in nodes:
        if n in score:
            net.add_node(n, label=html.escape(n), color="#e45756", size=18 + 12 * score[n],
                         title=html.escape(f"{n} (ring member) score {score[n]:.3f}"))
        else:
            cash = agg.loc[agg["receiver_id"] == n, "flow"].eq("cash_out").any()
            net.add_node(n, label=html.escape(n), color="#f58518" if cash else "#c7c7c7", size=10,
                         title=html.escape(f"{n} ({'cash agent' if cash else 'outside account'})"))
    for r in agg.itertuples(index=False):
        net.add_edge(r.sender_id, r.receiver_id, value=float(r.sum),
                     color=FLOW_COLOURS.get(r.flow, "#9d9d9d"),
                     title=html.escape(f"{r.flow}: INR {r.sum:,.0f} in {r.count} txn(s)"))
    return net.generate_html()


def why_flagged(account_id: str, shap_df: pd.DataFrame, feats: pd.DataFrame, k: int = 6):
    if shap_df.empty or account_id not in shap_df.index:
        return None
    row = shap_df.loc[account_id]
    top = row.reindex(row.abs().sort_values(ascending=False).index[:k])
    return pd.DataFrame({"feature": top.index,
                         "value": [feats.at[account_id, f] for f in top.index],
                         "shap (log-odds)": top.values.round(3),
                         "pushes": ["towards mule" if v > 0 else "towards legit" for v in top.values]})


# ---------------------------------------------------------------------------- layout
st.title("RingGuard: fraud-ring alert queue")
st.caption("Synthetic data only. Prototype: no authentication; the analyst name is trusted as typed.")

with st.sidebar:
    analyst = st.text_input("Analyst name", value="", placeholder="e.g. analyst_a")
    kind = st.selectbox("Record type", ["all", "ring", "single"], index=1)
    status = st.selectbox("Status", ["all", "open", "true_positive", "false_positive", "escalated"])
    limit = st.slider("Show top", 5, 200, 50)
    with db.session(engine()) as s:
        v = audit.verify(s)
    if v["ok"]:
        st.success(f"Audit chain intact: {v['entries']} entries")
    else:
        st.error(f"Audit chain BROKEN at seq {v['first_bad_seq']}: {v['reason']}")

q = queue(kind, status, limit)
if q.empty:
    st.info("No records. Run `python -m src.pipeline` first.")
    st.stop()

st.subheader("Alert queue (ranked by ring risk)")
st.dataframe(q, hide_index=True, width="stretch",
             column_config={"money_moved_inr": st.column_config.NumberColumn(format="%.0f")})

ring_id = st.selectbox("Open ring", q["ring_id"].tolist())
info, members, txns = ring_detail(ring_id)
shap_df, feats = load_explanations()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Risk", f"{info['risk_score']:.3f}")
c2.metric("Members", info["n_members"])
c3.metric("Money moved (INR)", f"{info['total_amount']:,.0f}")
c4.metric("Victims (est., upper bound)", info["n_victims_est"])
c5.metric("Status", info["status"])

tab_graph, tab_time, tab_why, tab_act, tab_llm = st.tabs(
    ["Ring graph", "Timeline", "Why flagged", "Actions & audit", "Assistant (drafts only)"])

with tab_graph:
    if txns.empty:
        st.info("No transactions recorded for this ring.")
    else:
        # HTML is built only from pipeline data, with every label escaped.
        st.iframe(ring_graph_html(members, txns), height=540)
        st.caption("Red: ring members (bigger = higher score). Orange: cash agents. Grey: outside "
                   "accounts. Edge colour: blue inbound, red between members, orange cash-out.")

with tab_time:
    if not txns.empty:
        t = txns.assign(time=pd.to_datetime(txns["timestamp"]))
        chart = (alt.Chart(t).mark_circle(size=70)
                 .encode(x=alt.X("time:T", title="time (UTC)"), y=alt.Y("amount:Q", title="INR"),
                         color=alt.Color("flow:N", scale=alt.Scale(
                             domain=list(FLOW_COLOURS), range=list(FLOW_COLOURS.values()))),
                         tooltip=["txn_id", "timestamp", "sender_id", "receiver_id", "amount",
                                  "type", "flow"]).interactive())
        st.altair_chart(chart, width="stretch")
        st.dataframe(txns, hide_index=True, width="stretch")

with tab_why:
    for m in members.itertuples(index=False):
        with st.expander(f"{m.account_id}: score {m.score:.3f}", expanded=m.score == members["score"].max()):
            fired = [r for r in m.rules_fired.split(", ") if r]
            if fired:
                st.markdown("**Rules fired**")
                for r in fired:
                    st.markdown(f"- `{r}`: {RULES[r][0]}")
            else:
                st.markdown("**Rules fired:** none (flagged by the model only)")
            drivers = why_flagged(m.account_id, shap_df, feats)
            if drivers is not None:
                st.markdown("**Top model drivers (SHAP)**")
                st.dataframe(drivers, hide_index=True, width="stretch")

with tab_act:
    note = st.text_area("Note (stored in the audit log)", max_chars=2000)
    b1, b2, b3 = st.columns(3)
    chosen = None
    if b1.button("True positive", width="stretch"):
        chosen = "true_positive"
    if b2.button("False positive", width="stretch"):
        chosen = "false_positive"
    if b3.button("Escalate", width="stretch"):
        chosen = "escalate"
    if chosen:
        if not analyst.strip():
            st.error("Enter your analyst name in the sidebar first.")
        else:
            with db.session(engine()) as s:
                c, e = cases.apply_action(s, info["case_id"], analyst, chosen, note)
                st.success(f"{info['case_id']} -> {c.status} (audit seq {e.seq}, hash {e.hash[:12]}...)")
            st.rerun()
    with db.session(engine()) as s:
        log = s.execute(select(db.AuditLog).where(db.AuditLog.entity_id == info["case_id"])
                        .order_by(db.AuditLog.seq.desc())).scalars().all()
        st.markdown("**Audit entries for this case**")
        st.dataframe(pd.DataFrame([{"seq": e.seq, "ts": e.ts, "actor": e.actor,
                                    "action": e.action, "payload": e.payload,
                                    "hash": e.hash[:16] + "..."} for e in log]),
                     hide_index=True, width="stretch")

with tab_llm:
    provider, provider_note = assistant.get_provider()
    st.caption(f"Drafting engine: {provider.name}. The assistant only drafts from case-database "
               "facts; a different analyst must approve any STR draft (maker-checker). "
               + (provider_note or ""))
    l1, l2 = st.columns(2)
    if l1.button("Draft case summary", width="stretch"):
        if not analyst.strip():
            st.error("Enter your analyst name in the sidebar first.")
        else:
            with db.session(engine()) as s:
                st.session_state["summary"] = assistant.summarize_case(
                    s, info["case_id"], analyst, provider, provider_note)
    if l2.button("Create STR draft (I am the maker)", width="stretch"):
        if not analyst.strip():
            st.error("Enter your analyst name in the sidebar first.")
        else:
            with db.session(engine()) as s:
                d = assistant.create_str_draft(s, info["case_id"], analyst, provider, provider_note)
                st.success(f"{d.draft_id} created by {d.maker} ({d.generated_by})")
    summ = st.session_state.get("summary")
    if summ and summ["case_id"] == info["case_id"]:
        st.markdown(f"**Case summary** ({summ['generated_by']})")
        st.write(summ["summary"])
        for n in summ["guardrail_notes"]:
            st.warning(n)

    with db.session(engine()) as s:
        drafts = s.execute(select(db.StrDraft).where(db.StrDraft.case_id == info["case_id"])
                           .order_by(db.StrDraft.draft_id.desc())).scalars().all()
        for d in drafts:
            with st.expander(f"{d.draft_id}: {d.status} | maker {d.maker} | "
                             f"checker {d.checker or '-'} | {d.generated_by}"):
                for n in [x for x in d.guardrail_notes.splitlines() if x]:
                    st.warning(n)
                st.text(d.content)
                if d.status == "draft":
                    a1, a2 = st.columns(2)
                    choice = None
                    if a1.button("Approve as checker", key=f"ap_{d.draft_id}", width="stretch"):
                        choice = True
                    if a2.button("Reject as checker", key=f"rj_{d.draft_id}", width="stretch"):
                        choice = False
                    if choice is not None:
                        try:
                            assistant.decide_str(s, d.draft_id, analyst, approve=choice)
                            st.rerun()
                        except (db.MakerCheckerError, IntegrityError) as err:
                            st.error(f"Refused: {err}")
