"""RingGuard API: rings, cases, analyst actions, audit log.

Run:  uvicorn app.api:app --reload      then open http://127.0.0.1:8000/docs

Prototype limitations: no authentication or roles. The analyst name in an action request is
trusted as given; a real deployment would take it from a verified login.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from src import audit, db

app = FastAPI(title="RingGuard", version="0.1.0",
              description="Fraud-ring case API on synthetic data. No authentication (prototype).")

ACTION_TO_STATUS = {"true_positive": "true_positive", "false_positive": "false_positive",
                    "escalate": "escalated"}
_engine = None


def engine():
    global _engine
    if _engine is None:
        _engine = db.get_engine()
    return _engine


def get_session() -> Iterator[Session]:
    with db.session(engine()) as s:
        yield s


def ring_summary(r: db.Ring, case: db.Case | None) -> dict:
    return {"ring_id": r.ring_id, "kind": r.kind, "risk_score": round(r.risk_score, 4),
            "max_score": round(r.max_score, 4), "n_members": r.n_members,
            "total_amount": r.total_amount, "cash_out_amount": r.cash_out_amount,
            "n_victims_est": r.n_victims_est, "n_shared_devices": r.n_shared_devices,
            "first_txn": r.first_txn, "last_txn": r.last_txn, "top_rules": r.top_rules,
            "case_id": case.case_id if case else None, "status": case.status if case else None,
            "priority": case.priority if case else None}


@app.get("/health")
def health(s: Session = Depends(get_session)) -> dict:
    n = s.query(db.Ring).count()
    return {"status": "ok", "rings": n}


@app.get("/rings")
def list_rings(s: Session = Depends(get_session), limit: int = Query(50, ge=1, le=500),
               kind: Literal["ring", "single"] | None = None,
               status: str | None = None) -> list[dict]:
    q = select(db.Ring, db.Case).join(db.Case, db.Case.ring_id == db.Ring.ring_id)
    if kind:
        q = q.where(db.Ring.kind == kind)
    if status:
        q = q.where(db.Case.status == status)
    q = q.order_by(db.Case.priority).limit(limit)
    return [ring_summary(r, c) for r, c in s.execute(q).all()]


@app.get("/rings/{ring_id}")
def get_ring(ring_id: str, s: Session = Depends(get_session)) -> dict:
    r = s.get(db.Ring, ring_id)
    if r is None:
        raise HTTPException(404, f"ring {ring_id} not found")
    case = s.execute(select(db.Case).where(db.Case.ring_id == ring_id)).scalar_one_or_none()
    txns = s.execute(select(db.RingTxn).where(db.RingTxn.ring_id == ring_id)
                     .order_by(db.RingTxn.timestamp, db.RingTxn.txn_id)).scalars().all()
    out = ring_summary(r, case)
    out["members"] = [{"account_id": m.account_id, "score": round(m.score, 4),
                       "rules_fired": [x for x in m.rules_fired.split(", ") if x]}
                      for m in sorted(r.members, key=lambda m: (-m.score, m.account_id))]
    out["timeline"] = [{"txn_id": t.txn_id, "timestamp": t.timestamp, "sender_id": t.sender_id,
                        "receiver_id": t.receiver_id, "amount": t.amount, "type": t.type,
                        "flow": t.flow} for t in txns]
    return out


@app.get("/cases/{case_id}")
def get_case(case_id: str, s: Session = Depends(get_session)) -> dict:
    c = s.get(db.Case, case_id)
    if c is None:
        raise HTTPException(404, f"case {case_id} not found")
    return {"case_id": c.case_id, "ring_id": c.ring_id, "status": c.status, "priority": c.priority}


class ActionIn(BaseModel):
    analyst: str = Field(min_length=1, max_length=64)
    action: Literal["true_positive", "false_positive", "escalate"]
    note: str = Field(default="", max_length=2000)


@app.post("/cases/{case_id}/action")
def case_action(case_id: str, body: ActionIn, s: Session = Depends(get_session)) -> dict:
    c = s.get(db.Case, case_id)
    if c is None:
        raise HTTPException(404, f"case {case_id} not found")
    before = c.status
    c.status = ACTION_TO_STATUS[body.action]
    e = audit.append(s, actor=body.analyst, action=f"case_{body.action}", entity_type="case",
                     entity_id=case_id, payload={"ring_id": c.ring_id, "from": before,
                                                 "to": c.status, "note": body.note})
    s.commit()  # status change and its audit entry are committed together
    return {"case_id": case_id, "status": c.status, "audit_seq": e.seq, "audit_hash": e.hash}


@app.get("/audit")
def audit_entries(s: Session = Depends(get_session), limit: int = Query(100, ge=1, le=1000),
                  entity_id: str | None = None) -> list[dict]:
    q = select(db.AuditLog)
    if entity_id:
        q = q.where(db.AuditLog.entity_id == entity_id)
    q = q.order_by(db.AuditLog.seq.desc()).limit(limit)
    return [{"seq": e.seq, "ts": e.ts, "actor": e.actor, "action": e.action,
             "entity_type": e.entity_type, "entity_id": e.entity_id, "payload": e.payload,
             "prev_hash": e.prev_hash, "hash": e.hash} for e in s.execute(q).scalars()]


@app.get("/audit/verify")
def audit_verify(s: Session = Depends(get_session)) -> dict:
    return audit.verify(s)
