"""Analyst case actions. The API and the dashboard both call this, so every decision is logged
the same way: status change and audit entry in one transaction."""
from __future__ import annotations

from sqlalchemy.orm import Session

from src import audit, db

ACTIONS = {"true_positive": "true_positive", "false_positive": "false_positive",
           "escalate": "escalated"}


class CaseNotFound(KeyError):
    pass


def apply_action(s: Session, case_id: str, analyst: str, action: str, note: str = ""):
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    analyst = analyst.strip()
    if not analyst:
        raise ValueError("analyst name is required")
    c = s.get(db.Case, case_id)
    if c is None:
        raise CaseNotFound(case_id)
    before = c.status
    c.status = ACTIONS[action]
    e = audit.append(s, actor=analyst, action=f"case_{action}", entity_type="case",
                     entity_id=case_id, payload={"ring_id": c.ring_id, "from": before,
                                                 "to": c.status, "note": note})
    s.commit()
    return c, e
