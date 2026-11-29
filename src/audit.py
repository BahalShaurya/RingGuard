"""Append-only, hash-chained audit log.

Each entry stores the hash of the previous entry. Its own hash covers every field plus that
previous hash, so changing, removing or reordering any past entry breaks every hash after it.
`verify` recomputes the whole chain and reports the first entry that does not match.

The chain detects tampering; it cannot prevent someone with file access from rewriting the
whole chain consistently, and it cannot see the newest entries being cut off (truncation),
because nothing after them breaks. In production the latest hash would be anchored somewhere the
database owner cannot edit (e.g. periodically written to a separate write-once store). The
prototype does not do this; see the limitations in the README.
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.db import AuditLog

GENESIS = "0" * 64


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def entry_hash(seq: int, ts: str, actor: str, action: str, entity_type: str, entity_id: str,
               payload: str, prev_hash: str) -> str:
    body = canonical({"seq": seq, "ts": ts, "actor": actor, "action": action,
                      "entity_type": entity_type, "entity_id": entity_id, "payload": payload,
                      "prev_hash": prev_hash})
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def append(s: Session, actor: str, action: str, entity_type: str, entity_id: str,
           payload: dict | None = None, ts: str | None = None) -> AuditLog:
    """Add one entry to the chain (caller commits)."""
    last = s.execute(select(AuditLog).order_by(AuditLog.seq.desc()).limit(1)).scalar_one_or_none()
    seq = (last.seq + 1) if last else 1
    prev = last.hash if last else GENESIS
    ts = ts or now()
    body = canonical(payload or {})
    e = AuditLog(seq=seq, ts=ts, actor=actor, action=action, entity_type=entity_type,
                 entity_id=entity_id, payload=body, prev_hash=prev,
                 hash=entry_hash(seq, ts, actor, action, entity_type, entity_id, body, prev))
    s.add(e)
    s.flush()
    return e


def verify(s: Session) -> dict:
    """Recompute the chain. ok=False with the first bad seq and the reason if anything changed."""
    prev, expected_seq, n = GENESIS, 1, 0
    for e in s.execute(select(AuditLog).order_by(AuditLog.seq)).scalars():
        n += 1
        if e.seq != expected_seq:
            return {"ok": False, "entries": n, "first_bad_seq": expected_seq,
                    "reason": "gap in sequence"}  # the missing entry
        if e.prev_hash != prev:
            return {"ok": False, "entries": n, "first_bad_seq": e.seq, "reason": "prev_hash mismatch"}
        h = entry_hash(e.seq, e.ts, e.actor, e.action, e.entity_type, e.entity_id, e.payload,
                       e.prev_hash)
        if h != e.hash:
            return {"ok": False, "entries": n, "first_bad_seq": e.seq, "reason": "content changed"}
        prev, expected_seq = e.hash, expected_seq + 1
    return {"ok": True, "entries": n, "first_bad_seq": None, "reason": None, "head": prev}
