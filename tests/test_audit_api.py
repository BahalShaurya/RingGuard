import sqlite3

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from src import audit, db


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    path = tmp_path / "rg.db"
    monkeypatch.setenv("RINGGUARD_DB", str(path))
    eng = db.get_engine()
    with db.session(eng) as s:
        r = db.Ring(ring_id="RG-0001", kind="ring", risk_score=0.9, max_score=0.95, n_members=2,
                    total_amount=1000.0, cash_out_amount=600.0, inbound_external_amount=900.0,
                    n_victims_est=3, n_shared_devices=1, first_txn="2026-04-01T00:00:00Z",
                    last_txn="2026-04-02T00:00:00Z", top_rules="R4_short_hold x2")
        r.members.append(db.RingMember(account_id="A1", score=0.95, rules_fired="R4_short_hold"))
        r.members.append(db.RingMember(account_id="A2", score=0.85, rules_fired=""))
        s.add(r)
        s.add(db.RingTxn(ring_id="RG-0001", txn_id="T1", timestamp="2026-04-01T00:00:00Z",
                         sender_id="A1", receiver_id="A2", amount=500.0, type="P2P", flow="internal"))
        s.add(db.Case(case_id="CASE-0001", ring_id="RG-0001", priority=1))
        s.commit()
    eng.path = path
    return eng


def _entries(eng, n):
    with db.session(eng) as s:
        for i in range(n):
            audit.append(s, "alice", "case_escalate", "case", f"CASE-{i}", {"i": i})
        s.commit()


def test_chain_verifies_and_links(engine):
    _entries(engine, 5)
    with db.session(engine) as s:
        res = audit.verify(s)
        rows = s.query(db.AuditLog).order_by(db.AuditLog.seq).all()
    assert res["ok"] and res["entries"] == 5
    assert rows[0].prev_hash == audit.GENESIS
    assert all(rows[i].prev_hash == rows[i - 1].hash for i in range(1, 5))


def test_orm_blocks_update_and_delete(engine):
    _entries(engine, 2)
    with db.session(engine) as s:
        e = s.get(db.AuditLog, 1)
        e.actor = "mallory"
        with pytest.raises(db.AppendOnlyError):
            s.flush()
    with db.session(engine) as s:
        s.delete(s.get(db.AuditLog, 1))
        with pytest.raises(db.AppendOnlyError):
            s.flush()


def test_database_trigger_blocks_raw_sql(engine):
    _entries(engine, 2)
    with engine.connect() as con:
        with pytest.raises(Exception, match="append-only"):
            con.execute(text("UPDATE audit_log SET actor='mallory' WHERE seq=1"))
        with pytest.raises(Exception, match="append-only"):
            con.execute(text("DELETE FROM audit_log WHERE seq=1"))


@pytest.mark.parametrize("attack, reason", [
    ("UPDATE audit_log SET payload='{\"i\":99}' WHERE seq=2", "content changed"),
    ("DELETE FROM audit_log WHERE seq=2", "gap in sequence"),
])
def test_verify_detects_tampering_even_if_triggers_are_removed(engine, attack, reason):
    _entries(engine, 4)
    con = sqlite3.connect(engine.path)  # attacker with file access drops the guards
    con.execute("DROP TRIGGER audit_log_no_update")
    con.execute("DROP TRIGGER audit_log_no_delete")
    con.execute(attack)
    con.commit()
    con.close()
    with db.session(engine) as s:
        res = audit.verify(s)
    assert not res["ok"] and res["first_bad_seq"] == 2 and res["reason"] == reason


def test_rebuilding_cases_keeps_audit_log(engine):
    _entries(engine, 3)
    db.reset_case_tables(engine)
    with db.session(engine) as s:
        assert s.query(db.AuditLog).count() == 3
        assert s.query(db.Ring).count() == 0
        assert audit.verify(s)["ok"]


@pytest.fixture()
def client(engine, monkeypatch):
    from app import api
    monkeypatch.setattr(api, "_engine", engine)
    return TestClient(api.app)


def test_api_lists_and_details(client):
    assert client.get("/health").json() == {"status": "ok", "rings": 1}
    rings = client.get("/rings").json()
    assert rings[0]["ring_id"] == "RG-0001" and rings[0]["case_id"] == "CASE-0001"
    d = client.get("/rings/RG-0001").json()
    assert [m["account_id"] for m in d["members"]] == ["A1", "A2"]
    assert d["timeline"][0]["flow"] == "internal"
    assert client.get("/rings/NOPE").status_code == 404


def test_api_action_updates_case_and_audits(client):
    r = client.post("/cases/CASE-0001/action",
                    json={"analyst": "alice", "action": "escalate", "note": "big ring"})
    assert r.status_code == 200 and r.json()["status"] == "escalated"
    log = client.get("/audit").json()
    assert log[0]["actor"] == "alice" and log[0]["action"] == "case_escalate"
    assert '"from":"open"' in log[0]["payload"] and '"to":"escalated"' in log[0]["payload"]
    assert client.get("/audit/verify").json()["ok"]
    assert client.get("/cases/CASE-0001").json()["status"] == "escalated"


def test_api_rejects_bad_action(client):
    r = client.post("/cases/CASE-0001/action", json={"analyst": "alice", "action": "approve"})
    assert r.status_code == 422
    assert client.get("/audit").json() == []


def test_api_str_maker_checker(client):
    r = client.post("/cases/CASE-0001/str-drafts", json={"analyst": "alice"})
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "draft" and d["maker"] == "alice" and "ILLUSTRATIVE" in d["content"]
    did = d["draft_id"]
    r = client.post(f"/str-drafts/{did}/decision", json={"analyst": "alice", "decision": "approve"})
    assert r.status_code == 403 and "different person" in r.json()["detail"]
    r = client.post(f"/str-drafts/{did}/decision", json={"analyst": "bob", "decision": "approve"})
    assert r.status_code == 200 and r.json()["status"] == "approved"
    r = client.post(f"/str-drafts/{did}/decision", json={"analyst": "carol", "decision": "reject"})
    assert r.status_code == 403  # decided drafts are immutable
    s = client.post("/cases/CASE-0001/summary", json={"analyst": "alice"}).json()
    assert s["generated_by"] == "llm:template" and "CASE-0001" in s["summary"]
    assert client.get("/audit/verify").json()["ok"]
