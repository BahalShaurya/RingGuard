from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import audit, db

APP = str(Path(__file__).resolve().parent.parent / "app" / "dashboard.py")


@pytest.fixture()
def seeded(tmp_path, monkeypatch):
    monkeypatch.setenv("RINGGUARD_DB", str(tmp_path / "dash.db"))
    eng = db.get_engine()
    with db.session(eng) as s:
        r = db.Ring(ring_id="RG-0001", kind="ring", risk_score=0.9, max_score=0.95, n_members=2,
                    total_amount=1000.0, cash_out_amount=600.0, inbound_external_amount=900.0,
                    n_victims_est=3, n_shared_devices=1, first_txn="2026-04-01T00:00:00Z",
                    last_txn="2026-04-02T00:00:00Z", top_rules="R4_short_hold x1")
        r.members.append(db.RingMember(account_id="A1", score=0.95, rules_fired="R4_short_hold"))
        r.members.append(db.RingMember(account_id="A2", score=0.85, rules_fired=""))
        s.add(r)
        for i, (snd, rcv, flow) in enumerate([("V1", "A1", "inbound_external"),
                                              ("A1", "A2", "internal"),
                                              ("A2", "C1", "cash_out")]):
            s.add(db.RingTxn(ring_id="RG-0001", txn_id=f"T{i}", timestamp=f"2026-04-01T0{i}:00:00Z",
                             sender_id=snd, receiver_id=rcv, amount=500.0, type="P2P", flow=flow))
        s.add(db.Case(case_id="CASE-0001", ring_id="RG-0001", priority=1))
        s.commit()
    return eng


def test_dashboard_renders_queue_graph_and_explanations(seeded):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "RG-0001" in at.dataframe[0].value["ring_id"].tolist()
    assert any("Audit chain intact" in s.value for s in at.success)
    assert any("R4_short_hold" in m.value for m in at.markdown)


def test_action_requires_name_then_writes_audit(seeded):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.button[2].click().run()  # Escalate without a name
    assert any("analyst name" in e.value for e in at.error)
    with db.session(seeded) as s:
        assert s.query(db.AuditLog).count() == 0

    at.sidebar.text_input[0].input("analyst_a").run()
    at.button[2].click().run()
    assert not at.exception
    with db.session(seeded) as s:
        e = s.query(db.AuditLog).one()
        assert (e.actor, e.action, e.entity_id) == ("analyst_a", "case_escalate", "CASE-0001")
        assert s.get(db.Case, "CASE-0001").status == "escalated"
        assert audit.verify(s)["ok"]


def test_assistant_tab_maker_checker(seeded):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.text_input[0].input("alice").run()
    create = next(b for b in at.button if "Create STR draft" in b.label)
    create.click().run()
    assert not at.exception
    with db.session(seeded) as s:
        d = s.query(db.StrDraft).one()
        assert (d.maker, d.status, d.generated_by) == ("alice", "draft", "llm:template")

    approve = next(b for b in at.button if "Approve as checker" in b.label)
    approve.click().run()  # alice approving her own draft must be refused
    assert any("Refused" in e.value for e in at.error)
    with db.session(seeded) as s:
        assert s.query(db.StrDraft).one().status == "draft"

    at.sidebar.text_input[0].input("bob").run()
    next(b for b in at.button if "Approve as checker" in b.label).click().run()
    assert not at.exception
    with db.session(seeded) as s:
        d = s.query(db.StrDraft).one()
        assert (d.status, d.checker) == ("approved", "bob")
        assert audit.verify(s)["ok"]
