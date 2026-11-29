"""SQLite case database (SQLAlchemy ORM).

Case tables (rebuilt by the pipeline): rings, ring_members, ring_txns, cases.
Audit table (never rebuilt, append-only): audit_log. Appends go through src/audit.py.
Set RINGGUARD_DB to use another database file (tests do).
"""
from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import Float, ForeignKey, Integer, String, Text, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "ringguard.db"


class Base(DeclarativeBase):
    pass


class Ring(Base):
    __tablename__ = "rings"
    ring_id: Mapped[str] = mapped_column(String, primary_key=True)
    kind: Mapped[str] = mapped_column(String)  # "ring" (>=2 accounts) or "single"
    risk_score: Mapped[float] = mapped_column(Float)
    max_score: Mapped[float] = mapped_column(Float)
    n_members: Mapped[int] = mapped_column(Integer)
    total_amount: Mapped[float] = mapped_column(Float)  # money moved inside + cashed out
    cash_out_amount: Mapped[float] = mapped_column(Float)
    inbound_external_amount: Mapped[float] = mapped_column(Float)
    n_victims_est: Mapped[int] = mapped_column(Integer)
    n_shared_devices: Mapped[int] = mapped_column(Integer)
    first_txn: Mapped[str | None] = mapped_column(String, nullable=True)
    last_txn: Mapped[str | None] = mapped_column(String, nullable=True)
    top_rules: Mapped[str] = mapped_column(Text, default="")
    members: Mapped[list[RingMember]] = relationship(back_populates="ring", cascade="all, delete-orphan")


class RingMember(Base):
    __tablename__ = "ring_members"
    ring_id: Mapped[str] = mapped_column(ForeignKey("rings.ring_id"), primary_key=True)
    account_id: Mapped[str] = mapped_column(String, primary_key=True)
    score: Mapped[float] = mapped_column(Float)
    rules_fired: Mapped[str] = mapped_column(Text, default="")
    ring: Mapped[Ring] = relationship(back_populates="members")


class RingTxn(Base):
    __tablename__ = "ring_txns"
    ring_id: Mapped[str] = mapped_column(ForeignKey("rings.ring_id"), primary_key=True)
    txn_id: Mapped[str] = mapped_column(String, primary_key=True)
    timestamp: Mapped[str] = mapped_column(String)
    sender_id: Mapped[str] = mapped_column(String)
    receiver_id: Mapped[str] = mapped_column(String)
    amount: Mapped[float] = mapped_column(Float)
    type: Mapped[str] = mapped_column(String)
    flow: Mapped[str] = mapped_column(String)  # inbound_external | internal | cash_out | outbound_external


class Case(Base):
    __tablename__ = "cases"
    case_id: Mapped[str] = mapped_column(String, primary_key=True)
    ring_id: Mapped[str] = mapped_column(ForeignKey("rings.ring_id"), unique=True)
    # open | true_positive | false_positive | escalated
    status: Mapped[str] = mapped_column(String, default="open")
    priority: Mapped[int] = mapped_column(Integer)


class AuditLog(Base):
    """One append-only entry. `hash` = sha256 over this entry's fields plus `prev_hash`."""
    __tablename__ = "audit_log"
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[str] = mapped_column(String)
    actor: Mapped[str] = mapped_column(String)
    action: Mapped[str] = mapped_column(String)
    entity_type: Mapped[str] = mapped_column(String)
    entity_id: Mapped[str] = mapped_column(String)
    payload: Mapped[str] = mapped_column(Text)  # canonical JSON
    prev_hash: Mapped[str] = mapped_column(String)
    hash: Mapped[str] = mapped_column(String, unique=True)


class AppendOnlyError(RuntimeError):
    pass


@event.listens_for(AuditLog, "before_update")
def _no_update(mapper, connection, target):  # ORM-level guard
    raise AppendOnlyError("audit_log is append-only: updates are not allowed")


@event.listens_for(AuditLog, "before_delete")
def _no_delete(mapper, connection, target):
    raise AppendOnlyError("audit_log is append-only: deletes are not allowed")


# Database-level guard: even raw SQL cannot change or remove an entry.
AUDIT_TRIGGERS = [
    """CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
       BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END""",
    """CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
       BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END""",
]

class StrDraft(Base):
    """A draft Suspicious Transaction Report. Maker-checker: the checker who approves must be a
    human other than the maker, and never the LLM that generated it. Enforced twice: the ORM
    event below and the STR_TRIGGERS in the database. Like the audit log, drafts survive case
    rebuilds (case_id is kept as plain text, not a foreign key)."""
    __tablename__ = "str_drafts"
    draft_id: Mapped[str] = mapped_column(String, primary_key=True)
    case_id: Mapped[str] = mapped_column(String)
    ring_id: Mapped[str] = mapped_column(String)
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String)
    generated_by: Mapped[str] = mapped_column(String)  # "llm:template" | "llm:claude" | "llm:ollama"
    maker: Mapped[str] = mapped_column(String)  # human analyst who requested and owns the draft
    status: Mapped[str] = mapped_column(String, default="draft")  # draft | approved | rejected
    checker: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[str] = mapped_column(String)
    decided_at: Mapped[str | None] = mapped_column(String, nullable=True)
    guardrail_notes: Mapped[str] = mapped_column(Text, default="")


class MakerCheckerError(RuntimeError):
    pass


def norm_actor(name: str | None) -> str:
    return (name or "").strip().lower()


def check_maker_checker(d: StrDraft) -> None:
    maker, checker, gen = norm_actor(d.maker), norm_actor(d.checker), norm_actor(d.generated_by)
    if not maker or maker.startswith("llm:"):
        raise MakerCheckerError("the maker must be a named human analyst")
    if d.status in ("approved", "rejected"):
        if not checker:
            raise MakerCheckerError("a decision needs a named checker")
        if checker.startswith("llm:") or checker == gen:
            raise MakerCheckerError("an LLM can draft but never approve or reject")
        if checker == maker:
            raise MakerCheckerError("maker-checker: the checker must be a different person "
                                    "from the maker")


@event.listens_for(StrDraft, "before_insert")
def _str_insert(mapper, connection, target):
    if target.status != "draft" or target.checker is not None:
        raise MakerCheckerError("drafts are created as status 'draft' with no checker")
    check_maker_checker(target)


@event.listens_for(StrDraft, "before_update")
def _str_update(mapper, connection, target):
    from sqlalchemy import inspect as sa_inspect
    state = sa_inspect(target)
    old_status = state.attrs.status.history.deleted
    if old_status and old_status[0] != "draft":
        raise MakerCheckerError("a decided draft is immutable")
    for field in ("maker", "generated_by", "case_id", "ring_id"):
        if state.attrs[field].history.deleted:
            raise MakerCheckerError(f"{field} cannot be changed")
    if target.status != "draft" and state.attrs.content.history.deleted:
        raise MakerCheckerError("content cannot change in the same step as a decision")
    check_maker_checker(target)


@event.listens_for(StrDraft, "before_delete")
def _str_delete(mapper, connection, target):
    raise MakerCheckerError("STR drafts cannot be deleted")


STR_TRIGGERS = [
    """CREATE TRIGGER IF NOT EXISTS str_insert_guard BEFORE INSERT ON str_drafts
       WHEN NEW.status != 'draft' OR NEW.checker IS NOT NULL
            OR lower(trim(NEW.maker)) LIKE 'llm:%' OR trim(NEW.maker) = ''
       BEGIN SELECT RAISE(ABORT, 'maker-checker: invalid new draft'); END""",
    """CREATE TRIGGER IF NOT EXISTS str_decided_immutable BEFORE UPDATE ON str_drafts
       WHEN OLD.status != 'draft'
       BEGIN SELECT RAISE(ABORT, 'maker-checker: decided draft is immutable'); END""",
    """CREATE TRIGGER IF NOT EXISTS str_identity_fixed BEFORE UPDATE ON str_drafts
       WHEN NEW.maker != OLD.maker OR NEW.generated_by != OLD.generated_by
            OR NEW.case_id != OLD.case_id OR NEW.ring_id != OLD.ring_id
       BEGIN SELECT RAISE(ABORT, 'maker-checker: maker/generator cannot change'); END""",
    """CREATE TRIGGER IF NOT EXISTS str_checker_rule BEFORE UPDATE ON str_drafts
       WHEN NEW.status IN ('approved', 'rejected') AND (
            NEW.checker IS NULL OR trim(NEW.checker) = ''
            OR lower(trim(NEW.checker)) = lower(trim(NEW.maker))
            OR lower(trim(NEW.checker)) = lower(trim(NEW.generated_by))
            OR lower(trim(NEW.checker)) LIKE 'llm:%'
            OR NEW.content != OLD.content)
       BEGIN SELECT RAISE(ABORT, 'maker-checker: checker must be a different human'); END""",
    """CREATE TRIGGER IF NOT EXISTS str_no_delete BEFORE DELETE ON str_drafts
       BEGIN SELECT RAISE(ABORT, 'STR drafts cannot be deleted'); END""",
]

CASE_TABLES = [Ring.__table__, RingMember.__table__, RingTxn.__table__, Case.__table__]


def default_path() -> Path:
    return Path(os.environ["RINGGUARD_DB"]) if os.environ.get("RINGGUARD_DB") else DB_PATH


def get_engine(path: Path | None = None):
    path = Path(path) if path else default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}", future=True)
    init_db(engine)
    return engine


def init_db(engine) -> None:
    """Create any missing tables and the audit triggers. Never drops anything."""
    Base.metadata.create_all(engine)
    with engine.begin() as con:
        for sql in AUDIT_TRIGGERS + STR_TRIGGERS:
            con.execute(text(sql))


def reset_case_tables(engine) -> None:
    """Rebuild the case tables only. The audit log and STR drafts are left untouched."""
    Base.metadata.drop_all(engine, tables=list(reversed(CASE_TABLES)))
    init_db(engine)


def session(engine) -> Session:
    return Session(engine, future=True)
