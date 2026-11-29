"""SQLite case database (SQLAlchemy ORM).

Phase 5 tables: rings, ring_members, ring_txns, cases. Later phases add the audit log and STR
drafts to the same database.
"""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import Float, ForeignKey, Integer, String, Text, create_engine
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


def get_engine(path: Path = DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{path}", future=True)


def reset_db(engine) -> None:
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def session(engine) -> Session:
    return Session(engine, future=True)
