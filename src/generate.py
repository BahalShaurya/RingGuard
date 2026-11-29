"""Seeded, deterministic synthetic UPI-style payment generator with injected fraud rings.

Run:  python -m src.generate            (writes data/*.parquet and data/manifest.json)

Design notes
- One numpy Generator seeded from the config drives every random draw. Loops only iterate over
  lists in creation order (never sets or dict-of-unknown-order), and the final table is sorted
  with a full tiebreak before txn_ids are assigned, so the same seed gives byte-identical output.
- Fraud is deliberately not clean: mules have camouflage activity, sometimes hold money for days,
  keep a cut, use ordinary mobile IPs, and some are fresh accounts while others are old.
- Legitimate look-alikes copy the fraud shapes: shopkeepers (fan-in then daily cash-out),
  traders (fast large pass-through chains), chit groups (monthly fan-in then fan-out),
  remitters (salary forwarded within hours), families (shared devices), dormant accounts that
  legitimately wake up, and new accounts opened during the period.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import schema as S

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DAY = 86_400
HOUR = 3_600
MINUTE = 60
IST_OFFSET = 19_800  # IST = UTC + 5h30m
CASH = "CASH"  # routing sentinel: "cash out at an agent"


@dataclass(frozen=True)
class GenConfig:
    seed: int = 42
    start: str = "2026-01-01"
    days: int = 120
    # Sized so mules are ~1.5% of accounts (6% inflated precision@k unrealistically).
    # 10 rings per typology so the test period holds enough rings to measure anything.
    n_individuals: int = 21_000
    n_merchants: int = 1_050
    n_retail_traders: int = 100
    n_wholesale_traders: int = 60
    n_employers: int = 250
    n_billers: int = 55
    n_cash_agents: int = 120
    n_cgnat_ips: int = 800
    n_families: int = 1_250
    n_remitters: int = 500
    n_chit_groups: int = 60
    n_dormant_legit: int = 250
    n_group_collectors: int = 800
    n_informal_sellers: int = 800
    frac_new_legit: float = 0.08
    rings_per_typology: int = 10
    mule_camouflage_rate: float = 0.7
    # Phase 11 evasion (all off by default). Applies only to rings starting on/after
    # evasion_from_day. Every evasion draw uses a separate RNG, so the legitimate world and the
    # rings' victims are identical to the baseline; only how the rings move money changes.
    evasion_delay_h: float = 0.0   # extra wait of up to this many hours before each forward
    evasion_split: int = 0         # split each forward into 2..evasion_split smaller payments
    evasion_hops: int = 0          # route each forward through 1..evasion_hops new mule accounts
    evasion_from_day: float = 84.0


class Generator:
    def __init__(self, cfg: GenConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.erng = np.random.default_rng([cfg.seed, 11])  # evasion-only stream
        self._ring_start: dict[str, float] = {}
        self._hop_pool: dict[str, list[str]] = {}
        self._off: dict[tuple[str, str], float] = {}  # evasion delay offset per (ring, account)
        self._n_hop = 0
        self.T = cfg.days * DAY
        self.t0 = pd.Timestamp(cfg.start, tz="UTC")
        self.accounts: list[dict] = []
        self.acct: dict[str, dict] = {}
        self.acct_devices: list[tuple[str, str]] = []
        self.txns: list[tuple] = []
        self.rings: list[dict] = []
        self.ring_members: list[tuple[str, str, str]] = []
        self._n = {"A": 0, "D": 0, "IP": 0, "R": 0}
        self.cgnat = [self._new_ip() for _ in range(cfg.n_cgnat_ips)]

    # ------------------------------------------------------------------ ids and entities
    def _next(self, prefix: str, width: int) -> str:
        self._n[prefix] += 1
        return f"{prefix}{self._n[prefix]:0{width}d}"

    def _new_ip(self) -> str:
        return self._next("IP", 5)

    def _new_device(self) -> str:
        return self._next("D", 6)

    def new_account(self, account_type: str, role: str, created_t: float, active_from=None,
                    device: str | None = None) -> str:
        aid = self._next("A", 6)
        dev = device or self._new_device()
        a = {
            "account_id": aid,
            "account_type": account_type,
            "created_t": float(created_t),
            "active_from": float(max(0.0, created_t) if active_from is None else active_from),
            "home_ip": self._new_ip(),
            "devices": [dev],
            S.GT_ROLE: role,
            S.GT_IS_MULE: 0,
            S.GT_RING_ID: None,
            S.GT_TYPOLOGY: None,
        }
        self.accounts.append(a)
        self.acct[aid] = a
        self.acct_devices.append((aid, dev))
        return aid

    def add_device(self, aid: str, dev: str) -> None:
        if dev not in self.acct[aid]["devices"]:
            self.acct[aid]["devices"].append(dev)
            self.acct_devices.append((aid, dev))

    # ------------------------------------------------------------------ random helpers
    def amt(self, median: float, sigma: float, lo: float, hi: float) -> float:
        return float(round(np.clip(median * np.exp(sigma * self.rng.standard_normal()), lo, hi)))

    def daytime(self, n: int, t_lo: float, t_hi: float) -> np.ndarray:
        """n event times in [t_lo, t_hi), with IST time-of-day peaking in the afternoon."""
        if n <= 0 or t_hi <= t_lo:
            return np.empty(0)
        d_lo, d_hi = int(t_lo // DAY), int(np.ceil(t_hi / DAY))
        out = []
        while len(out) < n:
            k = 2 * (n - len(out)) + 4
            days = self.rng.integers(d_lo, max(d_lo + 1, d_hi), k)
            tod = np.clip(self.rng.normal(15.0, 3.5, k), 6.5, 23.9) * HOUR
            # ~5% of ordinary activity happens at night (00:00-06:30 IST), so night-time
            # mule forwarding is not a free give-away.
            night = self.rng.random(k) < 0.05
            tod[night] = self.rng.uniform(0, 6.5, int(night.sum())) * HOUR
            t = days * DAY + tod - IST_OFFSET
            out.extend(t[(t >= t_lo) & (t < t_hi)].tolist())
        return np.sort(np.array(out[:n]))

    def mule_delay(self, fast: bool = False) -> float:
        if fast:
            return float(self.rng.exponential(8 * MINUTE)) + 30
        u = self.rng.random()
        if u < 0.65:
            return float(self.rng.exponential(25 * MINUTE)) + 60
        if u < 0.9:
            return float(self.rng.uniform(1, 10)) * HOUR
        return float(self.rng.uniform(1, 3)) * DAY

    def pick_ip(self, aid: str, p_home: float = 0.6) -> str:
        if self.rng.random() < p_home:
            return self.acct[aid]["home_ip"]
        return self.cgnat[int(self.rng.integers(len(self.cgnat)))]

    def pick_device(self, aid: str) -> str:
        devs = self.acct[aid]["devices"]
        return devs[0] if len(devs) == 1 or self.rng.random() < 0.85 else devs[-1]

    # ------------------------------------------------------------------ transactions
    def add_txn(self, t, sender, receiver, amount, ttype, fraud=0, ring=None, typology=None,
                device=None, ip=None) -> None:
        if not (0 <= t < self.T) or amount <= 0:
            return
        self.txns.append((
            float(t), sender, receiver, float(amount), ttype,
            device or self.pick_device(sender), ip or self.pick_ip(sender),
            int(fraud), ring, typology,
        ))

    # ------------------------------------------------------------------ population
    def build_population(self) -> None:
        c, r = self.cfg, self.rng
        old = lambda: -float(r.uniform(30, 1500)) * DAY  # noqa: E731

        self.employers = [self.new_account("business", "employer", old()) for _ in range(c.n_employers)]
        self.billers = [self.new_account("business", "biller", old()) for _ in range(c.n_billers)]
        self.cash_agents = [self.new_account("cash_agent", "cash_agent", old())
                            for _ in range(c.n_cash_agents)]
        self.merchants = [self.new_account("merchant", "shopkeeper", old()) for _ in range(c.n_merchants)]
        self.retail_traders = [self.new_account("business", "trader", old())
                               for _ in range(c.n_retail_traders)]
        self.wholesale_traders = [self.new_account("business", "trader", old())
                                  for _ in range(c.n_wholesale_traders)]

        self.individuals = []
        for _ in range(c.n_individuals):
            if r.random() < c.frac_new_legit:  # legit accounts opened during the period
                created = float(r.uniform(0, self.T - 10 * DAY))
            else:
                created = old()
            self.individuals.append(self.new_account("individual", "individual", created))

        idx = r.permutation(len(self.individuals))
        cursor = 0

        def take(k):
            nonlocal cursor
            out = [self.individuals[i] for i in idx[cursor:cursor + k]]
            cursor += k
            return out

        # Families: shared household IP, often one shared phone, frequent transfers.
        self.families = []
        for _ in range(c.n_families):
            members = take(int(r.integers(2, 6)))
            ip = self.acct[members[0]]["home_ip"]
            for m in members:
                self.acct[m]["home_ip"] = ip
                self.acct[m][S.GT_ROLE] = "family_member"
            if r.random() < 0.4:
                shared = self.acct[members[0]]["devices"][0]
                for m in members[1:]:
                    self.add_device(m, shared)
            self.families.append(members)

        self.remitters = take(c.n_remitters)
        for m in self.remitters:
            self.acct[m][S.GT_ROLE] = "remitter"

        self.chit_groups = []
        for _ in range(c.n_chit_groups):
            members = take(int(r.integers(8, 16)))
            self.acct[members[0]][S.GT_ROLE] = "chit_organizer"
            for m in members[1:]:
                self.acct[m][S.GT_ROLE] = "chit_member"
            self.chit_groups.append(members)

        self.dormant_legit = take(c.n_dormant_legit)
        for m in self.dormant_legit:
            a = self.acct[m]
            a[S.GT_ROLE] = "dormant_legit"
            a["created_t"] = -float(r.uniform(200, 1500)) * DAY
            a["active_from"] = float(r.uniform(40, c.days - 10)) * DAY

        # 10% of individuals changed phones and use two devices.
        for aid in self.individuals:
            if r.random() < 0.10:
                self.add_device(aid, self._new_device())

        # Social graph: each individual has a few friends.
        n_ind = len(self.individuals)
        # Friendships are mutual: if A picks B, B also has A (so legit money flows both ways too).
        self.friends = {aid: [] for aid in self.individuals}
        for aid in self.individuals:
            k = int(r.integers(2, 7))
            for i in r.choice(n_ind, k, replace=False):
                b = self.individuals[i]
                if b != aid and b not in self.friends[aid]:
                    self.friends[aid].append(b)
                    self.friends[b].append(aid)
        for fam in self.families:
            for m in fam:
                self.friends[m] = self.friends[m] + [x for x in fam if x != m]

        self.salaried = [a for a in self.individuals if r.random() < 0.65]
        for a in self.remitters + [g[0] for g in self.chit_groups]:
            if a not in self.salaried:
                self.salaried.append(a)
        self.employer_of = {a: self.employers[int(r.integers(len(self.employers)))]
                            for a in self.salaried}
        self.salary_of = {a: self.amt(32_000, 0.5, 9_000, 250_000) for a in self.salaried}

    # ------------------------------------------------------------------ legit behaviour
    def baseline_activity(self, aid: str, scale: float = 1.0) -> None:
        """Everyday spending: shops, friends, bills. Used for individuals and for mule camouflage."""
        r = self.rng
        a = self.acct[aid]
        t_lo = max(a["active_from"], a["created_t"], 0.0)
        span = (self.T - t_lo) / DAY
        if span <= 0:
            return
        act = float(np.exp(0.6 * r.standard_normal())) * scale

        favs = [self.merchants[i] for i in r.choice(len(self.merchants), int(r.integers(3, 9)),
                                                    replace=False)]
        for t in self.daytime(r.poisson(0.30 * act * span), t_lo, self.T):
            self.add_txn(t, aid, favs[int(r.integers(len(favs)))],
                         self.amt(280, 0.9, 10, 25_000), "P2M")

        friends = self.friends.get(aid) or self.individuals[:50]
        for t in self.daytime(r.poisson(0.12 * act * span), t_lo, self.T):
            self.add_txn(t, aid, friends[int(r.integers(len(friends)))],
                         self.amt(900, 1.0, 20, 60_000), "P2P")

        billers = [self.billers[i] for i in r.choice(len(self.billers), 3, replace=False)]
        for t in self.daytime(r.poisson(3 / 30 * span * min(1.0, scale * 2)), t_lo, self.T):
            self.add_txn(t, aid, billers[int(r.integers(3))], self.amt(1100, 0.7, 99, 15_000), "BILL")

        # Cash withdrawals at agents / UPI-ATMs; ~6% of people live mostly on cash.
        heavy_cash = r.random() < 0.06
        rate = (0.12 if heavy_cash else 0.015) * act
        for t in self.daytime(r.poisson(rate * span), t_lo, self.T):
            self.add_txn(t, aid, self.cash_agents[int(r.integers(len(self.cash_agents)))],
                         self.amt(3_000 if heavy_cash else 2_000, 0.6, 100, 40_000), "CASH_OUT")

        # One unusually busy day for ~8% of people (wedding shopping, hospital, a trip).
        if r.random() < 0.08:
            day = float(r.integers(int(t_lo // DAY), self.cfg.days)) * DAY
            for t in self.daytime(int(r.integers(6, 16)), day, day + DAY):
                if r.random() < 0.6:
                    self.add_txn(t, aid, self.merchants[int(r.integers(len(self.merchants)))],
                                 self.amt(2_500, 1.0, 50, 80_000), "P2M")
                else:
                    self.add_txn(t, aid, friends[int(r.integers(len(friends)))],
                                 self.amt(3_000, 1.0, 50, 80_000), "P2P")

    def group_collections(self, n_collectors: int) -> None:
        """Flatmates/trip groups: friends pay one person, who pays the landlord or venue within the
        hour. Legit fan-in followed by a rapid ~100% pass-through."""
        r = self.rng
        collectors = [self.individuals[i] for i in r.choice(len(self.individuals), n_collectors,
                                                            replace=False)]
        for c in collectors:
            if self.acct[c][S.GT_ROLE] == "individual":
                self.acct[c][S.GT_ROLE] = "group_collector"
            lo = max(0.0, self.acct[c]["created_t"])
            friends = self.friends[c]
            for _ in range(int(r.integers(1, 5))):
                t0 = float(self.daytime(1, lo, self.T - DAY)[0]) if self.T - DAY > lo else None
                if t0 is None:
                    break
                share = self.amt(2_000, 0.7, 200, 30_000)
                payers = [friends[i] for i in r.choice(len(friends), min(len(friends),
                                                                         int(r.integers(3, 7))),
                                                       replace=False)]
                times = np.sort(t0 + r.uniform(0, 6 * HOUR, len(payers)))
                for p, t in zip(payers, times, strict=True):
                    self.add_txn(t, p, c, float(round(share * r.uniform(0.95, 1.05))), "P2P")
                total = float(round(share * (len(payers) + 1)))
                t_out = times[-1] + r.uniform(5, 60) * MINUTE
                if r.random() < 0.5:
                    landlord = self.individuals[int(r.integers(len(self.individuals)))]
                    self.add_txn(t_out, c, landlord, total, "P2P")
                else:
                    self.add_txn(t_out, c, self.merchants[int(r.integers(len(self.merchants)))],
                                 total, "P2M")

    def informal_sellers(self, n: int) -> None:
        """Tutors, home bakers, second-hand sellers: many one-off payers (legit high fan-in ratio)."""
        r = self.rng
        sellers = [self.individuals[i] for i in r.choice(len(self.individuals), n, replace=False)]
        for s in sellers:
            if self.acct[s][S.GT_ROLE] == "individual":
                self.acct[s][S.GT_ROLE] = "informal_seller"
            lo = max(0.0, self.acct[s]["created_t"])
            rate = float(r.uniform(0.08, 0.4))
            for t in self.daytime(r.poisson(rate * (self.T - lo) / DAY), lo, self.T):
                buyer = self.individuals[int(r.integers(len(self.individuals)))]
                if buyer != s:
                    self.add_txn(t, buyer, s, self.amt(1_200, 0.8, 50, 40_000), "P2P")

    def salaries(self) -> None:
        r = self.rng
        dates = pd.date_range(self.cfg.start, periods=self.cfg.days, freq="D")
        paydays = [i for i, d in enumerate(dates) if d.day == 1]
        self.salary_events = []
        for aid in self.salaried:
            a = self.acct[aid]
            for d in paydays:
                t = (d + int(r.integers(0, 3))) * DAY + r.uniform(4, 7) * HOUR
                if t < max(a["created_t"], a["active_from"]):
                    continue
                amount = float(round(self.salary_of[aid] * r.uniform(0.97, 1.03)))
                self.add_txn(t, self.employer_of[aid], aid, amount, "SALARY")
                self.salary_events.append((t, aid, amount))

    def remittances(self) -> None:
        """Remitters forward most of each salary home within hours: a legit pass-through."""
        r = self.rng
        home = {aid: [self.individuals[i] for i in r.choice(len(self.individuals),
                                                            int(r.integers(1, 3)), replace=False)]
                for aid in self.remitters}
        for t, aid, amount in self.salary_events:
            if aid not in home:
                continue
            total = amount * r.uniform(0.5, 0.85)
            dests = home[aid]
            t_out = t + r.uniform(0.5, 24) * HOUR
            for dst in dests:
                self.add_txn(t_out, aid, dst, float(round(total / len(dests))), "P2P")
                t_out += r.uniform(1, 30) * MINUTE

    def family_transfers(self) -> None:
        r = self.rng
        for fam in self.families:
            for s in fam:
                for d in fam:
                    if s == d:
                        continue
                    lo = max(0.0, self.acct[s]["created_t"])
                    for t in self.daytime(r.poisson(0.04 * (self.T - lo) / DAY), lo, self.T):
                        self.add_txn(t, s, d, self.amt(2_500, 0.9, 50, 80_000), "P2P")

    def chit_funds(self) -> None:
        """Monthly: every member pays the organizer, who pays the pot to one member."""
        r = self.rng
        for g in self.chit_groups:
            org, members = g[0], g[1:]
            contrib = float(round(r.uniform(2_000, 10_000), -2))
            offset = float(r.uniform(0, 30)) * DAY
            k = 0
            t_cycle = offset
            while t_cycle < self.T:
                pays = self.daytime(len(members), t_cycle, t_cycle + 2 * DAY)
                for m, t in zip(members, pays, strict=False):
                    self.add_txn(t, m, org, contrib, "P2P")
                winner = members[k % len(members)]
                pot = float(round(contrib * len(members) * r.uniform(0.90, 0.97)))
                self.add_txn(t_cycle + r.uniform(2, 4) * DAY, org, winner, pot, "P2P")
                k += 1
                t_cycle += 30 * DAY

    def dormant_wakeups(self) -> None:
        """Legit dormant accounts that wake up, often with one large credit (e.g. a property sale)."""
        r = self.rng
        for aid in self.dormant_legit:
            if r.random() < 0.6:
                src = self.individuals[int(r.integers(len(self.individuals)))]
                t = self.acct[aid]["active_from"] + r.uniform(0, 2) * DAY
                amount = self.amt(60_000, 0.8, 10_000, 500_000)
                self.add_txn(t, src, aid, amount, "P2P")
                if r.random() < 0.5:  # moves it on quickly (own account elsewhere, a relative)
                    dests = [self.individuals[int(r.integers(len(self.individuals)))]
                             for _ in range(int(r.integers(1, 3)))]
                    out = amount * r.uniform(0.7, 1.0)
                    t_out = t + r.uniform(1, 36) * HOUR
                    for d in dests:
                        self.add_txn(t_out, aid, d, float(round(out / len(dests))), "P2P")
                        t_out += r.uniform(2, 30) * MINUTE

    def merchant_and_trader_flows(self) -> None:
        """Shopkeepers settle most of the day's takings each evening (cash-out or supplier);
        retail traders pass supplier money to wholesalers within hours; wholesalers cash out weekly."""
        r = self.rng
        tx = pd.DataFrame(self.txns, columns=["t", "s", "r", "a", "ty", "d", "ip", "f", "ring", "typ"])
        merch = set(self.merchants)
        inbound = tx[tx["r"].isin(merch)].assign(day=lambda x: (x["t"] // DAY).astype(int))
        daily = inbound.groupby(["r", "day"], sort=True)["a"].sum()
        trader_in: dict[str, list] = {t: [] for t in self.retail_traders}
        for (m, d), total in daily.items():
            if r.random() > 0.75:
                continue
            t = d * DAY + r.uniform(20, 23.5) * HOUR - IST_OFFSET
            amount = float(round(total * r.uniform(0.6, 0.95)))
            if r.random() < 0.5:
                self.add_txn(t, m, self.cash_agents[int(r.integers(len(self.cash_agents)))],
                             amount, "CASH_OUT")
            else:
                trader = self.retail_traders[int(r.integers(len(self.retail_traders)))]
                self.add_txn(t, m, trader, amount, "P2M")
                trader_in[trader].append((t, amount))

        wholesale_in: dict[str, list] = {w: [] for w in self.wholesale_traders}
        for trader in self.retail_traders:
            buf, last_t = 0.0, None
            for t, amount in sorted(trader_in[trader]):
                buf += amount
                last_t = t
                if r.random() < 0.4:
                    w = self.wholesale_traders[int(r.integers(len(self.wholesale_traders)))]
                    t_out = t + r.uniform(0.5, 8) * HOUR
                    out = float(round(buf * r.uniform(0.7, 0.95)))
                    self.add_txn(t_out, trader, w, out, "P2M")
                    wholesale_in[w].append((t_out, out))
                    buf = 0.0
            if buf > 0 and last_t is not None:
                w = self.wholesale_traders[0]
                self.add_txn(last_t + HOUR, trader, w, float(round(buf * 0.9)), "P2M")

        for w in self.wholesale_traders:
            for week in range(int(self.T // (7 * DAY)) + 1):
                lo, hi = week * 7 * DAY, (week + 1) * 7 * DAY
                total = sum(a for t, a in wholesale_in[w] if lo <= t < hi)
                if total > 0:
                    self.add_txn(hi + r.uniform(1, 30) * HOUR, w,
                                 self.cash_agents[int(r.integers(len(self.cash_agents)))],
                                 float(round(total * r.uniform(0.5, 0.9))), "CASH_OUT")

    # ------------------------------------------------------------------ fraud rings
    def _new_ring(self, typology: str, start_t: float) -> str:
        rid = self._next("R", 3)
        self.rings.append({"ring_id": rid, "typology": typology, "start_t": start_t})
        self._ring_start[rid] = start_t
        return rid

    # ------------------------------------------------------------------ evasion (Phase 11)
    def _evading(self, rid: str) -> bool:
        c = self.cfg
        active = c.evasion_delay_h > 0 or c.evasion_split > 1 or c.evasion_hops > 0
        return active and self._ring_start[rid] >= c.evasion_from_day * DAY

    def _new_hop_mule(self, rid: str, typology: str) -> str:
        """A fresh intermediary account. Own id/device/ip namespace and no main-RNG draws, so no
        other account, device or ip id changes."""
        e = self.erng
        self._n_hop += 1
        aid, dev, ip = f"A9{self._n_hop:05d}", f"D9{self._n_hop:05d}", f"IP9{self._n_hop:04d}"
        created = self._ring_start[rid] - float(e.uniform(1, 20)) * DAY
        a = {"account_id": aid, "account_type": "individual", "created_t": created,
             "active_from": max(0.0, created), "home_ip": ip, "devices": [dev],
             S.GT_ROLE: "mule_hop", S.GT_IS_MULE: 1, S.GT_RING_ID: rid, S.GT_TYPOLOGY: typology}
        self.accounts.append(a)
        self.acct[aid] = a
        self.acct_devices.append((aid, dev))
        self.ring_members.append((rid, aid, "mule"))
        return aid

    def _evade(self, rid, node, dst, ttype, t_out, amount, typ, dev, ip) -> None:
        """Emit the forward of `amount` from node to dst with delays, splitting and extra hops.

        Timing works on two clocks. The ring's main-RNG decisions run on the original
        ("nominal") timeline, exactly as in the baseline. Evasion delays are carried as an offset
        per (ring, account): the emitted transactions happen at nominal time + offset, and the
        receiver inherits the largest offset at which money reached it. This keeps every
        main-RNG draw, and so the whole legitimate world, identical to the baseline.
        Amounts are not reduced along added hops, so the downstream nominal amounts stay valid."""
        c, e = self.cfg, self.erng
        if c.evasion_hops > 0 and rid not in self._hop_pool:
            self._hop_pool[rid] = [self._new_hop_mule(rid, typ) for _ in range(int(e.integers(2, 5)))]
        base_off = self._off.get((rid, node), 0.0)
        extra = float(e.uniform(0.5, 1.0)) * c.evasion_delay_h * HOUR if c.evasion_delay_h else 0.0
        t0 = t_out + base_off + extra
        k = int(e.integers(2, c.evasion_split + 1)) if c.evasion_split > 1 else 1
        arrivals, first = [], True
        for w in e.dirichlet(np.ones(k)):
            amt = float(round(amount * w))
            t = t0 + (float(e.uniform(0, 6)) * HOUR if k > 1 else 0.0)
            src = node
            path = []
            if c.evasion_hops > 0:
                pool = self._hop_pool[rid]
                n = int(e.integers(1, c.evasion_hops + 1))
                path = [pool[int(i)] for i in e.choice(len(pool), min(n, len(pool)), replace=False)]
            for h in path + [dst]:
                is_last = h == dst
                s_dev = dev if src == node and first else self.acct[src]["devices"][0]
                s_ip = ip if src == node and first else self.acct[src]["home_ip"]
                self.add_txn(t, src, h, amt, ttype if is_last else "P2P", 1, rid, typ,
                             device=s_dev, ip=s_ip)
                first = first and src != node
                if not is_last:
                    t += float(e.exponential(20 * MINUTE)) + 60
                    if c.evasion_delay_h:
                        t += float(e.uniform(0, 0.5)) * c.evasion_delay_h * HOUR
                    src = h
            arrivals.append(t)
        if dst in self.acct:  # a mule: it can only forward after the money really arrived
            self._off[(rid, dst)] = max(self._off.get((rid, dst), 0.0), max(arrivals) - t_out)

    def _send(self, rid, node, hop, t_out, part, typ) -> list:
        """One forward of money from node to hop (or cash-out). Returns [(arrival_t, amount)].
        The main-RNG draws here are exactly those of the original code, evasion or not."""
        r = self.rng
        if hop == CASH:
            dst, ttype = self.cash_agents[int(r.integers(len(self.cash_agents)))], "CASH_OUT"
        else:
            dst, ttype = hop, "P2P"
        if not self._evading(rid):
            self.add_txn(t_out, node, dst, part, ttype, 1, rid, typ, ip=self.pick_ip(node, 0.4))
            return [(t_out, part)]
        ip = self.pick_ip(node, 0.4)
        dev = self.pick_device(node) if (0 <= t_out < self.T and part > 0) else None
        self._evade(rid, node, dst, ttype, t_out, part, typ, dev, ip)
        return [(t_out, part)]  # nominal arrival: downstream main-RNG logic sees the baseline

    def _new_mule(self, rid: str, typology: str, ring_start: float, dormant: bool = False,
                  device: str | None = None) -> str:
        r = self.rng
        if dormant:
            created = -float(r.uniform(200, 800)) * DAY
            active_from = ring_start
        elif r.random() < 0.4:  # freshly opened mule account
            created = ring_start - float(r.uniform(3, 30)) * DAY
            active_from = None
        else:
            created = -float(r.uniform(30, 1200)) * DAY
            active_from = None
        atype = "merchant" if r.random() < 0.15 else "individual"
        aid = self.new_account(atype, "mule", created, active_from, device=device)
        a = self.acct[aid]
        a[S.GT_IS_MULE], a[S.GT_RING_ID], a[S.GT_TYPOLOGY] = 1, rid, typology
        self.ring_members.append((rid, aid, "mule"))
        if not dormant:
            self._camouflage(aid)
        return aid

    def _camouflage(self, aid: str) -> None:
        """Give a mule an ordinary-looking life: friends who pay it, some income, light spending."""
        r = self.rng
        n_ind = len(self.individuals)
        # Mules are often ordinary people: their everyday activity level is drawn around the same
        # range as everyone else's (median set by mule_camouflage_rate), not one fixed low level.
        scale = self.cfg.mule_camouflage_rate * float(np.exp(0.5 * r.standard_normal()))
        friends = [self.individuals[i] for i in r.choice(n_ind, int(r.integers(4, 13)), replace=False)]
        self.friends[aid] = friends
        a = self.acct[aid]
        t_lo = max(a["created_t"], 0.0)
        for t in self.daytime(r.poisson(0.12 * scale * (self.T - t_lo) / DAY), t_lo, self.T):
            self.add_txn(t, friends[int(r.integers(len(friends)))], aid,
                         self.amt(900, 1.0, 20, 60_000), "P2P")
        if r.random() < 0.6:  # salaried like ~65% of everyone else, same paydays
            emp = self.employers[int(r.integers(len(self.employers)))]
            pay = self.amt(22_000, 0.5, 6_000, 120_000)
            dates = pd.date_range(self.cfg.start, periods=self.cfg.days, freq="D")
            for d in [i for i, x in enumerate(dates) if x.day == 1]:
                t = (d + int(r.integers(0, 3))) * DAY + r.uniform(4, 7) * HOUR
                if t >= t_lo:
                    self.add_txn(t, emp, aid, float(round(pay * r.uniform(0.97, 1.03))), "SALARY")
        self.baseline_activity(aid, scale=scale)

    def _victims(self, rid: str, entry: str, n: int, t_lo: float, t_hi: float) -> list:
        """n victims each pay `entry` once. Returns sorted [(t, amount)] arriving at entry."""
        r = self.rng
        pool = [a for a in self.individuals if self.acct[a]["created_t"] < t_lo]
        ttype = "P2M" if self.acct[entry]["account_type"] == "merchant" else "P2P"
        typ = self.acct[entry][S.GT_TYPOLOGY]
        arrivals = []
        for t in self.daytime(n, t_lo, t_hi):
            v = pool[int(r.integers(len(pool)))]
            amount = self.amt(9_000, 0.8, 500, 150_000)
            self.add_txn(t, v, entry, amount, ttype, 1, rid, typ)
            self.ring_members.append((rid, v, "victim"))
            arrivals.append((t, amount))
        return arrivals

    def _route(self, rid, node, incoming, next_hops, fast=False, p_batch=0.5, keep=(0.01, 0.12)):
        """Forward money that arrived at `node` to next hops (or cash out). Returns arrivals per hop."""
        r = self.rng
        typ = self.acct[node][S.GT_TYPOLOGY]
        out = {h: [] for h in next_hops}
        buf = 0.0
        incoming = sorted(incoming)
        for i, (t, amount) in enumerate(incoming):
            buf += amount
            if i < len(incoming) - 1 and r.random() < p_batch:
                continue  # wait for more money before moving it
            total = buf * (1 - r.uniform(*keep))
            buf = 0.0
            n_parts = int(r.integers(1, min(3, len(next_hops)) + 1)) if len(next_hops) > 1 else (
                int(r.integers(1, 3)))
            t_out = t + self.mule_delay(fast)
            for w in r.dirichlet(np.ones(n_parts)):
                hop = next_hops[int(r.integers(len(next_hops)))]
                part = float(round(total * w))
                arrivals = self._send(rid, node, hop, t_out, part, typ)
                if hop != CASH:
                    # One aggregated arrival per forward, so the next mule's main-RNG draws are the
                    # same whether or not the payment was split (keeps the legit world identical).
                    out[hop].append((max(a for a, _ in arrivals), float(sum(b for _, b in arrivals))))
                t_out += float(r.uniform(1, 20)) * MINUTE
        return out

    def _maybe_pair_device(self, mules: list) -> None:
        if len(mules) >= 2 and self.rng.random() < 0.3:
            i, j = self.rng.choice(len(mules), 2, replace=False)
            self.add_device(mules[j], self.acct[mules[i]]["devices"][0])

    def ring_fan_in_fan_out(self, s):
        r, typ = self.rng, "fan_in_fan_out"
        rid = self._new_ring(typ, s)
        collector = self._new_mule(rid, typ, s)
        dists = [self._new_mule(rid, typ, s) for _ in range(int(r.integers(3, 7)))]
        self._maybe_pair_device([collector] + dists)
        arr = self._victims(rid, collector, int(r.integers(8, 21)), s, s + r.uniform(1, 3) * DAY)
        out = self._route(rid, collector, arr, dists)
        for d in dists:
            self._route(rid, d, out[d], [CASH])

    def ring_layering_chain(self, s):
        r, typ = self.rng, "layering_chain"
        rid = self._new_ring(typ, s)
        chain = [self._new_mule(rid, typ, s) for _ in range(int(r.integers(3, 7)))]
        self._maybe_pair_device(chain)
        arr = self._victims(rid, chain[0], int(r.integers(3, 9)), s, s + r.uniform(0.5, 2) * DAY)
        for i, node in enumerate(chain):
            nxt = [chain[i + 1]] if i + 1 < len(chain) else [CASH]
            arr = self._route(rid, node, arr, nxt, keep=(0.005, 0.04)).get(nxt[0], [])

    def ring_circular_flow(self, s):
        r, typ = self.rng, "circular_flow"
        rid = self._new_ring(typ, s)
        cyc = [self._new_mule(rid, typ, s) for _ in range(int(r.integers(3, 7)))]
        self._maybe_pair_device(cyc)
        arr = self._victims(rid, cyc[0], int(r.integers(2, 5)), s, s + DAY)
        t = max(t for t, _ in arr)
        amount = sum(a for _, a in arr)
        for _ in range(int(r.integers(2, 5))):  # money goes round the loop several times
            for i, node in enumerate(cyc):
                nxt = cyc[(i + 1) % len(cyc)]
                t += self.mule_delay()
                amount = float(round(amount * r.uniform(0.97, 1.0)))
                arr = self._send(rid, node, nxt, t, amount, typ)
                t, amount = max(a for a, _ in arr), float(sum(b for _, b in arr))
        self._route(rid, cyc[0], [(t, amount)], [CASH])

    def ring_rapid_pass_through(self, s):
        r, typ = self.rng, "rapid_pass_through"
        rid = self._new_ring(typ, s)
        exits = [self._new_mule(rid, typ, s) for _ in range(int(r.integers(1, 3)))]
        passers = [self._new_mule(rid, typ, s) for _ in range(int(r.integers(4, 9)))]
        self._maybe_pair_device(passers + exits)
        exit_in = {e: [] for e in exits}
        for p in passers:
            arr = self._victims(rid, p, int(r.integers(1, 4)), s, s + r.uniform(1, 4) * DAY)
            out = self._route(rid, p, arr, exits, fast=True, p_batch=0.0, keep=(0.005, 0.05))
            for e in exits:
                exit_in[e] += out[e]
        for e in exits:
            self._route(rid, e, exit_in[e], [CASH])

    def ring_shared_device_cluster(self, s):
        r, typ = self.rng, "shared_device_cluster"
        rid = self._new_ring(typ, s)
        shared = [self._new_device() for _ in range(int(r.integers(1, 3)))]
        mules = [self._new_mule(rid, typ, s) for _ in range(int(r.integers(4, 9)))]
        ring_ip = self._new_ip()
        for m in mules:
            for d in shared:
                self.add_device(m, d)
            self.acct[m]["devices"].insert(0, shared[0])  # the herder's phone is used most
            if r.random() < 0.5:
                self.acct[m]["home_ip"] = ring_ip
        for i, m in enumerate(mules):
            arr = self._victims(rid, m, int(r.integers(1, 5)), s, s + r.uniform(1, 5) * DAY)
            hops = [CASH] if i + 1 == len(mules) or r.random() < 0.7 else [mules[i + 1], CASH]
            self._route(rid, m, arr, hops)
        self.acct_devices = list(dict.fromkeys(self.acct_devices))

    def ring_dormant_then_active(self, s):
        r, typ = self.rng, "dormant_then_active"
        rid = self._new_ring(typ, s)
        exit_ = self._new_mule(rid, typ, s)
        sleepers = [self._new_mule(rid, typ, s, dormant=True) for _ in range(int(r.integers(3, 7)))]
        exit_in = []
        for m in sleepers:
            arr = self._victims(rid, m, int(r.integers(3, 9)), s, s + r.uniform(0.5, 2) * DAY)
            out = self._route(rid, m, arr, [exit_, CASH])
            exit_in += out[exit_]
        self._route(rid, exit_, exit_in, [CASH])

    def inject_rings(self) -> None:
        r, c = self.rng, self.cfg
        makers = [self.ring_fan_in_fan_out, self.ring_layering_chain, self.ring_circular_flow,
                  self.ring_rapid_pass_through, self.ring_shared_device_cluster,
                  self.ring_dormant_then_active]
        jobs = [(float(r.uniform(5, c.days - 12)) * DAY, k)
                for k in range(len(makers)) for _ in range(c.rings_per_typology)]
        for s, k in sorted(jobs):  # chronological, spread over the whole period
            makers[k](s)

    # ------------------------------------------------------------------ run and export
    def run(self) -> dict[str, pd.DataFrame]:
        self.build_population()
        for aid in self.individuals:
            # ~20% are quiet secondary accounts, so "low activity" alone does not mean mule.
            self.baseline_activity(aid, scale=0.25 if self.rng.random() < 0.2 else 1.0)
        self.salaries()
        self.remittances()
        self.family_transfers()
        self.chit_funds()
        self.dormant_wakeups()
        self.group_collections(self.cfg.n_group_collectors)
        self.informal_sellers(self.cfg.n_informal_sellers)
        self.inject_rings()
        self.merchant_and_trader_flows()
        return self.to_frames()

    def iso(self, seconds) -> pd.Series:
        ts = self.t0 + pd.to_timedelta(np.floor(np.asarray(seconds)), unit="s")
        return pd.Series(ts).dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    def to_frames(self) -> dict[str, pd.DataFrame]:
        cols = ["t", S.SENDER, S.RECEIVER, S.AMOUNT, S.TYPE, S.DEVICE, S.IP,
                S.GT_IS_FRAUD, S.GT_RING_ID, S.GT_TYPOLOGY]
        tx = pd.DataFrame(self.txns, columns=cols)
        tx["t"] = np.floor(tx["t"])
        tx = tx.sort_values(["t", S.SENDER, S.RECEIVER, S.AMOUNT, S.TYPE, S.GT_IS_FRAUD],
                            kind="mergesort").reset_index(drop=True)
        tx.insert(0, S.TXN_ID, [f"T{i:08d}" for i in range(1, len(tx) + 1)])
        tx.insert(1, S.TIMESTAMP, self.iso(tx["t"]).values)
        tx = tx.drop(columns="t")[S.TXN_COLUMNS]

        acc = pd.DataFrame([{
            "account_id": a["account_id"],
            "account_type": a["account_type"],
            "created_at": a["created_t"],
            S.GT_ROLE: a[S.GT_ROLE],
            S.GT_IS_MULE: a[S.GT_IS_MULE],
            S.GT_RING_ID: a[S.GT_RING_ID],
            S.GT_TYPOLOGY: a[S.GT_TYPOLOGY],
        } for a in self.accounts])
        acc["created_at"] = self.iso(acc["created_at"]).values

        dev = pd.DataFrame(sorted(set(self.acct_devices)), columns=["account_id", S.DEVICE])

        members = pd.DataFrame(sorted(set(self.ring_members)), columns=["ring_id", "account_id", "role"])
        fraud = tx[tx[S.GT_IS_FRAUD] == 1]
        victim_tx = fraud[fraud[S.SENDER].isin(members.loc[members.role == "victim", "account_id"])
                          & fraud[S.RECEIVER].isin(members.loc[members.role == "mule", "account_id"])]
        rings = pd.DataFrame(self.rings)[["ring_id", "typology"]]
        g = fraud.groupby(S.GT_RING_ID)[S.TIMESTAMP]
        rings["first_txn"] = rings["ring_id"].map(g.min())
        rings["last_txn"] = rings["ring_id"].map(g.max())
        rings["n_mules"] = rings["ring_id"].map(members[members.role == "mule"].groupby("ring_id").size())
        rings["n_victims"] = rings["ring_id"].map(
            members[members.role == "victim"].groupby("ring_id")["account_id"].nunique())
        rings["victim_loss"] = rings["ring_id"].map(victim_tx.groupby(S.GT_RING_ID)[S.AMOUNT].sum())
        rings["n_fraud_txns"] = rings["ring_id"].map(fraud.groupby(S.GT_RING_ID).size())
        return {"transactions": tx, "accounts": acc, "account_devices": dev,
                "rings": rings, "ring_members": members}


def frame_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def save(frames: dict[str, pd.DataFrame], cfg: GenConfig, out_dir: Path = DATA_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"config": asdict(cfg), "files": {}}
    for name, df in frames.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        manifest["files"][name] = {"rows": len(df), "sha256": frame_hash(df)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), newline="\n")
    return manifest


def summarize(frames: dict[str, pd.DataFrame]) -> str:
    tx, acc, rings = frames["transactions"], frames["accounts"], frames["rings"]
    lines = []
    lines.append(f"Period: {tx[S.TIMESTAMP].min()} -> {tx[S.TIMESTAMP].max()}")
    lines.append(f"Transactions: {len(tx):,}   fraud: {tx[S.GT_IS_FRAUD].sum():,} "
                 f"({tx[S.GT_IS_FRAUD].mean():.3%})")
    lines.append(f"Accounts: {len(acc):,}   mules: {acc[S.GT_IS_MULE].sum():,} "
                 f"({acc[S.GT_IS_MULE].mean():.2%})   "
                 f"devices: {frames['account_devices'][S.DEVICE].nunique():,}")
    lines.append("\nTransactions by type (fraud share):")
    t = tx.groupby(S.TYPE).agg(n=(S.TXN_ID, "size"), fraud=(S.GT_IS_FRAUD, "sum"))
    t["fraud_share"] = (t["fraud"] / t["n"]).map("{:.2%}".format)
    lines.append(t.to_string())
    lines.append("\nAccounts by ground-truth role:")
    lines.append(acc[S.GT_ROLE].value_counts().to_string())
    lines.append("\nRings by typology:")
    rt = rings.groupby("typology").agg(rings=("ring_id", "size"), mules=("n_mules", "sum"),
                                       victims=("n_victims", "sum"), fraud_txns=("n_fraud_txns", "sum"),
                                       victim_loss_inr=("victim_loss", "sum"))
    lines.append(rt.to_string())
    lines.append(f"\nTotal victim loss: INR {rings['victim_loss'].sum():,.0f}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=GenConfig.seed)
    p.add_argument("--out", type=Path, default=DATA_DIR)
    args = p.parse_args()
    cfg = GenConfig(seed=args.seed)
    frames = Generator(cfg).run()
    manifest = save(frames, cfg, args.out)
    print(summarize(frames))
    print(f"\nWrote {len(manifest['files'])} tables to {args.out}")
    print(f"transactions sha256: {manifest['files']['transactions']['sha256'][:16]}...")


if __name__ == "__main__":
    main()
