"""The spend-reserve ledger: one SQLite file per profile, shared by every process on that home.

Every model call books its estimated cost as a ``held`` row inside one ``BEGIN IMMEDIATE``
transaction that also re-reads what is already spent and in flight, so two callers (threads or
processes) cannot both take the last of an allowance. The row is settled to the actual cost when
the call returns (or its stream ends), or released when it fails or is stopped. A held row stays
held for as long as the process that booked it is alive (``owners.py``); only a row whose owner
exited without settling is given back, however long ago it was booked.

Amounts are local estimates from the rates the user configured. They are not a provider bill and
reserving them reserves nothing at the provider.
"""

from __future__ import annotations

import math
import sqlite3
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from . import owners as _owners

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id TEXT PRIMARY KEY,
    period TEXT NOT NULL,
    tree TEXT NOT NULL,
    job TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    estimate REAL NOT NULL DEFAULT 0,
    amount REAL NOT NULL DEFAULT 0,
    state TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL,
    updated REAL NOT NULL,
    owner TEXT NOT NULL DEFAULT '',
    basis TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS entries_period ON entries(period, state);
"""
# Columns added after the first schema; an older ledger file gains them on open.
_LATER_COLUMNS = {"owner": "TEXT NOT NULL DEFAULT ''", "basis": "TEXT NOT NULL DEFAULT ''"}

# A held row counts at its estimate, a settled row at its actual amount; nothing else counts.
_COUNTED = "CASE state WHEN 'held' THEN estimate WHEN 'settled' THEN amount ELSE 0 END"


def _parse_rates(raw: Any) -> Optional[Mapping[str, float]]:
    """A missing price is not a declaration that the model is free."""
    if not isinstance(raw, Mapping):
        return None
    rates = {}
    for name in ("input", "output"):
        value = raw.get(name)
        if isinstance(value, bool):
            return None
        try:
            rate = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(rate) or rate < 0:
            return None
        rates[name] = rate
    return rates


@dataclass(frozen=True)
class Policy:
    """Parsed ``plugins.entries.spend-reserve.settings``; every limit is optional."""

    daily_usd: Optional[float] = None
    per_task_usd: Optional[float] = None
    reserves: Mapping[str, float] = field(default_factory=dict)
    prices: Mapping[str, Optional[Mapping[str, float]]] = field(default_factory=dict)
    allow_unpriced: bool = False
    default_output_tokens: int = 4096

    @property
    def limited(self) -> bool:
        return self.daily_usd is not None or self.per_task_usd is not None

    @classmethod
    def from_settings(cls, raw: Any) -> Policy:
        raw = raw if isinstance(raw, Mapping) else {}

        def money(key: str) -> Optional[float]:
            value = raw.get(key)
            return None if value is None else max(0.0, float(value))

        reserves = {str(k): max(0.0, float(v)) for k, v in (raw.get("reserves") or {}).items()}
        raw_prices = raw.get("prices")
        prices = ({str(model): _parse_rates(rates) for model, rates in raw_prices.items()}
                  if isinstance(raw_prices, Mapping) else {})
        return cls(
            daily_usd=money("daily_usd"), per_task_usd=money("per_task_usd"), reserves=reserves,
            prices=prices, allow_unpriced=bool(raw.get("allow_unpriced", False)),
            default_output_tokens=int(raw.get("default_output_tokens") or 4096),
        )

    def rates_for(self, model: str) -> Optional[Mapping[str, float]]:
        """The configured per-million rates for *model* (exact name, then the part after the last
        ``/``), or None when the user has not priced it."""
        model = model or ""
        return self.prices.get(model, self.prices.get(model.rsplit("/", 1)[-1]))

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> Optional[float]:
        rates = self.rates_for(model)
        if rates is None:
            return None
        return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


@dataclass(frozen=True)
class Decision:
    granted: bool
    entry_id: str = ""
    reason: str = ""  # "" | "unpriced" | "task" | "reserve" | "daily"
    estimate: float = 0.0
    spent: float = 0.0
    in_flight: float = 0.0
    set_aside: float = 0.0
    task_spent: float = 0.0
    task_in_flight: float = 0.0


def today() -> str:
    return datetime.now().astimezone().date().isoformat()


class Ledger:
    """Check-and-book under one write transaction; *connect* opens the profile's ledger file and
    *owners_dir* names the directory of owner locks beside it."""

    def __init__(self, connect: Callable[[], sqlite3.Connection], owners_dir: Callable[[], Path],
                 clock: Callable[[], float] = time.time):
        self._connect = connect
        self._owners_dir = owners_dir
        self._clock = clock

    def _open(self) -> sqlite3.Connection:
        conn = self._connect()
        try:
            conn.isolation_level = None  # explicit BEGIN IMMEDIATE below
            conn.execute("PRAGMA busy_timeout = 15000")
            # Create and upgrade under one write lock: two processes opening an older ledger
            # cannot both see a column missing and both add it.
            conn.execute("BEGIN IMMEDIATE")
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    conn.execute(statement)
            have = {row[1] for row in conn.execute("PRAGMA table_info(entries)")}
            for name, decl in _LATER_COLUMNS.items():
                if name not in have:
                    conn.execute(f"ALTER TABLE entries ADD COLUMN {name} {decl}")
            conn.execute("COMMIT")
        except BaseException:
            conn.close()
            raise
        return conn

    def _reclaim_abandoned(self, conn: sqlite3.Connection) -> None:
        """Give back holds whose owning process exited without settling them (inside the caller's
        write transaction). A live owner's hold is never touched, however old it is."""
        owners_dir = self._owners_dir()
        dead = [token for (token,) in conn.execute("SELECT DISTINCT owner FROM entries WHERE state = 'held'")
                if not _owners.is_alive(owners_dir, token)]
        now = self._clock()
        for token in dead:
            conn.execute("UPDATE entries SET state = 'released', reason = 'abandoned', updated = ? "
                         "WHERE state = 'held' AND owner = ?", (now, token))

    @staticmethod
    def _sum(conn: sqlite3.Connection, where: str, args: tuple) -> float:
        return float(conn.execute(f"SELECT COALESCE(SUM({_COUNTED}), 0) FROM entries WHERE {where}",
                                  args).fetchone()[0])

    def _unspent_reserves(self, conn: sqlite3.Connection, period: str, policy: Policy,
                          job: str, extra: float) -> float:
        total = 0.0
        for name, reserve in policy.reserves.items():
            used = self._sum(conn, "period = ? AND job = ?", (period, name))
            if name == job:
                used += extra
            total += max(0.0, reserve - used)
        return total

    def admit(self, *, policy: Policy, tree: str, job: str, model: str, estimate: Optional[float],
              kind: str = "call", period: Optional[str] = None) -> Decision:
        """Book *estimate* for one physical request, or refuse it. *job* is the reserved job's name
        when the call works for one (its subagents included), else ``""`` (discretionary work);
        *kind* is ``call`` (main loop) or ``aux`` (an auxiliary task)."""
        period = period or today()
        job = job if job in policy.reserves else ""
        owner = _owners.claim(self._owners_dir())
        conn = self._open()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._reclaim_abandoned(conn)
            spent = self._sum(conn, "period = ? AND state = 'settled'", (period,))
            in_flight = self._sum(conn, "period = ? AND state = 'held'", (period,))
            set_aside = self._unspent_reserves(conn, period, policy, "", 0.0)
            task_spent = self._sum(conn, "tree = ? AND state = 'settled'", (tree,))
            task_in_flight = self._sum(conn, "tree = ? AND state = 'held'", (tree,))
            task_used = task_spent + task_in_flight
            base = Decision(False, spent=spent, in_flight=in_flight, set_aside=set_aside,
                            task_spent=task_spent, task_in_flight=task_in_flight)
            if estimate is None:
                if policy.limited and not policy.allow_unpriced:
                    self._record_refusal(conn, period, tree, job, kind, model, 0.0, "unpriced")
                    conn.execute("COMMIT")
                    return replace(base, reason="unpriced")
                estimate = 0.0
            reason = ""
            if policy.per_task_usd is not None and task_used + estimate > policy.per_task_usd + 1e-12:
                reason = "task"
            elif policy.daily_usd is not None:
                after = spent + in_flight + estimate
                protected = self._unspent_reserves(conn, period, policy, job, estimate)
                if after > policy.daily_usd + 1e-12:
                    reason = "daily"
                elif after + protected > policy.daily_usd + 1e-12:
                    reason = "reserve"
            if reason:
                self._record_refusal(conn, period, tree, job, kind, model, estimate, reason)
                conn.execute("COMMIT")
                return replace(base, reason=reason, estimate=estimate)
            entry_id = uuid.uuid4().hex
            now = self._clock()
            conn.execute(
                "INSERT INTO entries (id, period, tree, job, kind, model, estimate, amount, state, "
                "created, updated, owner) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'held', ?, ?, ?)",
                (entry_id, period, tree, job, kind, model, estimate, now, now, owner))
            conn.execute("COMMIT")
            return replace(base, granted=True, entry_id=entry_id, estimate=estimate)
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _record_refusal(self, conn, period, tree, job, kind, model, estimate, reason) -> None:
        now = self._clock()
        conn.execute(
            "INSERT INTO entries (id, period, tree, job, kind, model, estimate, amount, state, reason, "
            "created, updated) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'refused', ?, ?, ?)",
            (uuid.uuid4().hex, period, tree, job, kind, model, estimate, reason, now, now))

    def _write(self, sql: str, args: tuple) -> None:
        conn = self._open()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(sql, args)
            conn.execute("COMMIT")
        finally:
            conn.close()

    def settle(self, entry_id: str, amount: float, basis: str = "usage") -> None:
        """Replace a held estimate with the call's cost: ``basis`` is ``usage`` (the provider
        reported tokens) or ``estimate`` (it did not, e.g. a stream that ended early). Only a held
        row settles, so each physical request is counted once."""
        self._write("UPDATE entries SET state = 'settled', amount = ?, basis = ?, updated = ? "
                    "WHERE id = ? AND state = 'held'", (max(0.0, amount), basis, self._clock(), entry_id))

    def release(self, entry_id: str, reason: str) -> None:
        """Give a held estimate back (the call failed, was stopped, or the provider refused it)."""
        self._write("UPDATE entries SET state = 'released', reason = ?, updated = ? "
                    "WHERE id = ? AND state = 'held'", (reason, self._clock(), entry_id))

    def snapshot(self, policy: Policy, period: Optional[str] = None) -> dict[str, Any]:
        """Today's totals, per reserved job and per refusal reason, for the status report."""
        period = period or today()
        conn = self._open()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._reclaim_abandoned(conn)
            conn.execute("COMMIT")
            jobs: dict[str, dict[str, Any]] = {}
            for name, reserve in policy.reserves.items():
                used = self._sum(conn, "period = ? AND job = ?", (period, name))
                last = conn.execute(
                    "SELECT state, reason, updated FROM entries WHERE period = ? AND job = ? "
                    "ORDER BY updated DESC LIMIT 1", (period, name)).fetchone()
                jobs[name] = {"reserve": reserve, "used": used, "kept": max(0.0, reserve - used),
                              "last": None if last is None else
                              {"state": last[0], "reason": last[1], "at": last[2]}}
            refusals = dict(conn.execute(
                "SELECT reason, COUNT(*) FROM entries WHERE period = ? AND state = 'refused' "
                "GROUP BY reason", (period,)).fetchall())
            return {
                "period": period,
                "spent": self._sum(conn, "period = ? AND state = 'settled'", (period,)),
                "in_flight": self._sum(conn, "period = ? AND state = 'held'", (period,)),
                "set_aside": sum(float(j["kept"]) for j in jobs.values()),
                "aux": self._sum(conn, "period = ? AND kind = 'aux'", (period,)),
                "settled_at_estimate": conn.execute(
                    "SELECT COUNT(*) FROM entries WHERE period = ? AND state = 'settled' AND basis = 'estimate'",
                    (period,)).fetchone()[0],
                "jobs": jobs, "refusals": refusals,
            }
        finally:
            conn.close()
