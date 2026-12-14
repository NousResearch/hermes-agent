"""The spend-reserve ledger: one SQLite file per profile, shared by every process on that home.

Every model call books its estimated cost as a ``held`` row inside one ``BEGIN IMMEDIATE``
transaction that also re-reads what is already spent and in flight, so two callers (threads or
processes) cannot both take the last of an allowance. The row is settled to the actual cost when
the call returns, or released when it fails or is stopped. A held row whose process died is
released after ``hold_ttl_seconds``.

Amounts are local estimates from the rates the user configured. They are not a provider bill and
reserving them reserves nothing at the provider.
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable, Mapping, Optional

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
    updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS entries_period ON entries(period, state);
"""

# A held row counts at its estimate, a settled row at its actual amount; nothing else counts.
_COUNTED = "CASE state WHEN 'held' THEN estimate WHEN 'settled' THEN amount ELSE 0 END"


@dataclass(frozen=True)
class Policy:
    """Parsed ``plugins.entries.spend-reserve.settings``; every limit is optional."""

    daily_usd: Optional[float] = None
    per_task_usd: Optional[float] = None
    reserves: Mapping[str, float] = field(default_factory=dict)
    prices: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    allow_unpriced: bool = False
    default_output_tokens: int = 4096
    hold_ttl_seconds: float = 900.0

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
        prices = {
            str(model): {"input": float(rates.get("input", 0)), "output": float(rates.get("output", 0))}
            for model, rates in (raw.get("prices") or {}).items() if isinstance(rates, Mapping)
        }
        return cls(
            daily_usd=money("daily_usd"), per_task_usd=money("per_task_usd"), reserves=reserves,
            prices=prices, allow_unpriced=bool(raw.get("allow_unpriced", False)),
            default_output_tokens=int(raw.get("default_output_tokens") or 4096),
            hold_ttl_seconds=float(raw.get("hold_ttl_seconds") or 900.0),
        )

    def rates_for(self, model: str) -> Optional[Mapping[str, float]]:
        """The configured per-million rates for *model* (exact name, then the part after the last
        ``/``), or None when the user has not priced it."""
        model = model or ""
        return self.prices.get(model) or self.prices.get(model.rsplit("/", 1)[-1])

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
    task_used: float = 0.0


def today() -> str:
    return datetime.now().astimezone().date().isoformat()


class Ledger:
    """Check-and-book under one write transaction; *connect* opens the profile's ledger file."""

    def __init__(self, connect: Callable[[], sqlite3.Connection], clock: Callable[[], float] = time.time):
        self._connect = connect
        self._clock = clock

    def _open(self) -> sqlite3.Connection:
        conn = self._connect()
        conn.isolation_level = None  # explicit BEGIN IMMEDIATE below
        conn.execute("PRAGMA busy_timeout = 15000")
        conn.executescript(SCHEMA)
        return conn

    def _expire_stale(self, conn: sqlite3.Connection, ttl: float) -> None:
        now = self._clock()
        conn.execute("UPDATE entries SET state = 'released', reason = 'expired', updated = ? "
                     "WHERE state = 'held' AND created < ?", (now, now - ttl))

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
              period: Optional[str] = None) -> Decision:
        """Book *estimate* for one call, or refuse it. *job* is the reserved job's name when the
        call works for one (its subagents included), else ``""`` (discretionary work)."""
        period = period or today()
        job = job if job in policy.reserves else ""
        conn = self._open()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._expire_stale(conn, policy.hold_ttl_seconds)
            spent = self._sum(conn, "period = ? AND state = 'settled'", (period,))
            in_flight = self._sum(conn, "period = ? AND state = 'held'", (period,))
            set_aside = self._unspent_reserves(conn, period, policy, "", 0.0)
            task_used = self._sum(conn, "tree = ?", (tree,))
            base = Decision(False, spent=spent, in_flight=in_flight, set_aside=set_aside, task_used=task_used)
            if estimate is None:
                if policy.limited and not policy.allow_unpriced:
                    self._record_refusal(conn, period, tree, job, model, 0.0, "unpriced")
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
                self._record_refusal(conn, period, tree, job, model, estimate, reason)
                conn.execute("COMMIT")
                return replace(base, reason=reason, estimate=estimate)
            entry_id = uuid.uuid4().hex
            now = self._clock()
            conn.execute(
                "INSERT INTO entries (id, period, tree, job, kind, model, estimate, amount, state, "
                "created, updated) VALUES (?, ?, ?, ?, 'call', ?, ?, 0, 'held', ?, ?)",
                (entry_id, period, tree, job, model, estimate, now, now))
            conn.execute("COMMIT")
            return replace(base, granted=True, entry_id=entry_id, estimate=estimate)
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _record_refusal(self, conn, period, tree, job, model, estimate, reason) -> None:
        now = self._clock()
        conn.execute(
            "INSERT INTO entries (id, period, tree, job, kind, model, estimate, amount, state, reason, "
            "created, updated) VALUES (?, ?, ?, ?, 'call', ?, ?, 0, 'refused', ?, ?, ?)",
            (uuid.uuid4().hex, period, tree, job, model, estimate, reason, now, now))

    def _write(self, sql: str, args: tuple) -> None:
        conn = self._open()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(sql, args)
            conn.execute("COMMIT")
        finally:
            conn.close()

    def settle(self, entry_id: str, amount: float) -> None:
        """Replace a held estimate with the call's actual cost."""
        self._write("UPDATE entries SET state = 'settled', amount = ?, updated = ? WHERE id = ?",
                    (max(0.0, amount), self._clock(), entry_id))

    def release(self, entry_id: str, reason: str) -> None:
        """Give a held estimate back (the call failed, was stopped, or the provider refused it)."""
        self._write("UPDATE entries SET state = 'released', reason = ?, updated = ? "
                    "WHERE id = ? AND state = 'held'", (reason, self._clock(), entry_id))

    def record(self, *, tree: str, job: str, kind: str, model: str, amount: float,
               period: Optional[str] = None) -> None:
        """Book spend that could not be held first (auxiliary calls) at its actual cost."""
        now = self._clock()
        self._write(
            "INSERT INTO entries (id, period, tree, job, kind, model, estimate, amount, state, created, "
            "updated) VALUES (?, ?, ?, ?, ?, ?, 0, ?, 'settled', ?, ?)",
            (uuid.uuid4().hex, period or today(), tree, job, kind, model, max(0.0, amount), now, now))

    def snapshot(self, policy: Policy, period: Optional[str] = None) -> dict[str, Any]:
        """Today's totals, per reserved job and per refusal reason, for the status report."""
        period = period or today()
        conn = self._open()
        try:
            self._expire_stale(conn, policy.hold_ttl_seconds)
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
                "jobs": jobs, "refusals": refusals,
            }
        finally:
            conn.close()
