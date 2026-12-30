"""The resumable step runner of phase P3 (and of the reverse migration): one connection with the staged files and
``work.db`` attached, every file in ``journal_mode=DELETE``, so a step's rows, or a chunk's rows with its high-water,
commit in one super-journal transaction across files and a kill rolls every file back together.

Connection schemas: ``main`` is the target ``state.db``, ``pj`` its ``projections.db``, ``pl`` its ``payloads.db``,
``w`` the ``work.db`` ledger and planning tables, ``old`` the source opened ``mode=ro&immutable=1``.

``step_hook(name, point)`` is called at every step and chunk boundary (``point`` is ``"entry"`` or
``"chunk:<lo>"``); it does nothing in the product and is the one seam the kill tests patch.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = ["WORK_LEDGER_DDL", "ChunkedStep", "Ctx", "Step", "open_attached", "open_work", "run", "step_hook"]

WORK_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS w.steps(name TEXT PRIMARY KEY, status TEXT NOT NULL, hw INTEGER, seconds REAL, counts TEXT,
  finished REAL, resumed_from INTEGER);
CREATE TABLE IF NOT EXISTS w.counts(name TEXT PRIMARY KEY, n INTEGER NOT NULL);
"""


def step_hook(name: str, point: str) -> None:
    """Called at each step entry and before each chunk; the product does nothing here."""


@dataclass
class Ctx:
    """What a step function gets: the attached connection, the run clock and the chunk size."""

    conn: sqlite3.Connection
    now: float
    chunk: int = 20_000
    extra: dict[str, Any] = field(default_factory=dict)

    def count(self, name: str, n: int) -> None:
        """Record counter ``name`` (replacing an earlier value) in ``w.counts``."""
        self.conn.execute("INSERT INTO w.counts(name, n) VALUES (?, ?) ON CONFLICT(name) DO UPDATE SET n = excluded.n",
                          (name, int(n or 0)))

    def one(self, sql: str, args: tuple = ()) -> Any:
        return self.conn.execute(sql, args).fetchone()[0]


@dataclass(frozen=True)
class Step:
    """A step run in one transaction: ``fn(ctx)`` returns its counts."""

    name: str
    fn: Callable[[Ctx], Optional[dict[str, int]]]


@dataclass(frozen=True)
class ChunkedStep:
    """A step run in chunks over ``[lo, hi]`` from ``bounds(ctx)``: ``fn(ctx, lo, hi)`` per chunk, each chunk
    committed with its high-water, so a rerun resumes at ``hw + 1``. ``size`` caps the chunk below the run's chunk
    size for a step whose items are large."""

    name: str
    bounds: Callable[[Ctx], tuple[int, int]]
    fn: Callable[[Ctx, int, int], Optional[dict[str, int]]]
    size: Optional[int] = None


def _sha256(text: Optional[str]) -> Optional[str]:
    """The sha256 the provider names a spilled body by (its UTF-8 bytes)."""
    return None if text is None else hashlib.sha256(str(text).encode("utf-8", "surrogatepass")).hexdigest()


def open_attached(state: Path, projections: Path, payloads: Path, work: Path,
                  source: Optional[Path] = None) -> sqlite3.Connection:
    """The migration connection: ``state`` as main, the siblings, ``work.db`` and the read-only source attached;
    ``v2_sha256(text)`` is registered for the set-based spill."""
    conn = sqlite3.connect(str(state), uri=True, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.create_function("v2_sha256", 1, _sha256, deterministic=True)
    conn.execute("ATTACH DATABASE ? AS pj", (str(projections),))
    conn.execute("ATTACH DATABASE ? AS pl", (str(payloads),))
    conn.execute("ATTACH DATABASE ? AS w", (str(work),))
    if source is not None:
        conn.execute("ATTACH DATABASE ? AS old", (f"{source.resolve().as_uri()}?mode=ro&immutable=1",))
    for schema in ("main", "pj", "pl", "w"):
        conn.execute(f"PRAGMA {schema}.journal_mode = DELETE")
        conn.execute(f"PRAGMA {schema}.synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = OFF")  # checked per file in P5 (PRAGMA foreign_key_check)
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.executescript(WORK_LEDGER_DDL)
    return conn


def open_work(path: Path) -> sqlite3.Connection:
    """``work.db`` alone, with its ledger tables, for the bookkeeping outside a step run."""
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute("PRAGMA journal_mode = DELETE")
    conn.executescript(WORK_LEDGER_DDL.replace("w.", "main."))
    return conn


def _status(conn: sqlite3.Connection, name: str) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT status, hw, counts, seconds FROM w.steps WHERE name = ?", (name,)).fetchone()


def _in_txn(conn: sqlite3.Connection, body: Callable[[], Any]) -> Any:
    conn.execute("BEGIN IMMEDIATE")
    try:
        out = body()
        conn.execute("COMMIT")
        return out
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _run_step(ctx: Ctx, step: Step) -> dict[str, Any]:
    t0 = time.monotonic()

    def body() -> dict[str, int]:
        counts = step.fn(ctx) or {}
        ctx.conn.execute(
            "INSERT INTO w.steps(name, status, seconds, counts, finished) VALUES (?, 'done', ?, ?, ?)"
            " ON CONFLICT(name) DO UPDATE SET status = 'done', seconds = excluded.seconds, counts = excluded.counts,"
            " finished = excluded.finished", (step.name, time.monotonic() - t0, json.dumps(counts), time.time()))
        return counts

    return {"step": step.name, "counts": _in_txn(ctx.conn, body)}


def _run_chunked(ctx: Ctx, step: ChunkedStep, state: Optional[sqlite3.Row]) -> dict[str, Any]:
    lo, hi = step.bounds(ctx)
    resumed = state is not None and state["hw"] is not None
    start = int(state["hw"]) + 1 if resumed else lo
    totals: dict[str, int] = json.loads(state["counts"] or "{}") if state is not None else {}
    a = start
    size = min(ctx.chunk, step.size) if step.size else ctx.chunk
    while a <= hi:
        b = min(a + size - 1, hi)
        step_hook(step.name, f"chunk:{a}")

        def body(a: int = a, b: int = b) -> None:
            for key, value in (step.fn(ctx, a, b) or {}).items():
                totals[key] = totals.get(key, 0) + value
            ctx.conn.execute(
                "INSERT INTO w.steps(name, status, hw, counts, resumed_from) VALUES (?, 'running', ?, ?, ?)"
                " ON CONFLICT(name) DO UPDATE SET status = 'running', hw = excluded.hw, counts = excluded.counts,"
                " resumed_from = COALESCE(resumed_from, excluded.resumed_from)",
                (step.name, b, json.dumps(totals), start if resumed else None))

        _in_txn(ctx.conn, body)
        a = b + 1
    _in_txn(ctx.conn, lambda: ctx.conn.execute(
        "INSERT INTO w.steps(name, status, hw, counts, finished) VALUES (?, 'done', ?, ?, ?)"
        " ON CONFLICT(name) DO UPDATE SET status = 'done', hw = excluded.hw, counts = excluded.counts,"
        " finished = excluded.finished", (step.name, hi, json.dumps(totals), time.time())))
    return {"step": step.name, "counts": totals, "resumed_from": start if resumed else None}


def run(ctx: Ctx, steps: list[Step | ChunkedStep], progress: Callable[[dict[str, Any]], None] = lambda _r: None
        ) -> list[dict[str, Any]]:
    """Run every step not yet done, in order; returns one record per step (``skipped`` for a done one)."""
    out = []
    for step in steps:
        state = _status(ctx.conn, step.name)
        if state is not None and state["status"] == "done":
            out.append({"step": step.name, "skipped": True})
            continue
        step_hook(step.name, "entry")
        record = _run_chunked(ctx, step, state) if isinstance(step, ChunkedStep) else _run_step(ctx, step)
        progress(record)
        out.append(record)
    return out
