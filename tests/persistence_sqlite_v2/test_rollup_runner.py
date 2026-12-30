"""The sqlite-v2 rollup (``projections/rollup.py``), its job runner (``projections/runner.py``) and the session-list
digest (``housekeeping/projections_maint.py``).

Totals are checked against an oracle: the ledgers read live by the statements the rollup replaced (every entry of the
session against its covers, every usage row against the session's baseline), on the same snapshot. A seeded random
walk over the ledger kinds (entries, covers, part rewrites, usage calls, baselines, folds at random points)
compares the two after every step and proves both retract walks ran.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionCountQuery
from persistence.conversation.usage import TokenCounts, UsageDelta, UsageTotalsQuery
from persistence.housekeeping.maintenance import SESSION_PROJECTION_FIELDS
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.housekeeping import projections_maint
from persistence.sqlite_v2.projections import rollup, runner
from tests.waiting import wait_until
from tests.persistence_sqlite_v2 import statement_counting

MSG = "('message','observation','compaction')"

# ------------------------------------------------------------------ the oracle: the ledgers read live

_ORACLE_COUNTS = f"""SELECT COUNT(*), COALESCE(SUM((
        SELECT COUNT(*) FROM parts p WHERE p.kind = 'tool_call' AND p.message_id = COALESCE(
            (SELECT e.id FROM messages e WHERE e.session_id = ?1 AND e.kind = 'edit' AND e.to_seq = m.seq
               AND e.edit_op = 'prune_rewrite' ORDER BY e.seq DESC LIMIT 1), m.id))), 0)
    FROM messages m WHERE m.session_id = ?1 AND m.kind IN {MSG}
      AND NOT EXISTS (SELECT 1 FROM messages c WHERE c.session_id = ?1 AND c.kind IN ('compaction','prune','rewind')
                      AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)"""
_ORACLE_USAGE = """WITH b AS (SELECT MAX(id) AS abs_id FROM usage WHERE session_id = ?1 AND entry = 'absolute')
    SELECT COALESCE(SUM(u.api_calls), 0), COALESCE(SUM(u.input_tokens), 0), COALESCE(SUM(u.output_tokens), 0),
           COALESCE(SUM(u.cache_read_tokens), 0), COALESCE(SUM(u.cache_write_tokens), 0),
           COALESCE(SUM(u.reasoning_tokens), 0), SUM(COALESCE(u.estimated_cost_usd, 0.0)), SUM(u.actual_cost_usd)
    FROM usage u CROSS JOIN b
    WHERE u.session_id = ?1 AND ((u.entry = 'call' AND u.id > COALESCE(b.abs_id, 0)) OR u.id = b.abs_id)"""


def _latest(column: str, labelled: bool) -> str:
    carried = f" AND {column} IS NOT NULL" if labelled else ""
    return (f"(SELECT {column} FROM usage WHERE session_id = ?1 AND entry IN ('call','absolute'){carried} "
            "ORDER BY id DESC LIMIT 1)")


_ORACLE_LATEST = "SELECT " + ", ".join(
    [_latest(c, False) for c in ("model", "billing_provider", "billing_base_url", "billing_mode")]
    + [_latest(c, True) for c in ("cost_status", "cost_source", "pricing_version")])


def oracle(conn: Any, sid: str) -> rollup.SessionTotals:
    count, tools = conn.execute(_ORACLE_COUNTS, (sid,)).fetchone()
    u = conn.execute(_ORACLE_USAGE, (sid,)).fetchone()
    latest = conn.execute(_ORACLE_LATEST, (sid,)).fetchone()
    return rollup.SessionTotals(count, tools, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], *latest)


# ------------------------------------------------------------------ seeding


@pytest.fixture
def holder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StoreHolder]:
    monkeypatch.setenv(runner.ENV_SWITCH, "0")
    h = StoreHolder(tmp_path / "state.db")
    try:
        yield h
    finally:
        h.close()


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.setenv(runner.ENV_SWITCH, "0")
    home = tmp_path / "home"
    home.mkdir()
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    handle = backend.open(scope)
    handle.ready()
    try:
        yield handle
    finally:
        backend.close()
        _registry.close_all()


class Ledger:
    """Raw ledger rows of the test's sessions, written through the holder."""

    def __init__(self, holder: StoreHolder) -> None:
        self.holder = holder
        self.seq: dict[str, int] = {}

    def session(self, sid: str, *, created_at: float = 1.0) -> str:
        with self.holder.write_txn() as conn:
            conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
            conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, 'uid:1', 'cli', ?)",
                         (sid, created_at))
        self.seq[sid] = 0
        return sid

    def entry(self, sid: str, *, kind: str = "message", role: Optional[str] = "user", body: Optional[str] = "hello",
              tools: int = 0, cover: Optional[tuple[int, int]] = None, edit_op: Optional[str] = None,
              at: Optional[float] = None) -> int:
        self.seq[sid] += 1
        seq = self.seq[sid]
        lo, hi = cover if cover else (None, None)
        with self.holder.write_txn() as conn:
            mid = conn.execute(
                "INSERT INTO messages(session_id, seq, kind, role, created_at, from_seq, to_seq, edit_op) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (sid, seq, kind, role if kind in ("message", "observation", "compaction") else None,
                 float(seq) if at is None else at, lo, hi, edit_op)).lastrowid
            if body is not None:
                conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 0, 'text', 'plain', ?)",
                             (mid, body))
            for i in range(tools):
                conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, call_id, call_seq, tool_name, body) "
                             "VALUES (?, ?, 'tool_call', 'json', ?, ?, 'terminal', '{}')", (mid, i + 1, f"c{mid}-{i}", seq))
        return seq

    def usage(self, sid: str, entry: str = "call", **cols: Any) -> None:
        values = {"session_id": sid, "entry": entry, "at": time.time(), **cols}
        if entry == "route":
            values.setdefault("api_calls", 0)
        with self.holder.write_txn() as conn:
            conn.execute(f"INSERT INTO usage({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                         tuple(values.values()))


def totals_and_oracle(holder: StoreHolder, sid: str) -> tuple[rollup.SessionTotals, rollup.SessionTotals]:
    with holder.read(snapshot=True) as conn:
        return rollup.read_session_totals(conn, sid), oracle(conn, sid)


def rollup_row(holder: StoreHolder, sid: str) -> Optional[dict[str, Any]]:
    with holder.read() as conn:
        cur = conn.execute("SELECT * FROM pj.session_rollup WHERE session_id = ?", (sid,))
        row = cur.fetchone()
        return dict(zip([d[0] for d in cur.description], row)) if row else None


class Counter:
    """Counted statements one holder runs inside the block."""

    def __init__(self, holder: StoreHolder) -> None:
        self.holder, self.statements = holder, []

    def __enter__(self) -> Counter:
        statement_counting.add_statement_observer(self._see)
        return self

    def __exit__(self, *exc: object) -> None:
        statement_counting.remove_statement_observer(self._see)

    def _see(self, holder: Any, sql: str, many: bool) -> None:
        if holder is self.holder:
            self.statements.append(sql)


# ------------------------------------------------------------------ totals: fast, retract, full


def test_totals_without_a_row_read_the_ledgers_exactly(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1", body="first question")
    led.entry("s1", role="assistant", body="answer", tools=2)
    led.entry("s1", body="second")
    led.entry("s1", kind="compaction", role="assistant", body="summary", cover=(1, 2))
    led.entry("s1", role="assistant", body="after", tools=1)
    led.entry("s1", kind="rewind", body=None, cover=(5, 5))
    led.usage("s1", model="m-old", billing_provider="p", input_tokens=100, output_tokens=10, estimated_cost_usd=0.5)
    led.usage("s1", "absolute", model="m", billing_provider="p", input_tokens=1000, output_tokens=100,
              estimated_cost_usd=2.0)
    led.usage("s1", model="m", billing_provider="p", input_tokens=5, output_tokens=1, estimated_cost_usd=0.25)
    led.usage("s1", "aux", model="m", input_tokens=7, output_tokens=7, estimated_cost_usd=9.0)
    got, want = totals_and_oracle(holder, "s1")
    assert got == want
    assert (got.message_count, got.tool_call_count, got.input_tokens, got.estimated_cost_usd) == (2, 0, 1005, 2.25)
    assert got.actual_cost_usd is None and got.model == "m"
    assert totals_and_oracle(holder, "none")[0] == rollup.SessionTotals()


def test_fold_writes_the_rows_watermarks_and_a_fast_read_is_one_statement(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1", body="hi")
    led.entry("s1", role="assistant", body="ok", tools=2)
    led.usage("s1", input_tokens=10, output_tokens=2, estimated_cost_usd=0.5, cost_status="estimated")
    assert rollup.fold_now(holder) == 1
    row = rollup_row(holder, "s1")
    with holder.read() as conn:
        usage_top = conn.execute("SELECT MAX(id) FROM usage").fetchone()[0]
    assert (row["head_seq"], row["usage_through"], row["live_count"], row["tool_call_count"]) == (2, usage_top, 2, 2)
    assert (row["entry_count"], row["first_user_seq"]) == (2, 1)
    assert (row["input_tokens"], row["estimated_cost_usd"], row["cost_status"]) == (10, 0.5, "estimated")
    with Counter(holder) as counted, holder.read(snapshot=True) as conn:
        assert rollup.read_session_totals(conn, "s1") == oracle(conn, "s1")
    assert len(counted.statements) == 1 + 3                       # p3.totals, then the oracle's three
    led.entry("s1", body="more", tools=1)
    led.usage("s1", input_tokens=1, output_tokens=1, estimated_cost_usd=0.25, cost_status="actual")
    with Counter(holder) as counted, holder.read(snapshot=True) as conn:
        got = rollup.read_session_totals(conn, "s1")
    assert len(counted.statements) == 1                           # an additive tail stays one statement
    assert (got.message_count, got.tool_call_count, got.input_tokens) == (3, 3, 11)
    assert (got.estimated_cost_usd, got.cost_status) == (0.75, "actual")


@pytest.mark.parametrize("walk", ["live", "delta"])
def test_a_cover_in_the_tail_takes_the_smaller_walk(holder: StoreHolder, walk: str, monkeypatch: pytest.MonkeyPatch):
    led = Ledger(holder)
    led.session("s1")
    for k in range(40):
        led.entry("s1", role="user" if k % 2 == 0 else "assistant", tools=k % 3)
    rollup.fold_now(holder)
    if walk == "live":
        led.entry("s1", kind="compaction", role="assistant", body="summary", cover=(1, 38))   # covers almost all
    else:
        led.entry("s1", kind="rewind", body=None, cover=(20, 21))                            # a small rewind
    led.entry("s1", tools=1)
    seen: list[list[tuple[int, int, int, int]]] = []
    real = rollup._walk
    monkeypatch.setattr(rollup, "_walk", lambda conn, sid, ranges: seen.append(list(ranges)) or real(conn, sid, ranges))
    got, want = totals_and_oracle(holder, "s1")
    assert got == want
    signs = {sign for ranges in seen for (_, _, _, sign) in ranges}
    assert signs == ({1} if walk == "live" else {-1, 1})


def test_a_part_rewrite_in_the_tail_takes_the_live_walk(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1", role="assistant", tools=3)
    led.entry("s1", role="assistant", tools=1)
    rollup.fold_now(holder)
    led.entry("s1", kind="edit", body=None, tools=1, cover=(1, 1), edit_op="prune_rewrite")
    got, want = totals_and_oracle(holder, "s1")
    assert got == want and got.tool_call_count == 2


def test_costs_stay_none_until_a_counted_entry_carries_one(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1")
    rollup.fold_now(holder)
    got, want = totals_and_oracle(holder, "s1")
    assert got == want and got.estimated_cost_usd is None and got.actual_cost_usd is None
    led.usage("s1", input_tokens=3)                               # any counted entry initializes estimated_cost_usd to 0.0
    rollup.fold_now(holder)
    got, want = totals_and_oracle(holder, "s1")
    assert got == want and got.estimated_cost_usd == 0.0 and got.actual_cost_usd is None
    led.usage("s1", actual_cost_usd=0.0)                          # actual_cost_usd stays None until carried
    rollup.fold_now(holder)
    got, want = totals_and_oracle(holder, "s1")
    assert got == want and got.estimated_cost_usd == 0.0 and got.actual_cost_usd == 0.0
    led.usage("s1", "absolute", input_tokens=50)    # a baseline without actual_cost_usd resets actual only
    got, want = totals_and_oracle(holder, "s1")
    assert got == want and got.estimated_cost_usd == 0.0 and got.actual_cost_usd is None


def test_sticky_billing_route_parity(holder: StoreHolder):
    led = Ledger(holder)
    # 1. Explicit route after first accounted call survives later calls on other routes.
    led.session("sticky")
    led.usage("sticky", "call", model="m-a", billing_provider="prov-a", billing_base_url="https://a",
              billing_mode="plan", api_calls=1, input_tokens=1)
    led.usage("sticky", "route", billing_provider="prov-set", billing_base_url="https://set", billing_mode="plan")
    led.usage("sticky", "call", model="m-b", billing_provider="prov-b", billing_base_url="https://b",
              billing_mode="included", api_calls=1, input_tokens=1)
    with holder.read() as conn:
        got = rollup.read_session_totals(conn, "sticky")
    assert (got.billing_provider, got.billing_base_url, got.billing_mode) == ("prov-set", "https://set", "plan")

    # 2. Route before usage survives an unaccounted delta, then yields to the first accounted delta.
    led.session("early")
    led.usage("early", "route", billing_provider="prov-set", billing_base_url="https://set", billing_mode="plan")
    led.usage("early", "call", model="m-b", billing_provider="prov-b", billing_base_url="https://b",
              billing_mode="included", api_calls=0, input_tokens=0, actual_cost_usd=0.0)
    with holder.read() as conn:
        got = rollup.read_session_totals(conn, "early")
    assert (got.billing_provider, got.billing_base_url, got.billing_mode) == ("prov-set", "https://set", "plan")
    led.usage("early", "call", model="m-b", billing_provider="prov-b", billing_base_url="https://b",
              billing_mode="included", api_calls=1, input_tokens=1)
    with holder.read() as conn:
        got = rollup.read_session_totals(conn, "early")
    assert (got.billing_provider, got.billing_base_url, got.billing_mode) == ("prov-b", "https://b", "included")

    # 3. A tasked call fills unset route columns and its api_calls end the first-accounted-route window.
    led.session("tasked")
    led.usage("tasked", "call", task="voice_chat", model="m-b", billing_provider="prov-b", billing_base_url="https://b",
              billing_mode="included", api_calls=2, input_tokens=7)
    led.usage("tasked", "call", model="m-a", billing_provider="prov-a", billing_base_url="https://a",
              billing_mode="plan", api_calls=1, input_tokens=1)
    with holder.read() as conn:
        got = rollup.read_session_totals(conn, "tasked")
    assert (got.billing_provider, got.billing_base_url, got.billing_mode) == ("prov-b", "https://b", "included")


def test_random_ledgers_agree_with_the_oracle_after_every_step(holder: StoreHolder, monkeypatch: pytest.MonkeyPatch):
    rng = random.Random(3417)
    led = Ledger(holder)
    walks = {"live": 0, "delta": 0}
    real = rollup._walk

    def watch(conn: Any, sid: str, ranges: Any) -> Any:
        if any(r[0] == 0 for r in ranges):
            walks["delta" if any(r[3] < 0 for r in ranges) else "live"] += 1
        return real(conn, sid, ranges)

    monkeypatch.setattr(rollup, "_walk", watch)
    for session in range(6):
        sid = led.session(f"r{session}")
        for _ in range(70):
            top = led.seq[sid]
            pick = rng.random()
            if pick < 0.40 or top < 3:
                led.entry(sid, kind=rng.choice(["message", "message", "observation"]),
                          role=rng.choice(["user", "assistant"]), tools=rng.randint(0, 2))
            elif pick < 0.50:
                lo = rng.randint(1, top - 1)
                hi = rng.randint(lo, min(top, lo + rng.choice([1, 3, top])))
                kind = rng.choice(["compaction", "prune", "rewind"])
                led.entry(sid, kind=kind, role="assistant" if kind == "compaction" else None,
                          body="s" if kind == "compaction" else None, cover=(lo, hi))
            elif pick < 0.56:
                target = rng.randint(1, top)
                led.entry(sid, kind="edit", body=None, tools=rng.randint(0, 2), cover=(target, target),
                          edit_op="prune_rewrite")
            elif pick < 0.58:
                led.entry(sid, kind="edit", body=None, edit_op="recount")
            elif pick < 0.60:
                led.entry(sid, kind="redaction", body=None)
            elif pick < 0.85:
                entry = rng.choices(["call", "absolute", "aux", "route"], [8, 1, 1, 1])[0]
                cols: dict[str, Any] = {"model": rng.choice(["m1", "m2", None])}
                if entry != "route":
                    cols.update(input_tokens=rng.randint(0, 99), output_tokens=rng.randint(0, 9),
                                estimated_cost_usd=rng.choice([None, 0.25, 0.5]),
                                actual_cost_usd=rng.choice([None, None, 1.0]),
                                cost_status=rng.choice([None, "estimated", "actual"]))
                led.usage(sid, entry, **cols)
            else:
                rollup.fold_now(holder)
            got, want = totals_and_oracle(holder, sid)
            assert got == want, (sid, led.seq[sid])
    assert walks["live"] > 0 and walks["delta"] > 0
    rollup.fold_now(holder)
    for session in range(6):
        sid = f"r{session}"
        row = rollup_row(holder, sid)
        want = totals_and_oracle(holder, sid)[1]
        assert (row["live_count"], row["tool_call_count"], row["input_tokens"]) == (
            want.message_count, want.tool_call_count, want.input_tokens)


# ------------------------------------------------------------------ the fold: guard, forward-only, rollup_state


def test_the_guard_never_resurrects_a_deleted_or_cleared_session(holder: StoreHolder, monkeypatch: pytest.MonkeyPatch):
    led = Ledger(holder)
    for sid in ("gone", "cleared", "kept"):
        led.session(sid)
        led.entry(sid, body=f"{sid} text")
    real = rollup._write_rows

    led.session("refilled")
    led.entry("refilled", role="assistant", tools=2)

    def after_the_read(h: Any, rows: Any, statement: str, **kw: Any) -> int:
        with holder.write_txn() as conn:                     # commits between the fold's snapshot and its write
            conn.execute("DELETE FROM sessions WHERE id = 'gone'")
            conn.execute("DELETE FROM messages WHERE session_id IN ('cleared', 'refilled')")
        led.seq["refilled"] = 0
        led.entry("refilled", role="assistant", tools=0)     # the same seq again, a new entry
        return real(h, rows, statement, **kw)

    monkeypatch.setattr(rollup, "_write_rows", after_the_read)
    assert rollup.fold_now(holder) == 1
    assert rollup_row(holder, "gone") is None and rollup_row(holder, "cleared") is None
    assert rollup_row(holder, "refilled") is None
    assert rollup_row(holder, "kept")["live_count"] == 1
    got, want = totals_and_oracle(holder, "refilled")
    assert got == want and got.tool_call_count == 0


def test_an_older_fold_never_moves_a_row_back(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1")
    with holder.read(snapshot=True) as conn:
        older = rollup._fold_row(conn, "s1", 0)
    led.entry("s1")
    rollup.fold_now(holder)
    rollup._write_rows(holder, [older], rollup._UPSERT, chunk=10)
    assert rollup_row(holder, "s1")["head_seq"] == 2


def test_rollup_state_holds_the_repositories_default_filter_facts(store: Any):
    for n in range(3):
        sid = SessionId(f"c{n}")
        store.sessions.create(NewSession(sid, "cli"))
        store.messages.append_batch(sid, [NewMessage("user", f"q{n}"), NewMessage("assistant", "a")])
        store.usage.queue_usage(sid, UsageDelta(tokens=TokenCounts(input_tokens=10 * (n + 1), output_tokens=1),
                                                api_call_count=1, estimated_cost_usd=0.5))
    store.sessions.create(NewSession(SessionId("empty"), "cli"))
    assert store.usage.flush_usage()
    count, totals = store.sessions.count_sessions(SessionCountQuery()), store.usage.usage_totals(UsageTotalsQuery())
    holder = store.holder()
    rollup.fold_now(holder)
    with holder.read() as conn:
        folded = conn.execute("SELECT session_count, total_tokens, total_cost_usd, folded_at FROM pj.rollup_state").fetchone()
    assert folded[:3] == (count, totals.tokens, totals.cost_usd) and folded[3] > 0
    assert store.sessions.count_sessions(SessionCountQuery()) == count
    assert store.usage.usage_totals(UsageTotalsQuery()) == totals
    store.sessions.create(NewSession(SessionId("late"), "cli"))             # created after the fold: still counted
    assert store.sessions.count_sessions(SessionCountQuery()) == count + 1


def test_the_fold_writer_truncates_its_wal_at_64_mib(holder: StoreHolder):
    assert holder._writers["projections"].execute("PRAGMA journal_size_limit").fetchone()[0] == 67108864


# ------------------------------------------------------------------ previews


def test_previews_read_through_the_first_user_entry(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1", role="assistant", body="system hello")
    led.entry("s1", body="x" * (rollup.PREVIEW_CHARS + 100))
    led.session("s2")
    led.entry("s2", role="assistant", body="no user")
    rollup.fold_now(holder)
    led.entry("s2", body="late question")
    with Counter(holder) as counted, holder.read() as conn:
        previews = rollup.read_batch_previews(conn, ["s1", "s2", "missing", "s1"])
    # The preview read is wider by the replay frame a re-stated request opens with (main 8b0870f13a5).
    assert previews == {"s1": "x" * rollup.PREVIEW_CHARS, "s2": "late question", "missing": None}
    assert len(counted.statements) == 1
    with holder.write_txn() as conn:                            # a redaction reaches the preview at once
        conn.execute("UPDATE parts SET format = 'redacted', body = NULL WHERE message_id = "
                     "(SELECT id FROM messages WHERE session_id = 's1' AND seq = 2)")
    with holder.read() as conn:
        assert rollup.read_batch_previews(conn, ["s1"]) == {"s1": None}


# ------------------------------------------------------------------ reconciliation


def test_reconcile_corrects_drift_in_any_column_and_drops_orphan_rows(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1", tools=1)
    led.session("s2")
    led.entry("s2")
    rollup.fold_now(holder)
    holder.write(lambda conn: conn.execute("UPDATE session_rollup SET live_count = 9 WHERE session_id = 's1'"),
                 file="projections")
    holder.write(lambda conn: conn.execute(
        "UPDATE session_rollup SET entry_count = 99, last_activity_at = 1e15 WHERE session_id = 's2'"),
        file="projections")
    holder.write(lambda conn: conn.execute(
        "INSERT INTO session_rollup(session_id, head_seq, live_count, tool_call_count, last_activity_at) "
        "VALUES ('orphan', 1, 1, 0, 1)"), file="projections")
    report = rollup.reconcile_now(holder, chunk=1)
    assert report == {"sessions": 2, "drift": 2, "gaps": 0, "orphans": 1}
    assert rollup_row(holder, "s1")["live_count"] == 1 and rollup_row(holder, "orphan") is None
    assert rollup_row(holder, "s2")["entry_count"] == 1 and rollup_row(holder, "s2")["last_activity_at"] < 1e15
    with holder.read() as conn:
        full_at, drift = conn.execute("SELECT full_at, drift_rows FROM pj.rollup_state").fetchone()
    assert full_at > 0 and drift == 2


def test_reconcile_reports_sessions_whose_seqs_have_gaps(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1")
    led.seq["s1"] = 3
    led.entry("s1")                                              # seqs 1 and 4
    assert rollup.reconcile_now(holder)["gaps"] == 1
    got, want = totals_and_oracle(holder, "s1")
    assert got == want and got.message_count == 2


# ------------------------------------------------------------------ the session-list digest


def test_the_digest_moves_with_listed_columns_and_messages_only(store: Any):
    holder = store.holder()
    sid = SessionId("pd")
    store.sessions.create(NewSession(sid, "cli"))
    fields, first = projections_maint.session_projection_digest(holder)
    assert fields == SESSION_PROJECTION_FIELDS and len(first) == 16
    revision = projections_maint.session_projection_revision(holder)
    store.sessions.touch_activity(sid, time.time(), description="busy", provenance="agent")
    assert projections_maint.session_projection_digest(holder)[1] == first
    assert projections_maint.session_projection_revision(holder) == revision          # a heartbeat moves neither
    store.sessions.set_title(sid, "renamed")
    second = projections_maint.session_projection_digest(holder)[1]
    assert second != first
    assert projections_maint.session_projection_revision(holder) > revision
    revision = projections_maint.session_projection_revision(holder)
    store.messages.append_batch(sid, [NewMessage("user", "hello")])
    third = projections_maint.session_projection_digest(holder)[1]
    assert third != second
    assert projections_maint.session_projection_revision(holder) > revision
    other = SessionId("pd-later")
    store.sessions.create(NewSession(other, "cli"))
    store.messages.append_batch(other, [NewMessage("user", "newer")])
    rollup.fold_now(holder)
    before = projections_maint.session_projection_digest(holder)[1]
    store.messages.clear_transcript(sid)                         # below the store's newest entry
    assert projections_maint.session_projection_digest(holder)[1] != before


# ------------------------------------------------------------------ the job runner


def test_one_runner_holds_the_lease_until_it_expires_or_is_released(holder: StoreHolder):
    first, second = runner.JobRunner(holder, owner="a"), runner.JobRunner(holder, owner="b")
    now = time.time()
    assert "checkpoint" in first.tick(now)
    assert second.tick(now + 1) == {}
    assert second.tick(now + runner.LEASE_S + 1) != {}            # the first stopped renewing: taken over
    assert first.tick(now + runner.LEASE_S + 2) == {}
    second.release()
    assert first.tick(now + runner.LEASE_S + 3) != {}


def test_jobs_run_at_their_cadence_and_a_failing_job_stays_alone(holder: StoreHolder):
    calls: list[str] = []
    runner.register_job("test.ok", lambda h: calls.append("ok"), every_s=10)
    runner.register_job("test.bad", lambda h: 1 / 0, every_s=10)
    try:
        jobs = runner.JobRunner(holder, owner="a")
        now = time.time()
        out = jobs.tick(now)
        assert "test.ok" in out and "test.bad" in jobs.errors and calls == ["ok"]
        jobs.tick(now + 1)
        assert calls == ["ok"]
        jobs.tick(now + 11)
        assert calls == ["ok", "ok"]
    finally:
        runner.unregister_job("test.ok")
        runner.unregister_job("test.bad")


def test_a_runner_that_lost_its_lease_mid_pass_runs_no_further_job(holder: StoreHolder,
                                                                  monkeypatch: pytest.MonkeyPatch):
    clock = {"now": time.time()}
    monkeypatch.setattr(runner.time, "time", lambda: clock["now"])
    first, second = runner.JobRunner(holder, owner="a"), runner.JobRunner(holder, owner="b")
    taken: list[bool] = []

    def slow(h: Any) -> None:                                    # outlives the lease; the other runner takes over
        if not taken:
            taken.append(True)
            clock["now"] += runner.LEASE_S + 1
            assert second.tick(clock["now"]) != {}

    runner.register_job("test.slow", slow, every_s=60)
    runner.register_job("test.after", lambda h: None, every_s=60)
    try:
        out = first.tick(clock["now"])
        assert "test.slow" in out and "test.after" not in out and not first.keep()
    finally:
        runner.unregister_job("test.slow")
        runner.unregister_job("test.after")


def test_the_rollup_job_folds_on_the_tail_bound_and_the_cadence(holder: StoreHolder, monkeypatch: pytest.MonkeyPatch):
    led = Ledger(holder)
    led.session("s1")
    led.entry("s1")
    jobs = runner.JobRunner(holder, owner="a")
    jobs.tick()
    assert jobs._rollup(holder) is None                         # the first fold waits a cadence
    monkeypatch.setattr(runner, "FOLD_TAIL_ENTRIES", 1)
    assert jobs._rollup(holder) == {"folded": 1}
    monkeypatch.setattr(runner, "FOLD_TAIL_ENTRIES", 5000)
    jobs._last_fold = time.time() - runner.FOLD_EVERY_S
    assert jobs._rollup(holder) == {"folded": 0}
    assert "reconciled" not in (jobs._rollup(holder) or {})
    jobs._since = time.time() - runner.RECONCILE_EVERY_S        # a store never reconciled: six hours of this runner
    out = jobs._rollup(holder)
    assert out["reconciled"]["sessions"] == 1
    assert "reconciled" not in (jobs._rollup(holder) or {})    # full_at now holds the next one off


def test_incremental_vacuum_gives_free_pages_back(holder: StoreHolder, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(runner, "GAP_S", 0)
    with holder.write_txn(file="payloads") as conn:
        conn.executemany("INSERT INTO payloads(sha256, size, media_type, data, created_at) VALUES (?, 4096, 'x', ?, 0)",
                         [(f"{n:064x}", b"z" * 4096) for n in range(300)])
    with holder.write_txn(file="payloads") as conn:
        conn.execute("DELETE FROM payloads")
    freed = runner.JobRunner(holder, owner="a")._vacuum(holder)
    assert freed.get("payloads", 0) > 0
    assert holder._writers["payloads"].execute("PRAGMA freelist_count").fetchone()[0] < 30


def test_payload_gc_deletes_old_unnamed_payloads_only(holder: StoreHolder):
    led = Ledger(holder)
    led.session("s1")
    old = time.time() - runner.PAYLOAD_GC_AGE_S - runner.REFRESH_AFTER_S - 60
    shas = {name: (name * 64)[:64] for name in ("a", "b", "c", "d")}
    with holder.write_txn(file="payloads") as conn:
        for name, sha in shas.items():
            conn.execute("INSERT INTO payloads(sha256, size, media_type, data, created_at) VALUES (?, 1, 'x', X'71', ?)",
                         (sha, time.time() if name == "c" else old))
    seq = led.entry("s1", body=None)
    with holder.write_txn() as conn:
        mid = conn.execute("SELECT id FROM messages WHERE session_id = 's1' AND seq = ?", (seq,)).fetchone()[0]
        conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, body, blob_sha256) "
                     "VALUES (?, 0, 'text', 'plain', 'pre', ?)", (mid, shas["a"]))
        conn.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, payload_json, "
                     "payload_digest, result_sha256, admitted_at, settled_at) VALUES ('t1', 's1', 1, 'uid:1', 'r1', "
                     "'queue', 'terminal', '{}', 'd', ?, 0, 0)", (shas["b"],))
    jobs = runner.JobRunner(holder, owner="a")
    assert "payload_gc" in {job.name for job in jobs.jobs()}      # re-enabled once payload writers refresh created_at (R38)
    assert jobs.tick() is not None and jobs.payload_gc(holder) == 1
    with holder.read() as conn:
        left = {sha for (sha,) in conn.execute("SELECT sha256 FROM pl.payloads")}
    assert left == {shas["a"], shas["b"], shas["c"]}


def test_the_open_hook_runs_one_background_runner_per_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(runner.ENV_SWITCH, "1")
    monkeypatch.setattr(runner, "START_DELAY_S", 0.0)
    monkeypatch.setattr(runner, "TICK_S", 0.05)
    opened: list[int] = []
    real = runner._open_own
    monkeypatch.setattr(runner, "_open_own", lambda path: opened.append(1) or real(path))
    path = tmp_path / "state.db"
    first, second = StoreHolder(path), StoreHolder(path)
    try:
        assert runner.running(path)

        def leased() -> bool:
            with first.read() as conn:
                return conn.execute("SELECT job_holder FROM pj.projection_state").fetchone()[0] is not None

        wait_until(leased, timeout=10)
        first.close()
        assert runner.running(path)                              # the second holder still uses the store
    finally:
        second.close()
    assert not runner.running(path) and opened == [1]
    monkeypatch.setenv(runner.ENV_SWITCH, "0")
    again = StoreHolder(path)
    try:
        with again.read() as conn:                               # the stopping runner gave its lease up
            assert conn.execute("SELECT job_holder FROM pj.projection_state").fetchone()[0] is None
    finally:
        again.close()


def test_the_switch_turns_the_open_hook_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(runner.ENV_SWITCH, "0")
    h = StoreHolder(tmp_path / "state.db")
    try:
        assert not runner.running(tmp_path / "state.db")
    finally:
        h.close()
