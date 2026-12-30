"""Statement budgets of the sqlite-v2 provider.

Counting convention: a budget counts the top-level SQL statements repository code runs through the holder's
``TrackedConnection`` (``execute`` and ``executemany``), as the holder's statement observers report them: transaction
control (``BEGIN``, ``COMMIT``, ``ROLLBACK``, ``SAVEPOINT``, ``RELEASE``) and ``PRAGMA`` are not counted, and one
``executemany`` counts once however many rows it binds, so foreign-key cascades and bulk inserts never scale a count
with N. A ``sqlite3`` trace callback on every holder connection stays on as a diagnostic: it sees every statement any
connection runs and records as a bypass any statement a non-engine provider module ran on a raw connection, which a
budget then refuses. The cascade control and the N-loop regression below prove the counter itself.

Each domain budget runs only once the provider modules it drives are implemented (``require_implemented``): until
then the case skips naming the stub modules. Scenarios drive the store through the persistence protocols only, and
``test_scenarios_run_on_the_reference_backend`` runs each of them on the in-memory reference backend, so a scenario is
known to be a valid call sequence before the sqlite-v2 verbs it measures exist.
"""

from __future__ import annotations

import atexit
import json
import shutil
import sqlite3
import sys
import tempfile
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pytest

import persistence_assembly
from persistence import AuthorityRefusal, SessionId
from persistence.authority.admissions import AdmissionOutcome
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView, ConversationRequest
from persistence.conversation.sessions import NewSession, SessionLineageKind, SessionQuery, SessionWindow
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.sqlite_v2 import _holder, _lineage, _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2._holder import StoreHolder
from tests.persistence_sqlite_v2.statement_counting import (
    TrackedConnection, TrackedCursor, add_statement_observer, is_counted,
)
from persistence.sqlite_v2.projections import rollup
from tests.contracts._reference import open_reference_backend
from tests.contracts._scopes import MEDIA_ROOT, profile_scope
from tests.persistence_sqlite_v2.conftest import (
    LAYOUTS, is_provider_module, null_params, provider_module, require_implemented,
)

#: Provider modules that run statements on their own raw connections by design (bootstrap, probes, side readers).
ENGINE_MODULES = frozenset({
    "persistence.sqlite_v2._holder", "persistence.sqlite_v2._ddl", "persistence.sqlite_v2._registry",
    "persistence.sqlite_v2.long_read", "persistence.sqlite_v2.sql_registry",
})
_TRACKED_CODE = frozenset({TrackedConnection.execute.__code__, TrackedConnection.executemany.__code__,
                           TrackedCursor._fetch.__code__})

PROJECTION_TABLES = ("search_msg", "search_trigram", "search_doc", "search_state", "session_rollup", "rollup_state")


# ------------------------------------------------------------------ the counter

@dataclass
class Window:
    """What one measured block ran: the counted statements (text, executemany) of the measured holder, the statements
    the trace saw on any holder connection, and the bypasses it found."""

    holder: Optional[StoreHolder]
    statements: list[tuple[str, bool]] = field(default_factory=list)
    traced: list[str] = field(default_factory=list)
    bypasses: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.statements)

    def listing(self) -> str:
        return "\n  ".join(("many " if many else "") + " ".join(sql.split())[:160] for sql, many in self.statements)


_window_lock = threading.Lock()
_window: Optional[Window] = None


def _observe(holder: StoreHolder, sql: str, many: bool) -> None:
    window = _window
    if window is not None and (window.holder is None or holder is window.holder):
        window.statements.append((sql, many))


def _first_provider_frame(start: Any) -> Optional[str]:
    """The module of the first provider-package frame from ``start`` outward, None when none (a test's own call)."""
    frame = start
    while frame is not None:
        if frame.f_code in _TRACKED_CODE:
            return "persistence.sqlite_v2._holder"
        name = frame.f_globals.get("__name__")
        if name and is_provider_module(name):
            return name
        frame = frame.f_back
    return None


def _trace(sql: str) -> None:
    window = _window
    if window is None:
        return
    window.traced.append(sql)
    if sql.startswith("--") or not is_counted(sql):
        return                                                    # trigger programs, transaction control, PRAGMAs
    module = _first_provider_frame(sys._getframe(1))
    if module is not None and module not in ENGINE_MODULES:
        window.bypasses.append(f"{module}: {' '.join(sql.split())[:160]}")


def _hook(conn: Any) -> None:
    conn.set_trace_callback(_trace)


add_statement_observer(_observe)


@pytest.fixture(autouse=True)
def _traced_connections():
    """Every holder connection opened during a test carries the diagnostic trace."""
    _holder.add_connection_hook(_hook)
    try:
        yield
    finally:
        _holder.remove_connection_hook(_hook)


@contextmanager
def measuring(target: Any) -> Iterator[Window]:
    """Count the statements ``target`` (a store handle or a holder) runs inside the block."""
    global _window
    holder = target if isinstance(target, StoreHolder) else target.holder()
    window = Window(holder)
    with _window_lock:
        assert _window is None, "measuring blocks do not nest"
        _window = window
    try:
        yield window
    finally:
        with _window_lock:
            _window = None


def assert_within(window: Window, budget: int, what: str) -> None:
    """``window`` ran at most ``budget`` counted statements and bypassed the counter nowhere."""
    assert not window.bypasses, f"{what}: statements bypassed the tracked connection: {window.bypasses}"
    assert window.count <= budget, f"{what}: {window.count} statements > budget {budget}:\n  {window.listing()}"


def assert_independent_of_n(small: Window, large: Window, what: str) -> None:
    """The same operation over few and many items ran the same number of statements."""
    assert not small.bypasses and not large.bypasses, f"{what}: bypasses {small.bypasses + large.bypasses}"
    assert small.count == large.count, (f"{what}: {small.count} statements for the small set, {large.count} for the "
                                        f"large one: the count grows with N:\n  {large.listing()}")


_WRITE_ACTIONS = frozenset({sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE})
_canonical: list[sqlite3.Connection] = []


def _canonical_connections() -> list[sqlite3.Connection]:
    """One connection per layout over a fresh store with the canonical schema, created on first use and kept for the
    process; nothing is ever written through them."""
    if not _canonical:
        directory = Path(tempfile.mkdtemp(prefix="g1-canonical-"))
        atexit.register(shutil.rmtree, directory, True)
        StoreHolder(directory / "state.db").close()
        for main, attached in LAYOUTS:
            conn = sqlite3.connect(str(directory / main), isolation_level=None, cached_statements=0,
                                   check_same_thread=False)
            for schema, name in attached:
                conn.execute(f"ATTACH DATABASE ? AS {schema}", (str(directory / name),))
            _canonical.append(conn)
        atexit.register(lambda: [conn.close() for conn in _canonical])
    return _canonical


def write_targets(sql: str) -> set[str]:
    """The tables ``sql`` writes, lower-cased, as SQLite itself reports them: the statement is prepared (under
    ``EXPLAIN``, never run) on the canonical schema with an authorizer collecting the table of every insert, update
    and delete it compiles, trigger programs included. Quoting, comments and spacing cannot hide a target. A
    statement that prepares on no layout raises."""
    error: Optional[sqlite3.Error] = None
    for conn in _canonical_connections():
        targets: set[str] = set()

        def authorize(action: int, table: Optional[str], *_rest: Any) -> int:
            if action in _WRITE_ACTIONS and table:
                targets.add(table.lower())
            return sqlite3.SQLITE_OK
        conn.set_authorizer(authorize)
        try:
            conn.execute("EXPLAIN " + sql, null_params(sql)).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such" not in str(exc):
                raise
            error = error or exc
            continue
        finally:
            conn.set_authorizer(None)
        return targets
    assert error is not None
    raise error


def assert_no_projection_writes(window: Window, what: str) -> None:
    """No statement of ``window`` writes a derived table (zero FTS, rollup or counter writes on the turn path)."""
    for sql, _many in window.statements:
        touched = write_targets(sql) & set(PROJECTION_TABLES)
        assert not touched, f"{what}: the turn path wrote {sorted(touched)}: {' '.join(sql.split())[:200]}"


# ------------------------------------------------------------------ stores

@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    """A sqlite-v2 store handle over a fresh profile home, opened (its holder's connections carry the trace)."""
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


@pytest.fixture
def holder(tmp_path: Path) -> Iterator[StoreHolder]:
    h = StoreHolder(tmp_path / "state.db")
    try:
        yield h
    finally:
        h.close()


def _seed_sessions(holder: StoreHolder, ids: list[str], *, messages: int = 0, parts: int = 1) -> None:
    """Rows written by the test through the holder (counted only while measured): sessions, ``messages`` log entries
    each, each entry with ``parts`` text parts."""
    def write(conn: TrackedConnection) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        conn.executemany("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, 'uid:1', 'cli', ?)",
                         [(sid, float(n)) for n, sid in enumerate(ids)])
        for sid in ids:
            for seq in range(1, messages + 1):
                mid = conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) "
                                   "VALUES (?, ?, 'message', 'user', ?)", (sid, seq, float(seq))).lastrowid
                conn.executemany("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, ?, 'text', 'plain', 'x')",
                                 [(mid, k) for k in range(parts)])
    holder.write(write)


# ------------------------------------------------------------------ the counter's own proofs

def test_counting_skips_transaction_control_and_pragmas_and_counts_executemany_once(holder: StoreHolder):
    with measuring(holder) as window:
        with holder.write_txn() as conn:
            conn.execute("INSERT INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
            conn.executemany("INSERT INTO migrations(name, applied_at) VALUES (?, ?)", [(f"m{n}", n) for n in range(40)])
            conn.execute("SAVEPOINT a")
            conn.execute("RELEASE a")
            conn.execute("PRAGMA foreign_keys")
        with holder.read(snapshot=True) as conn:
            assert conn.execute("SELECT COUNT(*) FROM migrations").fetchone() == (40,)
    assert [(sql.split()[0], many) for sql, many in window.statements] == [("INSERT", False), ("INSERT", True),
                                                                          ("SELECT", False)]
    assert any(sql.startswith("BEGIN") for sql in window.traced)        # the trace still saw what was not counted
    assert not window.bypasses


@pytest.mark.parametrize("children", [5, 50])
def test_cascade_control_a_cascading_delete_counts_once(holder: StoreHolder, children: int):
    _seed_sessions(holder, ["root"], messages=children, parts=3)
    with holder.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM parts").fetchone() == (children * 3,)
    with measuring(holder) as window:
        holder.write(lambda conn: conn.execute("DELETE FROM sessions WHERE id = 'root'"))
    assert window.count == 1 and not window.bypasses                     # messages and parts went by FK cascade
    with holder.read() as conn:
        assert conn.execute("SELECT (SELECT COUNT(*) FROM messages) + (SELECT COUNT(*) FROM parts)").fetchone() == (0,)


def test_cascade_control_bulk_writes_do_not_scale_the_count(holder: StoreHolder):
    windows = []
    for n in (5, 50):
        ids = [f"bulk{n}-{k}" for k in range(n)]
        with measuring(holder) as window:
            holder.write(lambda conn: conn.executemany(
                "INSERT INTO migrations(name, applied_at) VALUES (?, 1)", [(sid,) for sid in ids]))
        windows.append(window)
    assert_independent_of_n(*windows, "executemany of N rows")
    assert windows[0].count == 1


_LOOP_MODULE = "persistence.sqlite_v2._loop_probe"
_LOOP_SOURCE = """
def per_session(holder, ids, resolve):
    with holder.read() as conn:
        return [resolve(conn, sid) for sid in ids]

def raw_bypass(holder):
    return holder._writers["state"].execute("SELECT COUNT(*) FROM sessions").fetchone()
"""


def test_n_loop_regression_a_per_session_loop_is_caught(holder: StoreHolder):
    ids = [f"s{k:03d}" for k in range(50)]
    _seed_sessions(holder, ids, messages=1)
    probe = provider_module(_LOOP_MODULE, _LOOP_SOURCE)
    windows = []
    for n in (5, 50):
        with measuring(holder) as window:
            assert probe.per_session(holder, ids[:n], _lineage.resolve_session_id) == ids[:n]
        windows.append(window)
    assert [w.count for w in windows] == [5, 50]
    with pytest.raises(AssertionError, match="grows with N"):
        assert_independent_of_n(*windows, "per-session resolve loop")
    with pytest.raises(AssertionError, match="budget 6"):
        assert_within(windows[1], 6, "per-session resolve loop")
    batched = []                                                          # the set-based control stays constant
    for n in (5, 50):
        with measuring(holder) as window:
            with holder.read(snapshot=True) as conn:
                assert set(rollup.read_batch_previews(conn, ids[:n])) == set(ids[:n])
        batched.append(window)
    assert_independent_of_n(*batched, "batched previews")
    assert_within(batched[1], 1, "batched previews")


def test_the_trace_reports_a_raw_connection_bypass(holder: StoreHolder):
    _seed_sessions(holder, ["s1"])
    probe = provider_module(_LOOP_MODULE, _LOOP_SOURCE)
    with measuring(holder) as window:
        assert probe.raw_bypass(holder) == (1,)
    assert window.count == 0 and len(window.bypasses) == 1 and _LOOP_MODULE in window.bypasses[0]
    with pytest.raises(AssertionError, match="bypassed"):
        assert_within(window, 10, "raw connection")
    with measuring(holder) as window:                                     # the tracked path, and engine statements
        assert probe.per_session(holder, ["s1"], _lineage.resolve_session_id) == ["s1"]
        with holder.read() as conn:
            conn.execute("SELECT 1").fetchone()
    assert window.count == 2 and window.bypasses == []


@pytest.mark.parametrize("sql", [
    "INSERT INTO search_doc(docid) VALUES (1)",
    "UPDATE PJ.SESSION_ROLLUP SET live_count = 1",
    "insert or replace into pj.\"search_msg\"(rowid, content) values (1, 'x')",
    "DELETE FROM rollup_state",
    "WITH r AS (SELECT 1) UPDATE session_rollup SET head_seq = 0",
    "UPDATE search_state SET indexed_through_msg = 1",
    "UPDATE /* fold */ session_rollup SET head_seq = 7",
    "-- purge\nDELETE FROM/**/search_doc WHERE docid = 1",
    "UPDATE 'session_rollup' SET head_seq = 7",
    "DELETE FROM 'pj'.'search_doc' WHERE docid = 1",
    "UPDATE\"session_rollup\" SET head_seq = 7",
    "UPDATE[session_rollup] SET head_seq = 7",
    "UPDATE`session_rollup`SET head_seq = 7",
    "INSERT INTO search_doc(docid) VALUES (?) ON CONFLICT DO NOTHING",
    "INSERT INTO session_rollup(session_id, head_seq) VALUES (?1, ?2) "
    "ON CONFLICT(session_id) DO UPDATE SET head_seq = excluded.head_seq",
])
def test_projection_writes_on_a_measured_path_are_refused(sql: str):
    with pytest.raises(AssertionError, match="the turn path wrote"):
        assert_no_projection_writes(Window(None, statements=[(sql, False)]), "probe")


@pytest.mark.parametrize("sql", [
    "SELECT * FROM session_rollup",
    "WITH r AS (SELECT * FROM pj.session_rollup) SELECT * FROM r",
    "INSERT INTO messages(session_id, seq) SELECT session_id, head_seq + 1 FROM pj.session_rollup",
    "INSERT INTO parts(body) VALUES ('UPDATE session_rollup SET x = 1')",
    "INSERT INTO parts(body) VALUES ('it''s UPDATE session_rollup')",
    "UPDATE usage SET turn_id = NULL WHERE session_id IN (SELECT session_id FROM search_doc)",
    "INSERT INTO messages(session_id, seq) VALUES (?, ?) /* UPDATE session_rollup SET head_seq = 1 */",
])
def test_reads_of_projections_on_a_measured_path_are_allowed(sql: str):
    assert_no_projection_writes(Window(None, statements=[(sql, False)]), "probe")


def test_write_targets_are_what_sqlite_compiles():
    assert write_targets("UPDATE\"session_rollup\" SET head_seq = 7") == {"session_rollup"}
    assert write_targets("INSERT INTO messages(session_id, seq) VALUES (?, ?)") == {"messages"}
    assert write_targets("SELECT 1") == set()
    assert write_targets("UPDATE messages SET seq = @seq WHERE id = $id") == {"messages"}
    with pytest.raises(sqlite3.OperationalError):            # an unpreparable statement fails, never passes empty
        write_targets("UPDATE no_such_table SET x = 1")


# ------------------------------------------------------------------ scenarios (protocol calls only)

PRINCIPAL = "uid:501"


def _tool_call(call_id: str, name: str = "terminal") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps({"cmd": "ls -la"})}}


def exchange(tag: str, *, tool_body: str = "total 0\n" * 40) -> list[NewMessage]:
    """One user question, an assistant tool call, its result and the final answer."""
    call = f"call-{tag}"
    return [NewMessage("user", f"question {tag} about the socket build"),
            NewMessage("assistant", f"checking {tag}", tool_calls=(_tool_call(call),)),
            NewMessage("tool", tool_body, tool_call_id=call, tool_name="terminal"),
            NewMessage("assistant", f"answer {tag}: the cache token page")]


def seed_conversation(store: Any, sid: str, *, exchanges: int = 4, source: str = "cli") -> SessionId:
    session = SessionId(sid)
    store.sessions.create(NewSession(session, source))
    rows = [row for k in range(exchanges) for row in exchange(f"{sid}-{k}")]
    store.messages.append_batch(session, rows)
    return session


def read_display_page(store: Any, sid: SessionId) -> Any:
    """The desktop's latest DISPLAY page with tool previews."""
    return store.messages.read_transcript_page(
        sid, TranscriptRead(view=TranscriptView.DISPLAY, limit=20, latest=True, tool_preview_chars=120))


def seed_branches(store: Any, parent: str, count: int, *, start: int = 0) -> list[SessionId]:
    """``count`` branch children of ``parent``, each with a prompt of its own."""
    out = []
    for k in range(start, start + count):
        child = SessionId(f"{parent}-branch-{k}")
        store.sessions.create(NewSession(child, "cli", parent_session_id=SessionId(parent),
                                         lineage_kind=SessionLineageKind.BRANCH))
        store.messages.append_batch(child, [NewMessage("user", f"branch prompt {k}")])
        out.append(child)
    return out


def assert_branch_rows(rows: tuple[Any, ...], branches: list[SessionId], parent: str) -> None:
    """Every branch is listed as a branch of ``parent``; a first branch message, when served, is its own prompt."""
    by_id = {str(entry.session.session_id): entry for entry in rows}
    for k, child in enumerate(branches):
        entry = by_id[str(child)]
        assert str(entry.session.branched_from) == parent
        assert entry.first_branch_message in (None, f"branch prompt {child.rsplit('-', 1)[1]}"), k


def list_fifty(store: Any, *, preview: bool, pinned: bool = False) -> tuple[Any, ...]:
    """The sidebar's first 50 rows."""
    return store.sessions.list_sessions(SessionQuery(include_pinned=pinned), SessionWindow(limit=50),
                                        include_preview=preview)


def usage_delta(k: int) -> UsageDelta:
    return UsageDelta(tokens=TokenCounts(input_tokens=1200 + k, output_tokens=80 + k), api_call_count=1,
                      estimated_cost_usd=0.002, source="telegram")


def gateway_turn(store: Any, sid: SessionId, k: int, epoch: int, *, key: str = "agent:main:telegram:dm:501") -> None:
    """The store calls of one warm messaging turn through the gateway (41, numbered by step): ingress and
    admission, the drain's claim, prepare, the agent's lease and four 1-row appends with two usage deltas, release,
    post-run and settlement."""
    holder = f"agent-turn-{k}"

    def entry(**extra: Any) -> str:
        return json.dumps({"session_id": str(sid), "k": k, **extra})

    store.lineage.tip(sid)                                                                  # 1
    store.sessions.get(sid)                                                                 # 2
    store.routing.upsert_routing_entry(key, entry(touch=1))                                 # 3
    store.sessions.get(sid)                                                                 # 4
    request = f"rq-{k}"
    store.admissions.find(principal_id=PRINCIPAL, session_id=str(sid), request_id=request)  # 5
    admitted, _ = store.admissions.admit(epoch=epoch, principal_id=PRINCIPAL, session_id=str(sid),
                                         request_id=request, payload={"input": f"question {k}"})  # 6
    store.admissions.list(session_id=str(sid))                                              # 7
    store.admissions.get(admission_id=admitted.admission_id)                                # 8
    claimed = store.admissions.claim(epoch=epoch, session_id=str(sid))                      # 9
    assert claimed, "the drain claims the admitted turn"
    store.lineage.tip(sid)                                                                  # 10
    store.sessions.get(sid)
    store.routing.upsert_routing_entry(key, entry(touch=2))
    store.routing.upsert_routing_entry(key, entry(turn_active=True))                        # 11
    store.lineage.tip(sid)                                                                  # 12
    store.messages.read_conversation(sid, ConversationRequest(repair_alternation=True))
    assert store.coordination.try_acquire_turn_lease(session_id=sid, holder=holder, ttl_seconds=300.0)  # 13
    store.coordination.turn_lease_expires_at(session_id=sid, holder=holder)                 # 14
    store.sessions.get(sid)                                                                 # 15
    store.sessions.touch_activity(sid, description="starting new turn")                    # 16
    store.sessions.get(sid)                                                                 # 17
    store.sessions.prompt_refresh_epoch(sid)                                                # 18
    user, assistant, tool, final = exchange(f"turn-{k}")
    store.messages.append_batch(sid, [user], turn_lease_holder=holder)                      # 22
    store.usage.flush_usage()                                                               # 23
    store.usage.queue_usage(sid, usage_delta(k))                                            # 25
    store.messages.append_batch(sid, [assistant], turn_lease_holder=holder)                 # 26
    store.messages.append_batch(sid, [tool], turn_lease_holder=holder)                      # 28
    store.usage.queue_usage(sid, usage_delta(k + 1))                                        # 30
    store.messages.append_batch(sid, [final], turn_lease_holder=holder)                     # 31
    store.usage.flush_usage()                                                               # 33
    store.coordination.release_turn_lease(session_id=sid, holder=holder)                    # 34
    store.sessions.clear_activity_labels(sid)                                               # 35
    store.sessions.get(sid)                                                                 # 36
    store.routing.upsert_routing_entry(key, entry(touch=4))                                 # 38
    store.routing.record_session_peer(str(sid), source="telegram", user_id="u501", chat_id="c501", chat_type="dm")
    store.sessions.get(sid)                                                                 # 39
    store.routing.upsert_routing_entry(key, entry(turn_active=False))                       # 40
    store.admissions.settled_result(admission_id=claimed.admission_id, epoch=epoch,
                                    generation=claimed.generation)                          # 41
    store.admissions.settle(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
                            outcome=AdmissionOutcome.COMPLETED, result={"final_len": 100, "k": k})  # 42
    store.admissions.get(admission_id=claimed.admission_id)                                 # 43
    store.admissions.list(session_id=str(sid))                                              # 44
    assert not store.admissions.claim(epoch=epoch, session_id=str(sid))
    try:
        store.bindings.receipt(sid)          # the idle-ACP check reads it; a messaging session holds none
    except AuthorityRefusal as refusal:
        assert refusal.reason == "storage_unavailable"


def start_gateway_session(store: Any, sid: str) -> tuple[SessionId, int]:
    session = SessionId(sid)
    store.sessions.create(NewSession(session, "telegram", user_id="u501", chat_id="c501", chat_type="dm",
                                     session_key="agent:main:telegram:dm:501"))
    epoch = store.runtime.begin_epoch(instance_id="g1-gateway")
    return session, epoch


def append_cases(store: Any, sid: SessionId, *, holder: Optional[str] = None,
                 measure: Optional[Callable[[str], Any]] = None) -> None:
    """The turn path's 1-row appends: a user message, an assistant tool call, its tool result, the final
    answer, and a user message past the 64 KiB inline threshold; ``measure(what)`` wraps each."""
    user, assistant, tool, final = exchange("budget")
    large = NewMessage("user", "x" * (70 * 1024))
    for what, row in (("user", user), ("assistant", assistant), ("tool", tool), ("final", final), ("large", large)):
        with measure(what) if measure else nullcontext():
            result = store.messages.append_batch(sid, [row], turn_lease_holder=holder)
        assert result.inserted == 1


def test_scenarios_run_on_the_reference_backend():
    with open_reference_backend() as backend:
        handle: Any = backend.open(profile_scope("profile-a"))
        sid = seed_conversation(handle, "ref-page", exchanges=6)
        page = read_display_page(handle, sid)
        assert len(page.rows) == 20 and page.has_more
        seed_conversation(handle, "ref-root", exchanges=1)
        branches = seed_branches(handle, "ref-root", 3)
        assert_branch_rows(list_fifty(handle, preview=True), branches, "ref-root")
        for n in range(60):
            seed_conversation(handle, f"ref-list-{n:03d}", exchanges=1)
        rows = list_fifty(handle, preview=True)
        assert len(rows) == 50 and all(entry.preview for entry in rows)
        assert "ref-list-000" not in {str(entry.session.session_id) for entry in rows}
        handle.sessions.set_pinned(SessionId("ref-list-000"), True)
        assert "ref-list-000" in {str(entry.session.session_id) for entry in list_fifty(handle, preview=True, pinned=True)}
        assert handle.sessions.get(sid) is not None
        append_cases(handle, seed_conversation(handle, "ref-append", exchanges=1))
        assert handle.coordination.try_acquire_turn_lease(session_id=SessionId("ref-append"), holder="h1")
        append_cases(handle, SessionId("ref-append"), holder="h1")
        handle.usage.queue_usage(SessionId("ref-append"), usage_delta(1))
        gsid, epoch = start_gateway_session(handle, "ref-gateway")
        gateway_turn(handle, gsid, 1, epoch)
        gateway_turn(handle, gsid, 2, epoch)
        outcome = handle.sessions.delete_many([SessionId(f"ref-list-{n:03d}") for n in range(1, 6)], media_root=MEDIA_ROOT)
        assert outcome.deleted == 5


# ------------------------------------------------------------------ the budgets on sqlite-v2

def test_latest_display_page_is_one_statement(store: Any):
    require_implemented("conversation.sessions", "conversation.messages")
    sid = seed_conversation(store, "page", exchanges=10)
    read_display_page(store, sid)                                          # warm the reader pool
    with measuring(store) as window:
        page = read_display_page(store, sid)
    assert len(page.rows) == 20 and page.has_more
    assert_within(window, 1, "latest DISPLAY page with tool previews")


def test_latest_display_page_on_compacted_session_is_one_statement(store: Any):
    require_implemented("conversation.sessions", "conversation.messages")
    sid = seed_conversation(store, "page-compacted", exchanges=40)
    store.messages.compact(
        sid,
        [NewMessage("user", "summary", timestamp=9000.0), NewMessage("assistant", "carried tail", timestamp=9001.0)],
    )
    read_display_page(store, sid)                                          # warm the reader pool
    with measuring(store) as window:
        page = read_display_page(store, sid)
    assert len(page.rows) == 20 and page.has_more
    assert_within(window, 1, "latest DISPLAY page on compacted session")


def _compacted_with_an_undone_turn(store: Any, sid: str, exchanges: int) -> SessionId:
    """A chat compacted in place (its last four rows carried), then a turn appended and undone."""
    session = seed_conversation(store, sid, exchanges=exchanges)
    live = [m.as_openai_message() for m in store.messages.read_conversation(
        session, ConversationRequest(include_row_ids=True))]
    store.messages.compact(session, [NewMessage("user", "[CONTEXT COMPACTION] summary", timestamp=9000.0,
                                                compressed_summary=True), *map(NewMessage.from_live, live[-4:])],
                           carried_tail_count=4)
    store.messages.append(session, NewMessage("user", "undone", timestamp=9100.0))
    store.messages.rewind_user_turn(session, -1)
    return session


def test_later_prompts_read_only_the_prompts_they_return(store: Any):
    """``read_later_prompts`` (C15, main f539b361289): the anchor, its message's first copy, one page of user rows,
    their uids' copies and the newest copies, whatever the chat's length."""
    require_implemented("conversation.sessions", "conversation.messages")
    windows = []
    for n in (12, 48):
        sid = _compacted_with_an_undone_turn(store, f"later-{n}", n)
        anchor = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL, limit=1))[0].id
        store.messages.read_later_prompts(sid, anchor, limit=8)              # warm the reader pool
        with measuring(store) as window:
            found = store.messages.read_later_prompts(sid, anchor, limit=8)
        assert len(found) == 8
        windows.append(window)
    assert_independent_of_n(*windows, "later prompts")
    assert_within(windows[-1], 5, "later prompts")


def test_recall_reads_stay_within_budget(store: Any):
    """Recall windows, bookends and the nearest recall id (C14, main 7b721b69c69, 40d4bd5a786, 3a507a1971a): a page
    each way, and for a page holding archived or undone rows one read of their uids' copies and one of the newest
    copies, whatever the chat's length."""
    require_implemented("conversation.sessions", "conversation.messages")
    by_read: dict[str, list[Window]] = {}
    for n in (12, 48):
        sid = _compacted_with_an_undone_turn(store, f"recall-{n}", n)
        rows = store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))
        anchor, undone = rows[6].id, rows[-1].id
        reads = {
            "recall window": lambda: store.messages.read_around(sid, anchor, exclude_rewound=True),
            "recall view": lambda: store.messages.read_anchored_view(sid, anchor, exclude_rewound=True),
            "nearest recall id": lambda: store.messages.nearest_recall_id(sid, undone),
        }
        for what, read in reads.items():
            read()                                                           # warm the reader pool
            with measuring(store) as window:
                read()
            by_read.setdefault(what, []).append(window)
    for what, (small, large) in by_read.items():
        assert_independent_of_n(small, large, what)
    assert_within(by_read["recall window"][-1], 5, "recall window")
    assert_within(by_read["recall view"][-1], 12, "recall view")
    assert_within(by_read["nearest recall id"][-1], 5, "nearest recall id")


def test_a_pinned_only_snapshot_runs_no_statement_of_its_own(store: Any):
    """``read_snapshot(pinned_only=True)`` (C17, main b3884a82cf6) with a reader free pins as the plain snapshot."""
    require_implemented("conversation.sessions", "conversation.messages")
    sid = seed_conversation(store, "pinned-only", exchanges=2)
    store.messages.display_count(sid)                                        # warm the reader pool
    with measuring(store) as window:
        with store.messages.read_snapshot(pinned_only=True) as consistent:
            store.messages.display_count(sid)
            assert consistent() and consistent.pinned
    assert_within(window, 1, "pinned-only snapshot and one count")


def _counted(totals: rollup.SessionTotals) -> tuple[int, ...]:
    return (totals.message_count, totals.tool_call_count, totals.api_call_count, totals.input_tokens,
            totals.output_tokens)


def test_totals_from_the_rollup_and_an_additive_tail_are_one_statement(store: Any):
    require_implemented("projections.rollup", "conversation.sessions", "conversation.messages", "conversation.usage")
    sid = seed_conversation(store, "totals", exchanges=3)
    store.usage.queue_usage(sid, usage_delta(1))
    assert store.usage.flush_usage()
    holder = store.holder()
    with holder.read(snapshot=True) as conn:
        exact = rollup.read_session_totals(conn, str(sid))                  # no rollup row yet: full recompute
        head, usage_through = conn.execute(
            "SELECT (SELECT MAX(seq) FROM messages WHERE session_id = ?1),"
            " (SELECT COALESCE(MAX(id), 0) FROM usage WHERE session_id = ?1)", (str(sid),)).fetchone()
    assert exact.message_count > 0 and exact.input_tokens > 0
    row = {"session_id": str(sid), "head_seq": head, "usage_through": usage_through, "last_activity_at": 0.0,
           "live_count": exact.message_count, "tool_call_count": exact.tool_call_count,
           "entry_count": exact.message_count, "display_count": exact.message_count,
           "api_calls": exact.api_call_count, "input_tokens": exact.input_tokens, "output_tokens": exact.output_tokens,
           "cache_read_tokens": exact.cache_read_tokens, "cache_write_tokens": exact.cache_write_tokens,
           "reasoning_tokens": exact.reasoning_tokens, "estimated_cost_usd": exact.estimated_cost_usd or 0.0,
           "actual_cost_usd": exact.actual_cost_usd or 0.0, "cost_status": exact.cost_status,
           "cost_source": exact.cost_source, "pricing_version": exact.pricing_version, "model": exact.model,
           "billing_provider": exact.billing_provider}
    fold_now = getattr(rollup, "fold_now", None)
    if callable(fold_now):
        fold_now(holder)
    else:                                                                   # the row a fold of this snapshot writes
        holder.write(lambda conn: conn.execute(
            f"INSERT INTO session_rollup({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values())),
            file="projections")
    with holder.read() as conn:
        assert conn.execute("SELECT head_seq, usage_through FROM pj.session_rollup WHERE session_id = ?",
                            (str(sid),)).fetchone() == (head, usage_through)
    with measuring(store) as window:
        with holder.read(snapshot=True) as conn:
            folded = rollup.read_session_totals(conn, str(sid))
    assert _counted(folded) == _counted(exact)
    assert_within(window, 1, "p3.fast at tail 0")
    store.messages.append_batch(sid, [NewMessage("user", "one more")])
    with measuring(store) as window:
        with holder.read(snapshot=True) as conn:
            tail = rollup.read_session_totals(conn, str(sid))
    assert tail.message_count == exact.message_count + 1
    assert_within(window, 1, "p3.fast over an additive tail")


def test_list_fifty_is_constant_and_within_budget(store: Any):
    require_implemented("conversation.sessions", "conversation.messages")
    for n in range(8):
        seed_conversation(store, f"list-{n:03d}", exchanges=1)
    small = {}
    for preview in (False, True):
        list_fifty(store, preview=preview)
        with measuring(store) as small[preview]:
            assert len(list_fifty(store, preview=preview)) == 8
    for n in range(8, 60):
        seed_conversation(store, f"list-{n:03d}", exchanges=1)
    for preview, budget in ((False, 6), (True, 7)):                      # no branches listed: the core (+ previews)
        with measuring(store) as large:
            rows = list_fifty(store, preview=preview)
        assert len(rows) == 50
        assert_within(large, budget, f"list(50) include_preview={preview}")
        assert_independent_of_n(small[preview], large, f"list(50) include_preview={preview}")
    assert all(entry.preview for entry in rows)
    seed_conversation(store, "list-root", exchanges=1)                    # newest: its branches top the window
    branches = seed_branches(store, "list-root", 1)
    one = {}
    for preview in (False, True):
        with measuring(store) as one[preview]:
            rows = list_fifty(store, preview=preview)
        assert_branch_rows(rows, branches, "list-root")
    branches += seed_branches(store, "list-root", 4, start=1)
    for preview, budget in ((False, 7), (True, 8)):                      # + one batched first-branch lookup
        with measuring(store) as five:
            rows = list_fifty(store, preview=preview)
        assert_within(five, budget, f"list(50) with five branches, include_preview={preview}")
        assert_independent_of_n(one[preview], five, f"list(50) branches, include_preview={preview}")
        assert_branch_rows(rows, branches, "list-root")
    store.sessions.set_pinned(SessionId("list-000"), True)                 # the oldest row: outside the window
    with measuring(store) as pinned:
        rows = list_fifty(store, preview=True, pinned=True)
    assert "list-000" in {str(entry.session.session_id) for entry in rows}
    assert_within(pinned, 9, "list(50) with a missed pin and previews")


def test_sessions_get_reads_the_core_only(store: Any):
    require_implemented("conversation.sessions", "conversation.messages")
    sid = seed_conversation(store, "get", exchanges=2)
    store.sessions.get(sid)
    with measuring(store) as window:
        record = store.sessions.get(sid)
    assert record is not None and record.session_id == sid
    assert_within(window, 2, "sessions.get")
    assert record.message_count >= 4                                       # totals, read lazily after the window


def test_title_by_id_or_key_is_one_statement_per_lookup(store: Any):
    """``title_by_id_or_key`` (main 7162d1a0506, port L5 item 31): the id's row by primary key, else the key's newest
    row by ``session_origins_key``, one statement each."""
    require_implemented("conversation.sessions")
    store.sessions.create(NewSession(SessionId("titled"), "telegram", session_key="agent:main:telegram:dm:1"))
    with measuring(store) as window:
        assert store.sessions.title_by_id_or_key(session_id=SessionId("titled")) is not None
    assert_within(window, 1, "title_by_id_or_key by id")
    with measuring(store) as window:
        assert store.sessions.title_by_id_or_key(session_id=SessionId("gone"),
                                                 session_key="agent:main:telegram:dm:1") is not None
    assert_within(window, 2, "title_by_id_or_key falling back to the key")


def test_one_row_appends_stay_within_budget(store: Any):
    require_implemented("conversation.sessions", "conversation.messages")
    sid = seed_conversation(store, "append", exchanges=1)
    _measure_appends(store, sid, holder=None)


def test_one_row_appends_under_a_turn_lease_stay_within_budget(store: Any):
    require_implemented("conversation.sessions", "conversation.messages", "authority.coordination")
    sid = seed_conversation(store, "append-lease", exchanges=1)
    assert store.coordination.try_acquire_turn_lease(session_id=sid, holder="h1")
    _measure_appends(store, sid, holder="h1")


def test_a_queued_usage_delta_rides_the_assistant_append(store: Any):
    require_implemented("conversation.sessions", "conversation.messages", "conversation.usage")
    sid = seed_conversation(store, "append-usage", exchanges=1)
    _user, assistant, _tool, _final = exchange("usage")
    with measuring(store) as window:
        store.usage.queue_usage(sid, usage_delta(1))
        store.messages.append_batch(sid, [assistant])
    assert_within(window, 6, "assistant append with a queued usage delta")
    assert_no_projection_writes(window, "assistant append with a queued usage delta")


_APPEND_BUDGETS = {"user": 6, "assistant": 6, "tool": 7, "final": 6, "large": 7}


def _measure_appends(store: Any, sid: SessionId, *, holder: Optional[str]) -> None:
    windows: dict[str, Window] = {}

    @contextmanager
    def measure(what: str) -> Iterator[None]:
        with measuring(store) as windows[what]:
            yield

    append_cases(store, sid, holder=holder, measure=measure)
    for what, window in windows.items():
        assert_within(window, _APPEND_BUDGETS[what], f"1-row {what} append (lease holder {holder})")
        assert_no_projection_writes(window, f"1-row {what} append")


def test_a_warm_gateway_turn_stays_within_125_statements(store: Any):
    require_implemented("conversation.sessions", "conversation.messages", "conversation.lineage", "conversation.usage",
                        "authority.admissions", "authority.coordination", "authority.bindings", "authority.runtime",
                        "gateway.routing")
    sid, epoch = start_gateway_session(store, "gateway")
    gateway_turn(store, sid, 1, epoch)                                     # the first turn warms the session
    with measuring(store) as window:
        gateway_turn(store, sid, 2, epoch)
    assert_within(window, 125, "the 41-call warm gateway turn")
    assert_no_projection_writes(window, "the 41-call warm gateway turn")


def test_delete_many_is_constant_in_n(store: Any, tmp_path: Path):
    require_implemented("conversation.sessions", "conversation.messages", "housekeeping.delete_engine")
    ids = [SessionId(f"del-{n:03d}") for n in range(55)]
    for sid in ids:
        seed_conversation(store, str(sid), exchanges=1)
    media = str(tmp_path / "media")
    windows = []
    for chunk in (ids[:5], ids[5:]):
        with measuring(store) as window:
            outcome = store.sessions.delete_many(chunk, media_root=media)
        assert outcome.deleted == len(chunk) and not outcome.skipped_guarded
        windows.append(window)
    assert all(store.sessions.get(sid) is None for sid in ids)
    assert_independent_of_n(*windows, f"delete_many (trace saw {len(windows[1].traced)} statements)")


def test_a_tool_attempt_and_its_counts_stay_within_budget(store: Any):
    """``record_tool_attempt`` runs before every local tool handler (main 40e2f42dbb8): the lease fence, the request's
    uid seek and its row, one insert; ``tool_attempt_counts`` the same seek and one grouped read."""
    require_implemented("conversation.sessions", "conversation.messages", "authority.coordination")
    sid = seed_conversation(store, "attempts", exchanges=1)
    request = NewMessage("assistant", "", tool_calls=(_tool_call("call-attempt"),), message_uid="request-attempt",
                         tool_call_uids={"call-attempt": "uid-attempt"})
    store.messages.append_batch(sid, [request])
    assert store.coordination.try_acquire_turn_lease(session_id=sid, holder="h1")
    with measuring(store) as window:
        assert store.messages.record_tool_attempt(sid, message_uid="request-attempt", call_id="call-attempt",
                                                  call_uid="uid-attempt", attempt_uid="a1", turn_lease_holder="h1")
    assert_within(window, 4, "record_tool_attempt")
    assert_no_projection_writes(window, "record_tool_attempt")
    with measuring(store) as window:
        assert store.messages.tool_attempt_counts(sid, "request-attempt") == {"uid-attempt": 1}
    assert_within(window, 3, "tool_attempt_counts")


def test_display_reads_of_a_compaction_replay_stay_within_budget(store: Any):
    """A compaction's uid-less exact replay keeps its own uid (main c643c534b46, 4ff2f59bca6). A display page or
    message holding its carried original reads the live copy's uid (``messages.display.live_uids``, one rowid seek per
    copy, only when the page holds a carried original): DISPLAY page 2, read_display_message 4, read_prompt_page 7.
    The segment page's ``messages.segment.copies`` and ``messages.segment.shown_copy`` count shown copies only (main
    c428737fbc8, 98451e19046) and read a carried tail's replay under its original's durable id through the session's
    display edits past the page (main c643c534b46); no statement added: the page after a cursor 3. The display page
    statements and ``messages.count.view`` compare a spilled body whole on a read (main c187e96d5ca, c7af1b21152);
    no statement added."""
    from persistence.conversation.messages import Watermark
    require_implemented("conversation.sessions", "conversation.messages")
    store.sessions.create(NewSession(session_id=SessionId("replay"), source="cli"))
    ids = [store.messages.append(SessionId("replay"), NewMessage(("user", "assistant")[i % 2], text,
                                                                 timestamp=1000.0 + i))
           for i, text in enumerate(("q1", "a1", "q2", "a2"))]
    first = store.messages.transcript_segment_page(SessionId("replay"), latest=False, after=None, count=3)
    store.messages.compact(SessionId("replay"), [NewMessage("user", "[CONTEXT COMPACTION] earlier", timestamp=2000.0),
                                                 NewMessage("user", "q2", timestamp=1002.0),
                                                 NewMessage("assistant", "a2", timestamp=1003.0)],
                           watermark=Watermark(last_active=ids[-1]))
    reads = (
        (2, "read_transcript(DISPLAY)",
         lambda: store.messages.read_transcript(SessionId("replay"), TranscriptRead(view=TranscriptView.DISPLAY))),
        (4, "read_display_message", lambda: store.messages.read_display_message(SessionId("replay"), ids[2])),
        (7, "read_prompt_page", lambda: store.messages.read_prompt_page(SessionId("replay"), ids[2], limit=10)),
        (3, "transcript_segment_page", lambda: store.messages.transcript_segment_page(
            SessionId("replay"), latest=False, after=first.edge, count=5)),
    )
    for budget, what, read in reads:
        with measuring(store) as window:
            read()
        assert_within(window, budget, what)



def test_summaries_by_ids_is_constant_in_n(store: Any):
    """``summaries_by_ids`` (main 10751c14c76, catch-up C13): the batch form of ``summary``, its statements constant in
    the number of ids; without the preview it reads neither previews nor branch first messages."""
    require_implemented("conversation.sessions", "conversation.messages")
    ids = [seed_conversation(store, f"batch-{i}", exchanges=1) for i in range(5)]
    for preview, budget in ((True, 4), (False, 3)):
        counts = []
        for n in (1, 5):
            with measuring(store) as window:
                assert len(store.sessions.summaries_by_ids(ids[:n], include_preview=preview)) == n
            assert_within(window, budget, f"summaries_by_ids of {n} (preview {preview})")
            counts.append(window.count)
        assert counts[0] == counts[1], f"summaries_by_ids grows with n: {counts}"


def test_rotation_lineage_is_one_component_read(store: Any):
    """``rotation_lineage`` (main 50e2e9371ec, catch-up C8): a tool run's rotations read from one component read and
    the children of its segments; any other session answers as ``lineage`` does."""
    require_implemented("conversation.sessions", "conversation.lineage")
    store.sessions.create(NewSession(SessionId("tool-run"), "tool"))
    store.sessions.create(NewSession(SessionId("chat"), "cli"))
    for sid, budget in (("tool-run", 1), ("chat", 2)):
        with measuring(store) as window:
            assert store.lineage.rotation_lineage(SessionId(sid)) == (sid,)
        assert_within(window, budget, f"rotation_lineage of {sid}")


def test_a_timed_heartbeat_and_its_clear_stay_within_budget(store: Any):
    """A heartbeat carrying its turn's start reads the running claim of the conversation first (main 6e15c2a9328,
    catch-up C11): the clock is the claim's while one runs. The clear reads it too, to leave a running claim's clock."""
    require_implemented("conversation.sessions", "conversation.lineage", "authority.admissions")
    sid = seed_conversation(store, "timed", exchanges=1)
    store.sessions.touch_activity(sid, 1.0, description="tool", turn_started_at=1.0)
    with measuring(store) as window:
        store.sessions.touch_activity(sid, 2.0, description="tool", turn_started_at=1.0)
    assert_within(window, 5, "a timed heartbeat")
    with measuring(store) as window:
        store.sessions.clear_activity_labels(sid)
    assert_within(window, 6, "the clear after a timed turn")
