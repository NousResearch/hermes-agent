"""Session projection revision regression tests.

HK-F1: ``maintenance.session_projection_revision`` serves a ``state_meta`` counter that every write transaction changing
a table behind ``SESSION_PROJECTION_FIELDS`` bumps (``projections_maint.bump_session_projection_revision``), so the
change watcher reads one row per poll and skips the O(sessions) digest while the revision holds.

Coverage is proven two ways:

- by the registry: every registered statement that writes one of the eight projection tables is either bumped or
  named in :data:`EXEMPT` with the reason it never changes a listed value of the store it writes
  (``test_every_projection_write_is_accounted_for``);
- at run time: :class:`RevisionGuard` records the statements of every committed ``state.db`` write transaction and
  reports any transaction that ran a covered write without the bump. The tests here run under it, and the module is
  also a pytest plugin: ``pytest -p tests.persistence_sqlite_v2.test_session_projection_revision --hk-revision-guard=REPORT.json``
  runs any suite under the guard, fails the session on a violation and writes which covered statements ran;
  ``--hk-revision-require-all`` over the v2 and contract suites together is the coverage gate. The guard's wrappers
  issue every statement, so the conftest's runtime registration audit cannot see a provider caller while it runs:
  run the plugin as its own pass, never as the gate run of those suites.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.conversation import _session_rows, usage_analytics
from persistence.sqlite_v2.housekeeping import projections_maint
from tests.persistence_sqlite_v2.statement_counting import TrackedConnection
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, store

#: The tables behind ``SESSION_PROJECTION_FIELDS`` (persistence/housekeeping/maintenance.py).
PROJECTION_TABLES = frozenset({
    "sessions", "session_origins", "session_views", "links", "messages", "handoffs", "prefixes",
})
_WRITE_TARGET = re.compile(
    r"\b(?:INSERT(?:\s+OR\s+\w+)?\s+INTO|REPLACE\s+INTO|UPDATE(?:\s+OR\s+\w+)?|DELETE\s+FROM)\s+(?:main\.|st\.)?(\w+)",
    re.IGNORECASE,
)

_RECOVERY_COPY = ("admin recovery copies a damaged store's tables into a newly created output file on its own raw "
                  "connection (no holder, no watcher on that file); state_meta, the revision row, is copied with the "
                  "rest, and the change watcher keys a revision on the file's identity, which the new file changes")
#: Registered writes of a projection table that never need the bump, each with the reason.
EXEMPT: dict[str, str] = {
    **{f"admin.recover.write.{table}": _RECOVERY_COPY for table in (
        "sessions", "links", "session_origins", "session_views", "prefixes", "messages", "handoffs")},
    "workers.session.wrote": ("a value-preserving UPDATE (created_at = created_at) that only marks a worker operation "
                              "as a write for its receipt; it changes no listed value, and the owner verb the "
                              "operation runs bumps the revision when it changes one"),
}


#: Covered statements the v2 and contract suites never drive with a changed row, each with where its bump runs (read
#: at review). ``--hk-revision-require-all`` fails a run that leaves any other covered statement unexercised.
REVIEWED_UNEXERCISED: dict[str, str] = {
    "admin.profile.move.insert.links": "admin/profile_repair.py import_moved_session: apply() bumps before 'imported'",
    "admin.profile.set_origin_text": "admin/profile_repair.py rekey_legacy_main_sessions: bumps when an origin key or "
                                     "text update changed a row",
}


def _import_all() -> None:
    import importlib
    import pkgutil

    import persistence.sqlite_v2 as v2
    for info in pkgutil.walk_packages(v2.__path__, "persistence.sqlite_v2."):
        importlib.import_module(info.name)


def projection_writes() -> dict[str, sql_registry.Statement]:
    """Every registered statement whose text writes (INSERT, REPLACE, UPDATE, DELETE) a projection table."""
    _import_all()
    found = {}
    for st in sql_registry.all_statements():
        if st.name == "maintenance.projection_revision.bump":
            continue
        if PROJECTION_TABLES & {m.group(1).lower() for m in _WRITE_TARGET.finditer(st.sql)}:
            found[st.name] = st
    return found


class RevisionGuard:
    """Records each committed ``state.db`` write transaction's statements (per thread) with the rows each changed
    (``total_changes`` across the call, trigger rows included) and flags any transaction in which a covered projection
    write changed a row while ``maintenance.projection_revision.bump`` never ran."""

    def __init__(self) -> None:
        covered = projection_writes()
        self._covered = {st.sql: name for name, st in covered.items() if name not in EXEMPT}
        self._bump = sql_registry.get("maintenance.projection_revision.bump").sql
        self._local = threading.local()
        self._lock = threading.Lock()
        self.violations: list[dict[str, Any]] = []
        self.exercised: set[str] = set()
        self.changed: set[str] = set()
        self.transactions = 0
        #: A statement a test runs itself (seeding rows with a registered text) is not a provider write.
        self.count_test_writes = False
        self._saved: Optional[tuple[Any, Any, Any]] = None

    def _stack(self) -> list[dict[str, Any]]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        return stack

    def _record(self, tracked: Any, sql: str, run: Any, caller: str) -> Any:
        stack = self._stack()
        if not stack or getattr(tracked, "file", None) != "state":
            return run()
        txn = stack[-1]
        raw = txn["raw"] = tracked._conn
        self._settle(txn)
        before = raw.total_changes
        result = run()
        if self._savepoint(txn, sql):
            return result
        txn["statements"].append(sql)
        name = self._covered.get(sql.strip())
        if name is not None and (self.count_test_writes or not _is_test_file(caller)):
            txn["pending"] = (name, before)
        return result

    @staticmethod
    def _savepoint(txn: dict[str, Any], sql: str) -> bool:
        """Track ``SAVEPOINT`` / ``ROLLBACK TO`` / ``RELEASE``: a rollback to a savepoint discards the statements (a
        bump included) and the changed-row credit recorded since it. Whether ``sql`` was one of them."""
        words = sql.split()
        head = [w.upper() for w in words[:4]]
        marks: list[tuple[str, int, dict[str, int]]] = txn.setdefault("savepoints", [])
        if head[:1] == ["SAVEPOINT"]:
            marks.append((words[1].lower(), len(txn["statements"]), dict(txn["covered"])))
            return True
        if head[:1] == ["ROLLBACK"] and "TO" in head:
            name = words[-1].lower()
            for mark_name, length, covered in reversed(marks):
                if mark_name == name:
                    del txn["statements"][length:]
                    txn["covered"] = dict(covered)
                    break
            return True
        if head[:1] == ["RELEASE"]:
            name = words[-1].lower()
            while marks:
                if marks.pop()[0] == name:
                    break
            return True
        return False

    @staticmethod
    def _settle(txn: dict[str, Any]) -> None:
        """Credit the rows changed since the last covered statement began to it. SQLite counts a statement's rows
        when it completes, which for ``RETURNING`` is when its rows are read, so the count is taken at the next
        statement's start (or after COMMIT), not when ``execute`` returns."""
        pending = txn.pop("pending", None)
        if pending is not None:
            name, before = pending
            txn["covered"][name] = txn["covered"].get(name, 0) + (txn["raw"].total_changes - before)

    def _check(self, txn: dict[str, Any], where: str) -> None:
        self._settle(txn)
        touched = {name for name, rows in txn["covered"].items() if rows}
        with self._lock:
            self.transactions += 1
            self.exercised |= set(txn["covered"])
            self.changed |= touched
            if touched and self._bump not in txn["statements"]:
                self.violations.append({"statements": sorted(touched), "where": where,
                                        "test": os.environ.get("PYTEST_CURRENT_TEST", "")})

    def install(self) -> None:
        orig_txn = StoreHolder.write_txn
        orig_execute = TrackedConnection.execute
        orig_many = TrackedConnection.executemany
        self._saved = (orig_txn, orig_execute, orig_many)
        guard = self

        @contextmanager
        def write_txn(holder: Any, *, file: str = "state", **kwargs: Any) -> Iterator[Any]:
            if file != "state":
                with orig_txn(holder, file=file, **kwargs) as conn:
                    yield conn
                return
            stack = guard._stack()
            txn: dict[str, Any] = {"statements": [], "covered": {}}
            stack.append(txn)
            where = _caller()
            try:
                with orig_txn(holder, file=file, **kwargs) as conn:
                    yield conn
            finally:
                stack.remove(txn)
            guard._check(txn, where)                      # reached only when the transaction committed

        def execute(tracked: Any, sql: str, params: Any = ()) -> Any:
            return guard._record(tracked, sql, lambda: orig_execute(tracked, sql, params), _caller_file())

        def executemany(tracked: Any, sql: str, seq_of_params: Any) -> Any:
            return guard._record(tracked, sql, lambda: orig_many(tracked, sql, seq_of_params), _caller_file())

        _skip_frames_of(execute, executemany, RevisionGuard._record)

        StoreHolder.write_txn = write_txn  # type: ignore[method-assign]
        TrackedConnection.execute = execute  # type: ignore[method-assign]
        TrackedConnection.executemany = executemany  # type: ignore[method-assign]

    def uninstall(self) -> None:
        if self._saved is not None:
            orig_txn, orig_execute, orig_many = self._saved
            StoreHolder.write_txn = orig_txn  # type: ignore[method-assign]
            TrackedConnection.execute = orig_execute  # type: ignore[method-assign]
            TrackedConnection.executemany = orig_many  # type: ignore[method-assign]
            self._saved = None


#: The code of the guard's own wrappers (and their lambdas): skipped when finding who ran a statement, so a guard
#: wrapped around another guard (a test's fixture under the plugin) still sees the provider module as the caller.
_GUARD_CODES: set[types.CodeType] = set()


def _skip_frames_of(*functions: Any) -> None:
    for function in functions:
        code = function.__code__
        _GUARD_CODES.add(code)
        _GUARD_CODES.update(c for c in code.co_consts if isinstance(c, types.CodeType))


def _caller_file() -> str:
    """The file of the code that ran the statement: the first frame outside the guard wrappers."""
    frame = sys._getframe(2)
    while frame is not None and frame.f_code in _GUARD_CODES:
        frame = frame.f_back
    return frame.f_code.co_filename if frame is not None else ""


def _is_test_file(filename: str) -> bool:
    return f"{os.sep}tests{os.sep}" in filename


def _caller() -> str:
    import traceback

    for frame in reversed(traceback.extract_stack(limit=40)[:-2]):
        if "persistence/sqlite_v2" in frame.filename and "_holder.py" not in frame.filename:
            return f"{frame.filename.split('persistence/sqlite_v2/')[-1]}:{frame.lineno}:{frame.name}"
    return "?"


# ------------------------------------------------------------------ the plugin form (pytest -p ...)

_PLUGIN_GUARD: Optional[RevisionGuard] = None


def pytest_addoption(parser: Any) -> None:
    parser.addoption("--hk-revision-guard", default=None, help="write the HK-F1 revision guard report to this path")
    parser.addoption("--hk-revision-require-all", action="store_true",
                     help="the coverage gate: fail unless every covered statement changed a row under the guard or "
                          "is in REVIEWED_UNEXERCISED (run it over the whole v2 and contract suites at once)")


def pytest_configure(config: Any) -> None:
    global _PLUGIN_GUARD
    _PLUGIN_GUARD = RevisionGuard()
    _PLUGIN_GUARD.install()


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:
    guard = _PLUGIN_GUARD
    if guard is None:
        return
    guard.uninstall()
    covered = sorted(set(projection_writes()) - set(EXEMPT))
    report = {
        "transactions": guard.transactions,
        "violations": guard.violations,
        "covered": len(covered),
        "exercised": sorted(guard.exercised),
        "changed_rows": sorted(guard.changed),
        "never_exercised": sorted(set(covered) - guard.exercised),
    }
    report["unwitnessed"] = sorted(set(covered) - guard.changed - set(REVIEWED_UNEXERCISED))
    path = session.config.getoption("--hk-revision-guard")
    if path:
        Path(path).write_text(json.dumps(report, indent=1))
    if guard.violations or (session.config.getoption("--hk-revision-require-all") and report["unwitnessed"]):
        session.exitstatus = 1


# ------------------------------------------------------------------ registry coverage


def test_every_projection_write_is_accounted_for():
    """Every registered write of a projection table is bumped or exempt with a reason, and every exemption still
    names a registered projection write (a renamed statement cannot keep a stale exemption)."""
    writes = projection_writes()
    assert len(writes) >= 100, sorted(writes)
    assert set(EXEMPT) <= set(writes), sorted(set(EXEMPT) - set(writes))
    assert all(reason.strip() for reason in EXEMPT.values())
    sql_registry.get("maintenance.projection_revision.bump")


def test_every_bumped_module_imports_the_helper():
    """Each module declaring a bumped projection write imports ``bump_session_projection_revision`` (the run-time
    guard below proves the transactions; this catches a new declaring module the suites never drive)."""
    import sys

    writes = projection_writes()
    modules = {st.module for name, st in writes.items() if name not in EXEMPT}
    missing = sorted(m for m in modules if not hasattr(sys.modules[m], "bump_session_projection_revision")
                     and m != "persistence.sqlite_v2.housekeeping.maintenance")
    assert missing == [], missing


# ------------------------------------------------------------------ HK-F1 end to end


@pytest.fixture
def guard() -> Iterator[RevisionGuard]:
    g = RevisionGuard()
    g.install()
    try:
        yield g
    finally:
        g.uninstall()


def _rev(store: Any) -> tuple[int, int]:
    return store.maintenance.session_projection_revision()


def _digest(store: Any) -> bytes:
    return store.maintenance.session_projection_digest()[1]


def test_the_guard_flags_a_changed_projection_row_without_the_bump(store: Any, guard: RevisionGuard):
    """The guard itself: a committed covered write that changed a row with no bump is a violation; the same write
    matching no row, or followed by the bump, is not."""
    title = sql_registry.get("sessions.title.set").sql
    store.sessions.create(NewSession(SessionId("g"), "cli"))
    guard.violations.clear()
    guard.count_test_writes = True                     # the writes below stand in for a provider write
    store.holder().write(lambda conn: conn.execute(title, ("absent", "x", None)))
    assert guard.violations == []
    store.holder().write(lambda conn: (conn.execute(title, ("g", "y", None)),
                                       projections_maint.bump_session_projection_revision(conn)))
    assert guard.violations == []
    store.holder().write(lambda conn: conn.execute(title, ("g", "z", None)))
    assert [v["statements"] for v in guard.violations] == [["sessions.title.set"]]
    guard.violations.clear()

    def rolled_back_bump(conn: Any) -> None:                  # Astra F6: a bump undone by ROLLBACK TO earns nothing
        conn.execute("SAVEPOINT hk")
        projections_maint.bump_session_projection_revision(conn)
        conn.execute("ROLLBACK TO hk")
        conn.execute("RELEASE hk")
        conn.execute(title, ("g", "w", None))
    rev = store.maintenance.session_projection_revision()
    store.holder().write(rolled_back_bump)
    assert store.maintenance.session_projection_revision() == rev
    assert [v["statements"] for v in guard.violations] == [["sessions.title.set"]]


def test_revision_is_a_comparable_pair_starting_at_zero(store: Any):
    """HK-F1: the revision is ``(counter, schema cookie)``, not None; an empty store reads counter 0."""
    rev = _rev(store)
    assert isinstance(rev, tuple) and len(rev) == 2 and all(isinstance(v, int) for v in rev)
    assert rev[0] == 0
    store.sessions.create(NewSession(SessionId("a"), "cli"))
    assert _rev(store)[0] > 0 and _rev(store)[1] == rev[1]


def test_every_listed_write_bumps_the_revision_and_moves_the_digest(store: Any, guard: RevisionGuard, tmp_path: Path):
    """HK-F1: create, child create, append, title, model, cwd, pin, hide, read, archive, unarchive, origin (routing
    peer stamp), compaction, transcript clear, end, reopen, handoff request/claim/complete/fail and
    delete each move both the revision and the digest; no committed transaction changed a projection row without the
    bump (the guard)."""
    s, m = store.sessions, store.messages
    a, b = SessionId("a"), SessionId("b")
    s.create(NewSession(a, "cli", model="m1"))
    m.append_batch(a, [NewMessage("user", f"m{k}") for k in range(6)])
    co = store.coordination
    steps = [
        ("child create", lambda: s.create(NewSession(b, "cli", parent_session_id=a,
                                                     lineage_kind=SessionLineageKind.BRANCH))),
        ("append", lambda: m.append_batch(a, [NewMessage("user", "hi"), NewMessage("assistant", "yo")])),
        ("end", lambda: s.end(a, "user_exit")),
        ("reopen", lambda: s.reopen(a)),
        ("set_title", lambda: s.set_title(a, "Title one")),
        ("set_title_source", lambda: s.set_title_source(a, "auto")),
        ("update_model", lambda: s.update_model(a, "m2")),
        ("update_cwd", lambda: s.update_cwd(a, "/tmp/hk-f1")),
        ("set_pinned", lambda: s.set_pinned(a, True)),
        ("set_hidden", lambda: s.set_hidden(a, True)),
        ("set_read", lambda: s.set_read(a, True)),
        ("set_archived", lambda: s.set_archived(a, True)),
        ("unarchive", lambda: s.set_archived(a, False)),
        ("origin", lambda: store.routing.record_session_peer("a", source="telegram", session_key="agent:main:telegram:dm:1",
                                                             chat_id="1", chat_type="dm")),
        ("append b", lambda: m.append_batch(b, [NewMessage("user", f"b{k}") for k in range(4)])),
        ("compact", lambda: m.compact(b, [NewMessage("user", "summary"), NewMessage("assistant", "tail")])),
        ("clear", lambda: m.clear_transcript(b)),
        ("handoff request", lambda: co.request_handoff(session_id=a, platform="telegram")),
        ("handoff claim", lambda: co.claim_handoff(session_id=a)),
        ("handoff complete", lambda: co.complete_handoff(session_id=a)),
        ("handoff fail", lambda: (co.request_handoff(session_id=b, platform="telegram"),
                                  co.fail_handoff(session_id=b, error="x"))),
        ("delete", lambda: s.delete(b, media_root=tmp_path)),
    ]
    stuck = []
    for label, step in steps:
        rev, digest = _rev(store), _digest(store)
        step()
        if _rev(store) == rev or _digest(store) == digest:
            stuck.append((label, _rev(store) != rev, _digest(store) != digest))
    assert stuck == [], repr(stuck)
    assert guard.violations == []
    assert {"messages.append.entries", "messages.clear",
            "delete.sessions",
            "coordination.handoff.claim", "coordination.handoff.fail"} <= guard.changed


def test_a_workers_first_usage_model_moves_the_revision(store: Any, guard: RevisionGuard):
    """Astra F1: with no prefix model, the listing's model is the session's first untasked usage row with a model; a
    worker's ``usage.main`` writing that row moves the revision and the digest, a later row (the listed model kept)
    does not move the revision."""
    from tests.persistence_sqlite_v2.test_workers_core import SESSION, ident, worker

    epoch = worker(store)
    assert store.sessions.get(SESSION).model is None
    rev, digest = _rev(store), _digest(store)
    store.worker_executions.record_usage(**ident(epoch), input_tokens=1, model="first-model")
    assert store.sessions.get(SESSION).model == "first-model"
    assert _rev(store) != rev and _digest(store) != digest
    rev = _rev(store)
    store.worker_executions.record_usage(**ident(epoch, sequence=2), input_tokens=1, model="later-model")
    assert store.sessions.get(SESSION).model == "first-model" and _rev(store) == rev
    assert guard.violations == []


def test_a_rekey_that_renames_nothing_leaves_the_revision(tmp_path: Path):
    """Astra F4: ``rekey_legacy_main_sessions`` bumps only when an origin's key or text changed."""
    from tests.persistence_sqlite_v2.test_admin_v2 import _repair, _seed, _store

    db = _store(tmp_path / "s")
    _seed(db, "k", key="agent:main:telegram:dm:1", profile="default")

    def rev() -> tuple[int, int]:
        holder = StoreHolder(db, read_only=True)
        try:
            return projections_maint.session_projection_revision(holder)
        finally:
            holder.close()

    before = rev()
    assert _repair(db).rekey_legacy_main_sessions(["absent"], "work") == 0
    assert rev() == before
    assert _repair(db).rekey_legacy_main_sessions(["k"], "work") == 1
    assert rev() != before


def test_an_activity_heartbeat_moves_neither_the_revision_nor_the_digest(store: Any, guard: RevisionGuard):
    """HK-F1: ``touch_activity`` writes ``session_runtime`` only; the heartbeat stays free of the bump."""
    a = SessionId("a")
    store.sessions.create(NewSession(a, "cli"))
    rev, digest = _rev(store), _digest(store)
    for k in range(3):
        store.sessions.touch_activity(a, at=1_000_000.0 + k, description="busy")
    assert _rev(store) == rev and _digest(store) == digest
    assert guard.violations == []


def test_the_change_watcher_skips_the_digest_while_the_revision_holds(store: Any, monkeypatch: Any):
    """HK-F1 (tui_gateway/change_watcher.py): with a revision the session-rows signature is the revision and the
    O(sessions) digest never runs; a listed write moves the signature."""
    from contextlib import contextmanager as _cm

    import persistence_assembly
    from tui_gateway import change_watcher

    calls = {"digest": 0}
    real = store.maintenance

    class Maintenance:
        def session_projection_revision(self, **kw: Any) -> Any:
            return real.session_projection_revision(**kw)

        def session_projection_digest(self, **kw: Any) -> Any:
            calls["digest"] += 1
            return real.session_projection_digest(**kw)

    class Reader:
        maintenance = Maintenance()

    @_cm
    def reader(_path: Any, **_kw: Any) -> Iterator[Any]:
        yield Reader()

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", reader)
    path = Path(store.holder().db_path)
    store.sessions.create(NewSession(SessionId("a"), "cli"))
    first, fallback = change_watcher._session_rows_sig(path, 1)
    again, _ = change_watcher._session_rows_sig(path, 2)
    store.sessions.touch_activity(SessionId("a"), description="busy")
    quiet, _ = change_watcher._session_rows_sig(path, 3)
    store.sessions.set_title(SessionId("a"), "moved")
    moved, _ = change_watcher._session_rows_sig(path, 4)
    assert not fallback and first[0] == "revision"
    assert first == again == quiet and moved != first
    assert calls["digest"] == 0


# ------------------------------------------------------------------ Ruling P: the lazy record under two threads


def test_a_reader_that_missed_the_slot_reads_the_value_another_thread_resolved(store: Any, monkeypatch: Any):
    """Ruling P (f1-limit-sweep Astra F4): thread A misses a deferred slot; before A reads the loader map, thread B
    resolves the whole group and drops its loader. A reads the value B set instead of raising AttributeError."""
    store.sessions.create(NewSession(SessionId("p"), "cli", system_prompt="the prompt"))
    store.messages.append_batch(SessionId("p"), [NewMessage("user", "x")])
    record = store.sessions.get(SessionId("p"))
    assert isinstance(record, _session_rows.LazySessionRecord)
    real = _session_rows._GROUPS_SLOT
    main = threading.current_thread()
    seen: dict[str, Any] = {}

    class Interleave:
        """The groups slot of thread A's ``_resolve``: B resolves the field completely first."""

        def __get__(self, obj: Any, owner: Any = None) -> Any:
            if threading.current_thread() is main and "b" not in seen:
                worker = threading.Thread(target=lambda: seen.__setitem__("b", (record.system_prompt_hash,
                                                                               record.message_count)))
                worker.start()
                worker.join()
            return real.__get__(obj, owner)

    monkeypatch.setattr(_session_rows, "_GROUPS_SLOT", Interleave())
    hashed, counted = record.system_prompt_hash, record.message_count
    assert seen["b"] == (hashed, counted) and hashed and counted == 1


# ------------------------------------------------------------------ Ruling Q: dashboard sums in one pass


def _base_statement(facts: tuple[str, ...], select: str) -> str:
    """The base tree's form of a dashboard read: the window CTE with its separate ledger pass joined back."""
    return f"WITH {usage_analytics._window('>', source=False, facts=facts)}\n{select}"


_BASE_DAILY = _base_statement(
    ("input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens", "estimated_cost_usd", "actual_cost_usd",
     "api_call_count"),
    """SELECT date(started_at, 'unixepoch', 'localtime') AS day, SUM(input_tokens) AS input_tokens,
       SUM(output_tokens) AS output_tokens, SUM(cache_read_tokens) AS cache_read_tokens,
       SUM(reasoning_tokens) AS reasoning_tokens,
       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost, COALESCE(SUM(actual_cost_usd), 0) AS actual_cost,
       COUNT(*) AS sessions, SUM(COALESCE(api_call_count, 0)) AS api_calls
FROM w GROUP BY day ORDER BY day""")
_BASE_BY_MODEL = _base_statement(
    ("model", "input_tokens", "output_tokens", "estimated_cost_usd", "api_call_count"),
    """SELECT model, SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
       COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost, COUNT(*) AS sessions,
       SUM(COALESCE(api_call_count, 0)) AS api_calls
FROM w WHERE model IS NOT NULL GROUP BY model ORDER BY SUM(input_tokens) + SUM(output_tokens) DESC""")


@pytest.mark.parametrize("name", ["daily", "by_model"])
def test_dashboard_reads_sum_in_one_pass_with_no_join_back(store: Any, name: str):
    """Ruling Q: ``usage_analytics.daily`` and ``.by_model`` sum each window session's ledger in the grouped pass
    itself: no separately materialized ledger pass (``led``), no automatic index built per call to join it back, no
    sort for the per-session grouping."""
    plan = [r[3] for r in _plan(store, sql_registry.get(f"usage_analytics.{name}").sql)]
    assert not any("led" in line for line in plan), plan
    assert not any("AUTOMATIC" in line for line in plan), plan
    assert sum("TEMP B-TREE FOR GROUP BY" in line for line in plan) == 1, plan    # the day / model grouping only


def test_by_model_sums_only_what_it_returns(store: Any):
    """Astra F2: by_model reads no cache-read or reasoning sums, so huge unread counters cannot overflow it."""
    store.sessions.create(NewSession(SessionId("big"), "cli", model="m"))
    store.holder().write(lambda conn: conn.executemany(
        "INSERT INTO usage(session_id, entry, at, model, api_calls, input_tokens, cache_read_tokens, reasoning_tokens) "
        "VALUES ('big', 'call', 0, 'm', 1, 1, ?1, ?1)", [(2 ** 62,), (2 ** 62,)]))
    with store.holder().read() as conn:
        got = [tuple(r) for r in conn.execute(sql_registry.get("usage_analytics.by_model").sql, {"cutoff": 0.0})]
        want = [tuple(r) for r in conn.execute(_BASE_BY_MODEL, {"cutoff": 0.0})]
    assert got == want == [("m", 2, 0, 0.0, 1, 2)]


def _plan(store: Any, sql: str) -> list[tuple]:
    with store.holder().read() as conn:
        return [tuple(r) for r in conn.execute("EXPLAIN QUERY PLAN " + sql, {"cutoff": 0.0}).fetchall()]


def test_dashboard_reads_match_the_base_statements_to_the_last_bit(store: Any):
    """Ruling Q parity (V2C-F24 stays parked): on sessions across days with absolute baselines, aux rows and
    float costs whose sum depends on order, the new statements return the base statements' rows bit for bit."""
    import random
    import struct

    rng = random.Random(36)
    rows = []
    for k in range(24):
        sid = f"q{k:02d}"
        store.sessions.create(NewSession(SessionId(sid), "cli", model=f"model-{k % 3}" if k % 5 else None))
        for _ in range(rng.randint(0, 7)):
            rows.append((sid, rng.choice(["call", "call", "call", "aux", "absolute"]), rng.randint(1, 900),
                         rng.randint(1, 90), rng.randint(0, 50), rng.randint(0, 9),
                         rng.choice([None, rng.random() / 7, 0.1, 0.2, 1e-9]), rng.choice([None, rng.random() / 3])))
    for k in range(3):                                   # a model and a day whose every session has no ledger row
        store.sessions.create(NewSession(SessionId(f"e{k}"), "cli", model="model-empty" if k else ""))
    rng.shuffle(rows)                                    # sessions' ledger rows interleave in id order
    store.holder().write(lambda conn: conn.executemany(
        """INSERT INTO usage(session_id, entry, at, model, api_calls, input_tokens, output_tokens, cache_read_tokens,
           reasoning_tokens, estimated_cost_usd, actual_cost_usd) VALUES (?1, ?2, 0, 'm', 1, ?3, ?4, ?5, ?6, ?7, ?8)""",
        rows))
    store.holder().write(lambda conn: conn.execute(
        "UPDATE sessions SET created_at = created_at - CASE WHEN id LIKE 'e%' THEN 10 * 86400.0"
        " ELSE (CAST(substr(id, 2) AS INTEGER) % 4) * 86400.0 END"))

    def bits(rows: list[tuple]) -> list[tuple]:
        return [tuple(struct.pack("<d", v).hex() if isinstance(v, float) else v for v in r) for r in rows]

    with store.holder().read() as conn:
        for new, base in ((sql_registry.get("usage_analytics.daily").sql, _BASE_DAILY),
                          (sql_registry.get("usage_analytics.by_model").sql, _BASE_BY_MODEL)):
            for cutoff in (0.0, 1e18):
                got = bits([tuple(r) for r in conn.execute(new, {"cutoff": cutoff})])
                want = bits([tuple(r) for r in conn.execute(base, {"cutoff": cutoff})])
                assert got == want
    daily = store.usage_analytics.daily_usage(started_after=0.0)
    by_model = {r["model"]: r for r in store.usage_analytics.session_usage_by_model(started_after=0.0)}
    assert daily[0]["input_tokens"] == 0 and daily[0]["api_calls"] == 0 and daily[0]["sessions"] == 3
    assert by_model["model-empty"]["input_tokens"] == 0 and by_model[""]["output_tokens"] == 0
