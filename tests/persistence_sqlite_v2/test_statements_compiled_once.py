"""Rulings (G), (H), (J), (M) and the three Gate C regressions of Wave 1.

- (H) X1: no registered provider statement is compiled again when it runs again with other bind values (a bare bound
  LIMIT/OFFSET, a bound LIKE pattern or a partial-index equality made SQLite expire it on every bind), bar an explicit
  allow-list whose reason the test itself checks.
- (G): the payload GC keeps a re-spilled body the full grace after its last spill, the refresh margin included.
- (H) X2: a spilled run result uses the one conditional payload upsert.
- (J): the listings' creation-receipt read returns only reset-chain lineages, never receipt bodies.
- (M) HK-F7: ``export_session`` reads the row, its totals and its transcript in one snapshot.
- Gate C 6a/6b/6c: the rekey probe reads two members of each receipt and scans session_origins once; ``list_prefix``
  is compiled once; the count selection's filters are separate WHERE terms (measured; its rows are pinned elsewhere).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import pkgutil
import re
import sqlite3
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import persistence.sqlite_v2 as v2
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.conversation import _payloads, _session_listing, messages as messages_mod
from persistence.sqlite_v2.conversation._session_graph import Graph
from persistence.sqlite_v2.housekeeping import _portability, profile_identity, state_meta
from persistence.sqlite_v2.projections import rollup, runner
from persistence.sqlite_v2.workers import _core
from tests.persistence_sqlite_v2.conftest import LAYOUTS, is_provider_module, null_params, without_comments
from tests.persistence_sqlite_v2.test_delete_v2 import create, write
from tests.persistence_sqlite_v2.test_stmt_budgets import store  # the store fixture
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed, receipt_typed_text

# The typed receipt columns a raw-SQL seed fills from its body (P2 A2).
TYPED = ", ".join(RECEIPT_TYPED)
TYPED_SLOTS = ", ".join("?" * len(RECEIPT_TYPED))
TYPED_SET = ", ".join(f"{c} = ?" for c in RECEIPT_TYPED)

T0 = 1_790_000_000.0

# ------------------------------------------------------------------ (H) X1: one compile per statement per connection

#: Statements whose warm re-execution still calls the authorizer, each with the reason. The FTS5 module prepares and
#: runs its own statements on its shadow tables (``<table>_data``, ``_idx``, ``_config``, ``_docsize``) inside an insert
#: into the virtual table, the first time each is needed and, for a ``'delete-all'`` command, on every call; those
#: callbacks name only shadow tables, never the statement's own target, which the test checks.
FTS5_INTERNAL = {
    "search.feed.words": "FTS5 prepares its shadow-table statements lazily inside the insert",
    "search.rebuild.words": "FTS5 'delete-all' runs its own shadow-table statements on every call",
    "search.rebuild.trigram": "FTS5 'delete-all' runs its own shadow-table statements on every call",
    "search.snip.words.put": "FTS5 prepares its shadow-table statements lazily inside the insert (TEMP snippet table)",
}
_NOT_RUN = re.compile(r"^\s*(?:CREATE|DROP|ALTER|VACUUM|BEGIN|COMMIT|END|ROLLBACK|SAVEPOINT|RELEASE|PRAGMA|ATTACH|"
                      r"DETACH|ANALYZE|REINDEX)\b", re.IGNORECASE)
_TEMP_DDL = re.compile(r"^\s*CREATE\s+(?:TEMP|TEMPORARY)\s+|^\s*CREATE\s+VIRTUAL\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?temp\.",
                       re.IGNORECASE)
_TABLE_ACTIONS = {sqlite3.SQLITE_READ, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE}


def _provider_statements() -> list[sql_registry.Statement]:
    for info in pkgutil.walk_packages(v2.__path__, "persistence.sqlite_v2."):
        importlib.import_module(info.name)
    return [s for s in sql_registry.all_statements() if is_provider_module(s.module)]


def _binds(sql: str, value: int) -> Any:
    params = null_params(sql)
    return {name: value for name in params} if isinstance(params, dict) else (value,) * len(params)


class _Connections:
    """One read-write connection per provider layout over a fresh store, its TEMP tables created, each statement
    run on the first layout it prepares on."""

    def __init__(self, directory: Path, statements: list[sql_registry.Statement]) -> None:
        StoreHolder(directory / "state.db").close()
        temp = [s.sql for s in statements if _TEMP_DDL.match(without_comments(s.sql))]
        self.conns = []
        for main, attached in LAYOUTS:
            conn = sqlite3.connect(str(directory / main), isolation_level=None)
            for schema, name in attached:
                conn.execute(f"ATTACH DATABASE ? AS {schema}", (str(directory / name),))
            for sql in temp:
                conn.execute(sql, null_params(sql))
            self.conns.append(conn)
        self.shadow = {row[1] for conn in self.conns[:1] for schema in ("main", "pj", "pl", "temp")
                       for row in conn.execute(f"PRAGMA {schema}.table_list") if row[2] == "shadow"}

    def layout(self, sql: str) -> sqlite3.Connection:
        for conn in self.conns:
            try:
                conn.execute("EXPLAIN " + sql, _binds(sql, 3))
                return conn
            except sqlite3.OperationalError as exc:
                if "no such" not in str(exc):
                    raise
        raise AssertionError(f"prepares on no layout: {sql[:120]}")

    def warm_callbacks(self, sql: str) -> list[tuple[Any, ...]]:
        """The authorizer callbacks of three re-executions of ``sql`` (binds 2, 5, 7) after a warm-up run (binds 3),
        inside a savepoint rolled back after. The authorizer is installed first: installing one expires every
        prepared statement of the connection, so the warm-up compiles and caches it."""
        conn = self.layout(sql)
        seen: list[tuple[Any, ...]] = []
        conn.set_authorizer(lambda *args: (seen.append(args), sqlite3.SQLITE_OK)[1])
        conn.execute("SAVEPOINT sweep")
        try:
            for value in (3, 2, 5, 7):
                if value == 2:
                    seen.clear()
                try:
                    conn.execute(sql, _binds(sql, value)).fetchall()
                except sqlite3.Error:
                    pass                    # a constraint on an empty store: the statement was still prepared
        finally:
            conn.set_authorizer(None)
            conn.execute("ROLLBACK TO sweep")
            conn.execute("RELEASE sweep")
        return seen

    def close(self) -> None:
        for conn in self.conns:
            conn.close()


@pytest.fixture(scope="module")
def connections(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Connections]:
    built = _Connections(tmp_path_factory.mktemp("sweep"), _provider_statements())
    yield built
    built.close()


def test_the_detector_sees_a_bare_bound_limit_recompile(connections: _Connections):
    assert connections.warm_callbacks("SELECT key FROM state_meta ORDER BY key LIMIT ?1")
    assert not connections.warm_callbacks("SELECT key FROM state_meta ORDER BY key LIMIT ?1 + 0")
    assert connections.warm_callbacks("SELECT key FROM state_meta WHERE key LIKE ?1")
    assert not connections.warm_callbacks("SELECT key FROM state_meta WHERE key LIKE +?1")


def test_every_registered_statement_is_compiled_once_per_connection(connections: _Connections):
    statements = _provider_statements()
    names = {s.name for s in statements}
    assert set(FTS5_INTERNAL) <= names, f"stale allow-list entries: {set(FTS5_INTERNAL) - names}"
    recompiled, allowed_misuse, checked = {}, {}, 0
    for statement in statements:
        if _NOT_RUN.match(without_comments(statement.sql)):
            continue
        checked += 1
        seen = connections.warm_callbacks(statement.sql)
        if statement.name in FTS5_INTERNAL:
            own = [args for args in seen if args[0] in _TABLE_ACTIONS and args[1] not in connections.shadow]
            if own:
                allowed_misuse[statement.name] = own[:4]
        elif seen:
            recompiled[statement.name] = len(seen)
    assert checked > 1000
    assert not allowed_misuse, f"allow-listed statements touching non-shadow tables on re-execution: {allowed_misuse}"
    assert not recompiled, f"statements compiled again on every execution: {recompiled}"


def test_list_prefix_runs_its_cached_statement(store: Any):
    store.state_meta.set("loop:a", "1")
    paths = store.holder().paths
    conn = sqlite3.connect(f"file:{paths['state']}?mode=ro", uri=True, isolation_level=None)
    seen = [0]
    try:
        conn.set_authorizer(lambda *_a: (seen.__setitem__(0, seen[0] + 1), sqlite3.SQLITE_OK)[1])
        ranges, like = json.dumps([["loop:", "loop;"]]), "loop:%"
        conn.execute(state_meta._LIST_PREFIX, (ranges, like)).fetchall()
        seen[0] = 0
        for prefix in ("loop:", "LOOP:", "lo"):
            conn.execute(state_meta._LIST_PREFIX, (ranges, prefix + "%")).fetchall()
    finally:
        conn.close()
    assert seen[0] == 0                                   # pre-fix: the bound LIKE pattern recompiled it every call


# ------------------------------------------------------------------ (G): the payload GC grace after a re-spill

@pytest.fixture
def holder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[StoreHolder]:
    monkeypatch.setenv(runner.ENV_SWITCH, "0")
    h = StoreHolder(tmp_path / "state.db")
    try:
        yield h
    finally:
        h.close()


def _payload_at(holder: StoreHolder, sha: str, now: float) -> None:
    holder.write(lambda conn: conn.execute(_payloads._PUT, (sha, 1, "text/plain", b"q", now)), file="payloads")


def _payloads_left(holder: StoreHolder) -> set[str]:
    with holder.read() as conn:
        return {sha for (sha,) in conn.execute("SELECT sha256 FROM pl.payloads")}


def _gc_at(holder: StoreHolder, monkeypatch: pytest.MonkeyPatch, now: float) -> int:
    jobs = runner.JobRunner(holder, owner="gc")
    assert jobs.tick() is not None
    with monkeypatch.context() as patched:
        patched.setattr(runner, "time", types.SimpleNamespace(time=lambda: now, monotonic=time.monotonic,
                                                               sleep=time.sleep))
        return jobs.payload_gc(holder)


def test_a_respilled_body_keeps_the_full_grace_while_its_writer_is_suspended(holder: StoreHolder,
                                                                             monkeypatch: pytest.MonkeyPatch):
    sha = "b" * 64
    _payload_at(holder, sha, T0)                                 # first spill, never named
    respill = T0 + _payloads.REFRESH_AFTER_S - 1.0               # inside the margin: the stamp stays T0
    _payload_at(holder, sha, respill)                            # payload committed; the naming commit is suspended
    with holder.read() as conn:
        assert conn.execute("SELECT created_at FROM pl.payloads").fetchone()[0] == T0
    # A GC pass less than PAYLOAD_GC_AGE_S after the re-spill keeps it (pre-fix: deleted, the cutoff was past T0).
    assert _gc_at(holder, monkeypatch, respill + runner.PAYLOAD_GC_AGE_S - 1.0) == 0
    assert _payloads_left(holder) == {sha}
    # Past the full grace plus the margin, an unnamed body is collected.
    assert _gc_at(holder, monkeypatch, T0 + runner.PAYLOAD_GC_AGE_S + _payloads.REFRESH_AFTER_S + 1.0) == 1
    assert _payloads_left(holder) == set()


# ------------------------------------------------------------------ (H) X2: a spilled run result

def test_a_respilled_run_result_is_rewritten_only_once_stale(holder: StoreHolder):
    result = {"text": "r" * (_core.SPILL_BYTES + 10)}
    _text, sha = _core._result_cells(holder, result, T0)
    assert sha is not None
    _core._result_cells(holder, result, T0 + 60.0)
    with holder.read() as conn:
        stamp = conn.execute("SELECT created_at FROM pl.payloads WHERE sha256 = ?", (sha,)).fetchone()[0]
    assert stamp == T0                                           # pre-fix: T0 + 60 (unconditional refresh)
    _core._result_cells(holder, result, T0 + _payloads.REFRESH_AFTER_S + 1.0)
    with holder.read() as conn:
        stamp = conn.execute("SELECT created_at FROM pl.payloads WHERE sha256 = ?", (sha,)).fetchone()[0]
    assert stamp == T0 + _payloads.REFRESH_AFTER_S + 1.0
    assert "workers.core.result.put" not in {s.name for s in sql_registry.all_statements()}


# ------------------------------------------------------------------ (J): the listings' creation receipts

def _receipt(store: Any, sid: str, body: Any) -> None:
    text = body if isinstance(body, str) else json.dumps(body)
    write(store, f"INSERT INTO receipts(key, kind, session_id, result_json, created_at, {TYPED}) "
                 f"VALUES (?, 'create', ?, ?, 0, {TYPED_SLOTS})", (f"create:{sid}", sid, text, *receipt_typed_text(text)))


def _old_lineages(conn: Any) -> list[list[str]]:
    """The pre-fix read: its statement (SQLite's path reads the first of a repeated key) and its whole-body filter
    (``json.loads`` keeps the last)."""
    out = []
    for (text,) in conn.execute("SELECT result_json FROM receipts WHERE key >= 'create:' AND key < 'create;' "
                                "AND kind = 'create' AND json_valid(result_json) "
                                "AND json_type(result_json, '$.lineage') = 'array'"):
        try:
            receipt = json.loads(text)
        except (TypeError, ValueError):
            continue
        lineage = receipt.get("lineage") if isinstance(receipt, dict) else None
        if (not isinstance(receipt, dict) or not isinstance(receipt.get("session_id"), str)
                or not isinstance(lineage, list) or len(lineage) < 2 or not all(isinstance(s, str) for s in lineage)):
            continue
        out.append(lineage)
    return out


def test_receipts_without_a_reset_chain_transfer_no_receipt_body(store: Any):
    policy = "x\\n" * 4000                                       # a large body, as the fixture's 25 KB receipts
    total = 0
    for i in range(6):
        create(store, f"s{i}")
        body = {"session_id": f"s{i}", "lineage": [f"s{i}"], "policy": policy}
        total += len(json.dumps(body))
        _receipt(store, f"s{i}", body)
    with store.holder().read() as conn:
        rows = conn.execute(_session_listing._LOCAL_RECEIPTS).fetchall()
    assert sum(len(str(cell)) for row in rows for cell in row) < total // 100   # pre-fix: every body, whole


@pytest.mark.parametrize("body", [
    {"session_id": "a", "lineage": ["a", "b"]},
    {"session_id": "a", "lineage": ["a", "b", "c"], "policy": "p"},
    {"session_id": "a", "lineage": ["a"]},
    {"session_id": "a", "lineage": []},
    {"session_id": "a", "lineage": ["a", 3]},
    {"session_id": 7, "lineage": ["a", "b"]},
    {"lineage": ["a", "b"]},
    {"session_id": "a", "lineage": "a,b"},
    {"session_id": "a", "lineage": {"0": "a", "1": "b"}},
    {"session_id": "a", "lineage": ["\u00e9t\u00e9", "b\\u0000"]},
    [["a", "b"]],
    "null",
    # Repeated keys (a migrated receipt keeps its text): SQLite's path read the first, json.loads keeps the last.
    '{"session_id": "a", "lineage": [], "lineage": ["a", "b"]}',
    '{"session_id": "a", "lineage": ["a", "b"], "lineage": []}',
    '{"session_id": "a", "lineage": ["a", "b"]}',
    '{"session_id": 1, "session_id": "a", "lineage": ["a", "b"]}',
    '{"session_id": "a", "session_id": 1, "lineage": ["a", "b"]}',
    '{"\\u006cineage": ["a", "b"], "session_id": "a"}',
])
def test_the_reset_chain_read_matches_the_whole_body_filter(store: Any, body: Any):
    create(store, "a")
    create(store, "b")
    _receipt(store, "a", body)
    with store.holder().read() as conn:
        want = _old_lineages(conn)
        graph = Graph.lazy(conn)
        _superseded, heads = _session_listing._local_lineages(conn, graph)
    assert sorted(heads.values()) == sorted(want)


# ------------------------------------------------------------------ (M) HK-F7: one-snapshot export

def _exchange(n: int) -> list[NewMessage]:
    return [NewMessage("user" if i % 2 == 0 else "assistant", f"line {i}") for i in range(n)]


def test_export_reads_its_row_totals_and_transcript_in_one_snapshot(store: Any, monkeypatch: pytest.MonkeyPatch):
    create(store, "e1")
    store.messages.append_batch(SessionId("e1"), _exchange(4))
    plain = store.maintenance.export_session(SessionId("e1"))
    assert plain is not None and plain.session.message_count == len(plain.messages) == 4

    def appending(real: Callable[..., Any]) -> Callable[..., Any]:
        def read_page(*args: Any, **kwargs: Any) -> Any:
            # Another connection commits a message after the row and its counts were read, before the transcript.
            done = threading.Thread(target=lambda: store.messages.append(SessionId("e1"), NewMessage("user", "late")))
            done.start()
            done.join()
            return real(*args, **kwargs)
        return read_page
    monkeypatch.setattr(messages_mod, "read_page", appending(messages_mod.read_page))       # the pre-fix path
    if hasattr(_portability, "read_page"):
        monkeypatch.setattr(_portability, "read_page", appending(_portability.read_page))
    exported = store.maintenance.export_session(SessionId("e1"))
    assert exported is not None
    assert exported.session.message_count == len(exported.messages) == 4    # pre-fix: 4 counted, 5 exported
    with store.holder().read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = 'e1'").fetchone()[0] == 5


def test_export_holds_one_read_lease_and_matches_get_and_read_transcript(store: Any, monkeypatch: pytest.MonkeyPatch):
    create(store, "e2")
    store.messages.append_batch(SessionId("e2"), _exchange(6))
    holder = store.holder()
    leases = [0]
    real = holder.read

    def counting(*args: Any, **kwargs: Any) -> Any:
        leases[0] += 1
        return real(*args, **kwargs)
    monkeypatch.setattr(holder, "read", counting)
    assert store.maintenance.export_session(SessionId("e2")) is not None
    assert leases[0] == 1                                        # pre-fix: the row, each lazy group and the transcript

    async def queue() -> None:                                   # stays queued: no immediate drain on a loop thread
        store.usage.queue_usage(SessionId("e2"), UsageDelta(tokens=TokenCounts(input_tokens=11, output_tokens=5),
                                                            api_call_count=1, estimated_cost_usd=0.25))
    asyncio.run(queue())
    assert holder.usage_buffer.pending("e2") == 1
    leases[0] = 0
    exported = store.maintenance.export_session(SessionId("e2"))
    assert leases[0] == 2                                        # read, drain the owed usage, read again
    monkeypatch.setattr(holder, "read", real)
    record = store.sessions.get(SessionId("e2"))
    assert record is not None and exported is not None
    cells = record.as_session_row()
    for name in ("message_count", "tool_call_count", "input_tokens", "output_tokens", "estimated_cost_usd", "title"):
        assert getattr(exported.session, name) == cells.get(name), name
    assert exported.session.input_tokens == 11                   # the queued usage was drained before the snapshot
    assert exported.messages == store.messages.read_transcript(SessionId("e2"))


def _after_row_read(store: Any, monkeypatch: pytest.MonkeyPatch, action: Callable[[], None]) -> None:
    """Run ``action`` on another thread right after the export reads its session row (before its counts and its
    transcript); on the pre-fix provider, right after ``sessions.get`` returned."""
    def wrap(real: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any, **kwargs: Any) -> Any:
            out = real(*args, **kwargs)
            done = threading.Thread(target=action)
            done.start()
            done.join()
            return out
        return run
    if hasattr(_portability, "read_page"):
        monkeypatch.setattr(_portability, "read_rows", wrap(_portability.read_rows))
    else:
        monkeypatch.setattr(type(store.sessions), "get", wrap(type(store.sessions).get))


def test_a_fold_after_the_row_read_never_reaches_the_exported_counts(store: Any, monkeypatch: pytest.MonkeyPatch):
    create(store, "e3")
    store.messages.append_batch(SessionId("e3"), _exchange(4))
    rollup.fold_now(store.holder())

    def late() -> None:                                      # a message commits and the rollup folds it
        store.messages.append(SessionId("e3"), NewMessage("user", "late"))
        rollup.fold_now(store.holder())
    _after_row_read(store, monkeypatch, late)
    exported = store.maintenance.export_session(SessionId("e3"))
    assert exported is not None
    assert exported.session.message_count == len(exported.messages) == 4    # pre-fix (Astra F1): 5 counted, 4 exported


def test_a_payload_removed_after_the_row_read_is_still_exported_whole(store: Any, monkeypatch: pytest.MonkeyPatch):
    create(store, "e4")
    body = "\u00e9" * 40_000                                    # spilled to payloads.db
    store.messages.append_batch(SessionId("e4"), [NewMessage("user", "q"), NewMessage("assistant", body)])
    _after_row_read(store, monkeypatch, lambda: store.holder().write(
        lambda conn: conn.execute("DELETE FROM payloads"), file="payloads"))
    exported = store.maintenance.export_session(SessionId("e4"))
    assert exported is not None and exported.messages[-1].content == body          # read in the pinned snapshot


def test_exporting_an_unknown_session_with_queued_usage_creates_nothing(store: Any):
    async def queue() -> None:          # on an event loop thread the delta stays queued (no immediate drain)
        store.usage.queue_usage(SessionId("ghost"), UsageDelta(tokens=TokenCounts(input_tokens=3), api_call_count=1))
    asyncio.run(queue())
    assert store.holder().usage_buffer.pending("ghost") == 1
    assert store.maintenance.export_session(SessionId("ghost")) is None            # Astra F2: no placeholder row
    with store.holder().read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions WHERE id = 'ghost'").fetchone()[0] == 0


def test_exporting_an_unknown_session_is_none(store: Any):
    assert store.maintenance.export_session(SessionId("nope")) is None
    assert store.maintenance.export_session(SessionId("")) is None


# ------------------------------------------------------------------ Gate C 6a: the rekey probe of an absent profile

def test_the_rekey_probe_decodes_only_route_and_entry(store: Any, monkeypatch: pytest.MonkeyPatch):
    policy = "\u2014 line\\n" * 3000
    total = 0
    for i in range(5):
        body = json.dumps({"route": f"agent:other:t:{i}", "entry": {"session_key": f"agent:other:t:{i}",
                                                                     "origin": {"profile": "other"}}, "policy": policy})
        total += len(body)
        write(store, f"INSERT INTO receipts(key, kind, result_json, created_at, {TYPED}) "
                     f"VALUES (?, 'create', ?, 0, {TYPED_SLOTS})", (f"create:r{i}", body, *receipt_typed_text(body)))
    decoded = [0]
    real = json.loads

    def counting(text: Any, *args: Any, **kwargs: Any) -> Any:
        decoded[0] += len(text)
        return real(text, *args, **kwargs)
    monkeypatch.setattr(profile_identity.json, "loads", counting)
    counts = store.profile_identity.rekey_profile("ghost", "beta").as_dict()
    assert set(counts.values()) == {0}
    assert decoded[0] < total // 20                              # pre-fix: every receipt decoded whole


def test_the_rekey_probe_scans_session_origins_once(store: Any):
    with store.holder().read() as conn:
        plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + profile_identity._REKEY_PRESENT,
                                               ("agent:a:", "agent:a;", "a"))]
    assert sum(1 for line in plan if line.startswith("SCAN o")) == 1          # pre-fix: 2


_MEMBERS_SCHEMA = "CREATE TABLE receipts (key TEXT PRIMARY KEY, kind TEXT, result_json TEXT) WITHOUT ROWID"


@pytest.mark.parametrize("raw", [
    '{"route": "elsewhere", "route": "agent:alpha:t:1"}',
    '{"route": "agent:alpha:t:1", "route": "elsewhere"}',
    '{"\\u0072oute": "agent:alpha:t:1"}',
    '{"route": "agent:\\u0061lpha:t:1"}',
    '{"route": "\\ud800agent:alpha:"}',
    '{"route": "agent:alpha:\\ud800"}',
    '{"route": 5, "entry": "agent:alpha:"}',
    '{"entry": {"session_key": "agent:alpha:x"}}',
    '{"entry": {"session_key": "elsewhere", "session_key": "agent:alpha:x"}}',
    '{"entry": {"origin": {"profile": "alpha", "profile": "other"}}}',
    '{"entry": {"origin": {"profile": "other", "profile": "alpha"}}}',
    '{"entry": {"origin": {"profile": "alpha"}}, "entry": {}}',
    '{"entry": {}, "entry": {"origin": {"profile": "alpha"}}}',
    '{"entry": [{"origin": {"profile": "alpha"}}]}',
    '[{"route": "agent:alpha:"}]',
    '"agent:alpha:"',
    '{"route": "AGENT:alpha:"}',
    '{"route": "agent:alphabet:"}',
    '{"policy": "agent:alpha: \\u2014"}',
])
def test_the_rekey_probe_agrees_with_the_rewrite_decoder(raw: str):
    conn = sqlite3.connect(":memory:")
    conn.execute(_MEMBERS_SCHEMA)
    for kind in ("bind", "create"):
        conn.execute("DELETE FROM receipts")
        conn.execute("INSERT INTO receipts VALUES (?, ?, ?)", (f"{kind}:x", kind, raw))
        want = profile_identity._moved_receipt(raw, "alpha", "beta") is not None
        assert profile_identity._receipts_present(conn, "alpha", "beta") is want, (kind, raw)
    conn.close()


def test_the_rekey_probe_skips_a_null_receipt():
    conn = sqlite3.connect(":memory:")
    conn.execute(_MEMBERS_SCHEMA)
    conn.execute("INSERT INTO receipts VALUES ('create:x', 'create', NULL)")
    assert profile_identity._receipts_present(conn, "alpha", "beta") is False
    conn.close()
