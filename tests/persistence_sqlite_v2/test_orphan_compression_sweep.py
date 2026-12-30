"""``finalize_orphaned_compression_children`` without a whole-store graph.

The sweep finds its orphans with ``lineage.orphans.candidates`` (the open sessions' index and primary-key seeks)
outside the writer lock, returns 0 with no write transaction when none is left, and re-reads them under the lock when
one is. Its result is the base's: the base's walk (``Graph(conn, min_messages=1)`` inside the write, kept here verbatim
as the oracle) and the head's verb run on two copies of one seeded store, with one pinned clock, leave every table of
every store file equal, return the same count and log the same warnings.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.core.errors import PermanentStoreError
from persistence.sqlite_v2 import _registry, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend, translated
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.conversation import lineage
from persistence.sqlite_v2.conversation._session_graph import Graph
from persistence.sqlite_v2.housekeeping.projections_maint import bump_session_projection_revision
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, measuring, store

NOW = 1_800_000_000.0
DAY = 86400.0
OLD = NOW - 8 * DAY
_FILES = ("state.db", "projections.db", "payloads.db")


def _names(window: Any) -> list[str]:
    by_sql = {st.sql: st.name for st in sql_registry.all_statements()}
    return [by_sql.get(sql, "<unregistered>") for sql, _many in window.statements]


def _sql(store: Any, sql: str, params: tuple = ()) -> None:
    store.holder().write(lambda conn: conn.execute(sql, params))


def _session(store: Any, sid: str, *, source: str = "cli", parent: str | None = None,
             kind: SessionLineageKind = SessionLineageKind.NONE, messages: int = 1, at: float = OLD) -> None:
    store.sessions.create(NewSession(SessionId(sid), source,
                                     parent_session_id=SessionId(parent) if parent else None, lineage_kind=kind))
    if messages:
        store.messages.append_batch(SessionId(sid), [NewMessage("user", f"{sid} {n}") for n in range(messages)])
    _sql(store, "UPDATE sessions SET created_at = ?2 WHERE id = ?1", (sid, at))


def _compressed(store: Any, sid: str, **kw: Any) -> None:
    _session(store, sid, **kw)
    store.sessions.end(SessionId(sid), "compression")


def _seed(store: Any) -> dict[str, bool]:
    """Every shape the base's walk tells apart; the value says whether the sweep ends that session."""
    _compressed(store, "p")
    _session(store, "orphan", parent="p")                                       # aged open continuation: ended
    _session(store, "young", parent="p", at=NOW - DAY)                          # not yet aged
    _session(store, "empty", parent="p", messages=0)                            # fewer messages than min_messages=1
    _session(store, "tool-kid", parent="p", source="tool")                      # a tool row
    _session(store, "branch", parent="p", kind=SessionLineageKind.BRANCH)       # fork markers, each kind
    _session(store, "delegate", parent="p", kind=SessionLineageKind.DELEGATE)
    _session(store, "reset", parent="p", kind=SessionLineageKind.RESET)
    _session(store, "busy", parent="p")                                         # a call drove it (buffered: drained)
    store.usage.queue_usage(SessionId("busy"), UsageDelta(
        tokens=TokenCounts(input_tokens=1, output_tokens=1), api_call_count=1, source="cli"))
    _session(store, "idle-usage", parent="p")                                   # a usage row with no API call
    _sql(store, "INSERT INTO usage(session_id, at, api_calls) VALUES ('idle-usage', ?1, 0)", (OLD,))
    _session(store, "ended-kid", parent="p")
    store.sessions.end(SessionId("ended-kid"), "user")
    _session(store, "reason-only", parent="p")                                  # end_reason set, ended_at not
    _sql(store, "UPDATE sessions SET end_reason = 'user' WHERE id = 'reason-only'")
    _session(store, "stamp-only", parent="p")                                   # ended_at set, end_reason not
    _sql(store, "UPDATE sessions SET ended_at = ?1 WHERE id = 'stamp-only'", (OLD,))
    _session(store, "neg-start", parent="p", at=-5.0)                           # untrusted start: reads as 0
    _session(store, "far-start", parent="p", at=4_300_000_000.0)                # untrusted start past the window
    _session(store, "edge-in", parent="p", at=NOW - 7 * DAY - 1e-6)             # the cutoff's two sides
    _session(store, "edge-on", parent="p", at=NOW - 7 * DAY)
    # A chain of children: only its open tip is an orphan.
    _compressed(store, "c0")
    _compressed(store, "c1", parent="c0")
    _session(store, "c2", parent="c1")
    # A child with a live parent, a parent ended otherwise, a parent marked compressed but never stamped.
    _session(store, "live")
    _session(store, "live-kid", parent="live")
    _session(store, "user-ended")
    store.sessions.end(SessionId("user-ended"), "user")
    _session(store, "user-kid", parent="user-ended")
    _session(store, "unstamped")
    _sql(store, "UPDATE sessions SET end_reason = 'compression' WHERE id = 'unstamped'")
    _session(store, "unstamped-kid", parent="unstamped")
    # A child whose parent is gone (the link keeps no parent), and one whose link names any kind but no marker.
    _compressed(store, "gone")
    _session(store, "gone-kid", parent="gone")
    _sql(store, "DELETE FROM sessions WHERE id = 'gone'")
    _session(store, "kinded", parent="p")
    _sql(store, "UPDATE links SET kind = 'delegation' WHERE session_id = 'kinded'")
    # A cycle: x continues y and y continues x; y ended by compression, x open.
    _compressed(store, "y")
    _session(store, "x", parent="y")
    _sql(store, "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('y', 'continuation', 'x', ?1)",
         (OLD,))
    # A session linked to itself.
    _session(store, "self")
    _sql(store, "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES ('self', 'continuation', "
                "'self', ?1)", (OLD,))
    return {sid: sid in {"orphan", "idle-usage", "neg-start", "far-start", "edge-in", "c2", "kinded", "x"}
            for sid in ("orphan", "young", "empty", "tool-kid", "branch", "delegate", "reset", "busy", "idle-usage",
                        "ended-kid", "reason-only", "stamp-only", "neg-start", "far-start", "edge-in", "edge-on",
                        "c2", "live-kid", "user-kid", "unstamped-kid", "gone-kid", "kinded", "x", "self")}


def _base_finalize(repo: Any) -> int:
    """The verb at the stack base (``1e8ef38d785a``), verbatim: the whole-store graph inside the write."""
    holder = repo._holder()
    if not holder.read_only:
        with translated():
            holder.drain_usage()

    def write(conn: Any) -> int:
        graph = Graph(conn, min_messages=1)
        now = time.time()
        cutoff = now - lineage._ORPHAN_AGE_S
        candidates = [
            node.id for node in graph.values()
            if (parent := graph.get(node.parent_id)) is not None
            and graph.continued_parent(node) == parent.id and parent.ended_at is not None
            and node["ended_at"] is None and node["end_reason"] is None and node.started < cutoff
            and node["has_min"]
        ]
        if not candidates:
            return 0
        busy = {r[0] for r in conn.execute(lineage._HAS_CALLS, (json.dumps(candidates),)).fetchall()}
        doomed = [sid for sid in candidates if sid not in busy]
        if not doomed:
            return 0
        ended = int(conn.execute(lineage._ORPHAN_END, (json.dumps(doomed), now)).rowcount or 0)
        if ended:
            bump_session_projection_revision(conn)
        return ended
    return repo._write(write)


def _open(home: Path) -> tuple[Any, Any]:
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    handle = backend.open(scope)
    handle.ready()
    return backend, handle


def _close(backend: Any) -> None:
    backend.close()
    _registry.close_all()


def _tables(home: Path) -> dict[str, list[tuple]]:
    out: dict[str, list[tuple]] = {}
    for name in _FILES:
        conn = sqlite3.connect(f"file:{home / name}?mode=ro", uri=True)
        try:
            for (table,) in conn.execute("SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name"):
                # The revision row's updated_at is stamped by SQLite's own clock (the state_meta_touch trigger's
                # unixepoch('subsec')), which no Python pin reaches: that one cell is left out, its key and value kept.
                columns = ("key, value, CASE WHEN key = 'session_projection_revision' THEN NULL ELSE updated_at END"
                           if (name, table) == ("state.db", "state_meta") else "*")
                out[f"{name}:{table}"] = sorted(conn.execute(f'SELECT {columns} FROM "{table}"').fetchall(), key=repr)
        finally:
            conn.close()
    return out


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Pin ``time.time`` (the verb's ``now``, its ended_at stamp and every stamp a write makes) to one instant."""
    def pin(at: float) -> None:
        monkeypatch.setattr(time, "time", lambda: at)
    return pin


@pytest.fixture
def copies(tmp_path: Path, pinned: Callable[[float], None]) -> Iterator[tuple[Path, Path, dict[str, bool]]]:
    """Two copies of one seeded store (closed), seeded under the pinned clock, and the seed's expected outcome."""
    seeded = tmp_path / "seeded"
    seeded.mkdir()
    pinned(NOW - 30 * DAY)
    backend, handle = _open(seeded)
    try:
        expected = _seed(handle)
    finally:
        _close(backend)
    base, head = tmp_path / "base", tmp_path / "head"
    shutil.copytree(seeded, base)
    shutil.copytree(seeded, head)
    yield base, head, expected


def _run(home: Path, verb: Callable[[Any], int], caplog: pytest.LogCaptureFixture) -> tuple[int, list[str]]:
    backend, handle = _open(home)
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING):
            count = verb(handle.lineage)
    finally:
        _close(backend)
    return count, [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_the_sweep_ends_the_same_sessions_and_leaves_every_table_as_the_base_walk_did(
        copies: tuple[Path, Path, dict[str, bool]], pinned: Callable[[float], None], caplog: pytest.LogCaptureFixture):
    base, head, expected = copies
    pinned(NOW)
    base_count, base_logs = _run(base, _base_finalize, caplog)
    head_count, head_logs = _run(head, lambda repo: repo.finalize_orphaned_compression_children(), caplog)
    assert head_count == base_count == sum(expected.values())
    assert head_logs == base_logs and len(base_logs) == 2      # one per untrusted start, once per sweep
    before, after = _tables(base), _tables(head)
    assert before.keys() == after.keys()
    assert [(t, sorted(set(before[t]) ^ set(after[t]), key=repr)) for t in before if before[t] != after[t]] == []
    ended = {row[0] for row in before["state.db:sessions"] if row[5] == "orphaned_compression"}
    assert ended == {sid for sid, doomed in expected.items() if doomed}


def test_a_second_sweep_ends_nothing_and_opens_no_write_but_still_drains(store: Any, pinned: Callable[[float], None],
                                                                        monkeypatch: pytest.MonkeyPatch):
    pinned(NOW - 30 * DAY)
    _seed(store)
    pinned(NOW)
    assert store.lineage.finalize_orphaned_compression_children() == 8
    holder = store.holder()
    drained: list[int] = []
    real = holder.drain_usage
    monkeypatch.setattr(holder, "drain_usage", lambda *a, **kw: drained.append(1) or real(*a, **kw))
    with measuring(store) as steady:
        assert store.lineage.finalize_orphaned_compression_children() == 0
    assert drained == [1]
    assert "sessions.catalog.writer" not in _names(steady) and "sessions.catalog" not in _names(steady)
    assert _names(steady)[:1] == ["lineage.orphans.candidates"]
    assert not any("IMMEDIATE" in sql.upper() for sql in steady.traced)


def test_a_call_still_buffered_is_drained_before_the_probe_reads(store: Any, pinned: Callable[[float], None]):
    """The drain stays ahead of the probe: a session whose only call is still in the usage buffer is busy."""
    pinned(NOW - 30 * DAY)
    _compressed(store, "p")
    _session(store, "kid", parent="p")
    store.usage.queue_usage(SessionId("kid"), UsageDelta(
        tokens=TokenCounts(input_tokens=1, output_tokens=1), api_call_count=1, source="cli"))
    pinned(NOW)
    with measuring(store) as window:
        assert store.lineage.finalize_orphaned_compression_children() == 0
    names = _names(window)
    assert "lineage.orphans.candidates" in names and "lineage.orphans.calls" in names
    assert not any("IMMEDIATE" in sql.upper() for sql in window.traced[names.index("lineage.orphans.candidates"):])
    assert store.sessions.get(SessionId("kid")).ended_at is None


def test_the_sweep_with_work_reads_no_catalog_and_writes_once(store: Any, pinned: Callable[[float], None]):
    pinned(NOW - 30 * DAY)
    _compressed(store, "p")
    _session(store, "kid", parent="p")
    pinned(NOW)
    with measuring(store) as window:
        assert store.lineage.finalize_orphaned_compression_children() == 1
    names = _names(window)
    assert "sessions.catalog.writer" not in names and "sessions.catalog" not in names
    assert names.count("lineage.orphans.candidates") == 2 and names.count("lineage.orphans.end") == 1
    record = store.sessions.get(SessionId("kid"))
    assert record.end_reason == "orphaned_compression" and record.ended_at == NOW


def test_a_read_only_store_still_refuses_the_sweep(tmp_path: Path):
    """The base wrote through the holder whatever the store held, so a read-only holder raised; with nothing to end it
    still does (the probe runs only where the sweep could write)."""
    backend, _handle = _open(tmp_path)
    _close(backend)
    holder = StoreHolder(tmp_path / "state.db", read_only=True)

    class _ReadOnly:
        def holder(self) -> StoreHolder:
            return holder
    try:
        with pytest.raises(PermanentStoreError, match="read-only"):
            lineage.SQLiteV2LineageRepository(_ReadOnly()).finalize_orphaned_compression_children()
    finally:
        holder.close()


def test_the_write_acts_on_its_own_reread_not_on_the_probe(store: Any, pinned: Callable[[float], None],
                                                          monkeypatch: pytest.MonkeyPatch):
    """A call committed between the probe and the write makes the orphan busy: the write re-reads, ends nothing and
    leaves the revision where it was."""
    pinned(NOW - 30 * DAY)
    _compressed(store, "p")
    _session(store, "kid", parent="p")
    pinned(NOW)
    real, reads = lineage._orphans_to_end, []

    def probe_then_call(conn: Any, cutoff: float, started: dict) -> list[str]:
        found = real(conn, cutoff, started)
        reads.append(found)
        if len(reads) == 1:
            _sql(store, "INSERT INTO usage(session_id, at, api_calls) VALUES ('kid', ?1, 1)", (NOW,))
        return found
    monkeypatch.setattr(lineage, "_orphans_to_end", probe_then_call)
    with store.holder().read() as conn:
        revision = conn.execute("SELECT value FROM state_meta WHERE key = 'session_projection_revision'").fetchone()
    assert store.lineage.finalize_orphaned_compression_children() == 0
    assert reads == [["kid"], []]
    assert store.sessions.get(SessionId("kid")).ended_at is None
    with store.holder().read() as conn:
        assert conn.execute("SELECT value FROM state_meta WHERE key = 'session_projection_revision'").fetchone() == revision
