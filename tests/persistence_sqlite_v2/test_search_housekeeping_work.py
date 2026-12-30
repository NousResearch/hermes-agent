"""Regressions for the search and housekeeping family: each case fails on the pre-fix provider
(``sqlite-v2/perf-r3-measure``) and passes after it, proving the redundant SQL, Python work or writer-lock hold its
finding names is gone, and the result unchanged where an equivalence applies.

Findings: S2, S3, S4, S6, S9, S10 (search); HK-F3, HK-F4, HK-F5, HK-F6, HK-F9, HK-F10, HK-F12, HK-F13 (housekeeping).
"""

from __future__ import annotations

import dataclasses
import json
import random
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.search import SearchSort
from persistence.housekeeping.maintenance import PruneCriteria
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.conversation import _session_graph
from persistence.sqlite_v2.conversation._session_graph import Graph
from persistence.sqlite_v2.housekeeping import delete_engine, maintenance, state_meta
from persistence.sqlite_v2.projections import search_docs, search_feeder, search_purge, search_query
from tests.persistence_sqlite_v2.conftest import null_params
from tests.persistence_sqlite_v2.test_delete_v2 import (
    DAY, _activity, _seed_selection_store, create, end, write,
)
from tests.persistence_sqlite_v2.test_stmt_budgets import measuring

T0 = 1_790_000_000.0


def _append(store: Any, sid: str, role: str, content: Any, at: float, **fields: Any) -> int:
    return int(store.messages.append(SessionId(sid), NewMessage(role, content, at, **fields)))


def _sql(window: Any) -> list[str]:
    return [sql for sql, _many in window.statements]


class _Writes:
    """``holder.write`` recording the file of every write transaction a block opens."""

    def __init__(self, holder: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self.files: list[str] = []
        real = holder.write

        def spy(fn: Any, *args: Any, **kwargs: Any) -> Any:
            self.files.append(kwargs.get("file", "state"))
            return real(fn, *args, **kwargs)
        monkeypatch.setattr(holder, "write", spy)


# ------------------------------------------------------------------ S10: the idle purge tick

def test_an_idle_purge_tick_opens_no_projections_write(store: Any, monkeypatch: pytest.MonkeyPatch):
    holder = store.holder()
    writes = _Writes(holder, monkeypatch)
    assert search_purge.drain_purge(holder) == 0
    assert writes.files == []                                  # pre-fix: one projections write per idle tick


def test_a_queued_drainable_docid_or_an_owed_debt_still_drains(store: Any):
    create(store, "s")
    row = _append(store, "s", "user", "purge me", T0)
    store.search.feed_now()
    holder = store.holder()
    holder.write(lambda pj: pj.execute("INSERT INTO search_purge(docid) VALUES (?)", (row,)), file="projections")
    assert search_purge.drain_purge(holder) == 1
    assert search_purge.pending(holder) == 0
    holder.write(lambda pj: pj.execute("UPDATE search_state SET avg_debt = ? WHERE singleton = 1",
                                       (json.dumps({"search_msg": [0, 0, 0, 0]}),)), file="projections")
    assert search_purge.pending(holder) == 1
    search_purge.drain_purge(holder)                           # a leftover debt alone still opens the drain
    assert search_purge.pending(holder) == 0


# ------------------------------------------------------------------ S3: the snippet scratch table

def test_a_snippet_page_on_a_warm_reader_runs_no_create(store: Any):
    create(store, "s")
    _append(store, "s", "user", "snippet target words", T0)
    store.search.feed_now()
    store.search.search_messages("snippet")                    # the reader's first page creates temp.snip
    creates = {sql_registry.get("search.snip.words.create").sql}
    with measuring(store) as window:
        hits = store.search.search_messages("snippet")
    assert hits and hits[0].snippet and ">>>" in hits[0].snippet
    assert not creates.intersection(_sql(window)), window.listing()


# ------------------------------------------------------------------ S6: filter-free match statements

def test_a_page_without_source_or_start_filters_joins_no_session_or_origin(store: Any):
    for sid, source in (("a", "cli"), ("b", "telegram")):
        create(store, sid, source)
        for n in range(4):
            _append(store, sid, "user", f"sixterm row {n}", T0 + n)
    store.search.feed_now()
    plain = {s.sql for s in sql_registry.all_statements() if s.name.startswith("search.match.") and
             s.name.endswith(".plain")}
    joined = {s.sql for s in sql_registry.all_statements() if s.name.startswith("search.match.") and
              not s.name.endswith(".plain")}
    assert plain and all("sessions s" not in sql and "session_origins o" not in sql for sql in plain)
    for kwargs in ({}, {"sort": SearchSort.NEWEST}):
        with measuring(store) as window:
            store.search.search_messages("sixterm", **kwargs)
        ran = set(_sql(window))
        assert ran & plain and not ran & joined, window.listing()
    with measuring(store) as window:
        assert len(store.search.search_messages("sixterm", source_filter=["telegram"])) == 4
    assert set(_sql(window)) & joined, window.listing()       # a source filter takes the joined form


@pytest.mark.parametrize("order", ["relevance", "newest", "oldest"])
def test_the_plain_and_joined_statements_answer_alike(store: Any, order: str):
    for sid in ("a", "b"):
        create(store, sid)
        for n in range(6):
            _append(store, sid, ("user", "assistant", "tool")[n % 3], f"plainterm {'x ' * n}", T0 + n,
                    **({"tool_name": "terminal"} if n % 3 == 2 else {}))
    store.search.feed_now()
    filters = search_query.Filters(limit=50, include_inactive=True)
    with store.holder().read(snapshot=True) as conn:
        for table in ("search_msg", "search_trigram"):
            params = {"q": "plainterm", **filters.params()}
            joined = [r[0] for r in conn.execute(search_query._MATCH[(table, order, True)], params)]
            plain = [r[0] for r in conn.execute(search_query._MATCH[(table, order, False)], params)]
            assert plain == joined and (table == "search_trigram" or joined)


# ------------------------------------------------------------------ S2 and S4: what read_docs reads

def test_read_docs_reads_only_the_part_slots_search_uses(store: Any, monkeypatch: pytest.MonkeyPatch):
    create(store, "s")
    row = _append(store, "s", "assistant", "the visible answer", T0, reasoning="private chain of thought",
                  reasoning_content="more reasoning", platform_message_id="pm-1",
                  display_metadata={"k": "v"})
    seen: list[int] = []
    real = search_docs._part

    def recording(r: Any) -> Any:
        seen.append(int(r[14]))
        return real(r)
    monkeypatch.setattr(search_docs, "_part", recording)
    with store.holder().read(snapshot=True) as conn:
        doc = search_docs.read_docs(conn, [row])[row]
    assert doc.content == "the visible answer" and doc.cells["role"] == "assistant"
    # pre-fix: reasoning (0, 1), 10. Display metadata (7), the live-carry marker (14) and the summary flag (16) are read
    # since main c428737fbc8 and 89fb4849ebd: a document's model-only and ungrouped marks (search_docs.F_MODEL_ONLY,
    # F_UNGROUPED), and a carried original's document keeping its own text.
    assert seen and all(o in (4, 7, 8, 9, 14, 15, 16, 99) or o >= 100 for o in seen), seen


def test_only_the_page_s_hits_read_their_session_model(store: Any):
    create(store, "s")
    hit, neighbour = _append(store, "s", "user", "a hit", T0), _append(store, "s", "assistant", "its neighbour", T0 + 1)
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO usage(session_id, entry, at, model) VALUES ('s', 'call', 0, 'model-x')"))
    with store.holder().read(snapshot=True) as conn:
        docs = search_docs.read_docs(conn, [hit, neighbour], hits=[hit])
    assert docs[hit].model == "model-x"
    assert docs[neighbour].model is None                       # pre-fix: every row of the page read the model


# ------------------------------------------------------------------ S9: one feeder batch

def test_a_feeder_batch_reads_its_own_entries_as_a_range_and_probes_only_edit_targets(
        store: Any, monkeypatch: pytest.MonkeyPatch):
    create(store, "s")
    first = _append(store, "s", "user", "older row", T0)
    store.search.feed_now()
    rows = [_append(store, "s", "user", f"batch row {n}", T0 + 1 + n) for n in range(5)]
    calls: list[tuple[list[int], Any]] = []
    real = search_feeder.read_docs

    def recording(conn: Any, ids: Any, **kwargs: Any) -> Any:
        calls.append((sorted(ids), kwargs.get("span")))
        return real(conn, ids, **kwargs)
    monkeypatch.setattr(search_feeder, "read_docs", recording)
    present = sql_registry.get("search.feed.present").sql
    with measuring(store) as window:
        store.search.feed_now()
    assert calls == [([], (first, rows[-1]))]                  # pre-fix: every own id through json_each, no span
    assert present not in _sql(window), window.listing()      # pre-fix: every own id probed under the writer lock
    assert [h.message_id for h in store.search.search_messages("batch", limit=10)]


def test_an_edit_target_below_the_batch_is_still_probed_and_reindexed(store: Any):
    create(store, "s")
    target = _append(store, "s", "user", "before the edit", T0)
    store.search.feed_now()
    store.messages.set_user_message_content(SessionId("s"), target, "after the edit")
    with measuring(store) as window:
        store.search.feed_now()
    assert sql_registry.get("search.feed.present").sql in _sql(window)   # the target below the batch is probed
    assert [int(h.message_id) for h in store.search.search_messages("after")] == [target]
    assert store.search.search_messages("before") == ()


# ------------------------------------------------------------------ HK-F9: the prefix listing

def test_hk_f9_list_prefix_seeks_the_key_index(store: Any):
    statement = sql_registry.get("state_meta.list_prefix")
    with store.holder().read() as conn:
        plan = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + statement.sql, null_params(statement.sql))]
    assert any("USING INDEX sqlite_autoindex_state_meta_1 (key>? AND key<?)" in p for p in plan), plan
    assert not any(p.startswith("SCAN state_meta") for p in plan), plan    # pre-fix: SCAN state_meta


def test_hk_f9_the_ranges_match_exactly_what_the_case_folding_like_matched(store: Any):
    rng = random.Random(36)
    alphabet = ["a", "A", "b", "B", "o", "O", "_", "%", "\\", ":", "\u00e9", "\u00c9", "z", "\U0010ffff", "\x00"]
    keys = {"".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6))) for _ in range(600)}
    keys = {k for k in keys if not k.startswith("\x00")}       # a key's text must not be empty before its first NUL
    for key in sorted(keys):
        store.state_meta.set(key, "v")
    like = "SELECT key FROM state_meta WHERE key LIKE ? ESCAPE '\\' ORDER BY rowid"
    with store.holder().read() as conn:
        for _ in range(400):
            prefix = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6)))
            want = [r[0] for r in conn.execute(like, (state_meta._like_prefix(prefix),))]
            assert [e.key for e in store.state_meta.list_prefix(prefix)] == want, prefix


# ------------------------------------------------------------------ HK-F10: rekey of an absent profile

def test_hk_f10_rekey_of_an_absent_profile_opens_no_write(store: Any, monkeypatch: pytest.MonkeyPatch):
    create(store, "s", session_key="agent:other:telegram:1", profile_name="other")
    writes = _Writes(store.holder(), monkeypatch)
    counts = store.profile_identity.rekey_profile("ghost", "beta")
    assert set(counts.as_dict().values()) == {0} and len(counts.as_dict()) == 12
    assert writes.files == []                                  # pre-fix: the 15-statement write transaction


@pytest.mark.parametrize("facet", ["origin", "key", "payload", "backend", "route", "receipt", "binding"])
def test_hk_f10_any_one_facet_naming_the_profile_takes_the_write(store: Any, facet: str):
    key = "agent:alpha:telegram:1"
    session_fields: dict[str, dict[str, Any]] = {
        "origin": {"session_key": None, "profile_name": "alpha", "origin": None},
        "key": {"session_key": key, "profile_name": None, "origin": None},
        "payload": {"session_key": None, "profile_name": None, "origin": {"profile": "alpha"}},
        "binding": {},
    }
    rows: dict[str, tuple[str, tuple]] = {
        "backend": ("INSERT INTO backends(id, profile, pid, started_at, last_heartbeat) "
                    "VALUES ('b', 'alpha', 1, 0, 0)", ()),
        "route": ("INSERT INTO routes(route_scope, session_key, entry_text, updated_at) VALUES ('t', ?, '{}', 0)",
                  (key,)),
        "receipt": ("INSERT INTO receipts(key, kind, result_json, created_at) VALUES ('bind:x', 'bind', ?, 0)",
                    (json.dumps({"entry": {"origin": {"profile": "alpha"}}}),)),
        "binding": ("INSERT INTO topic_bindings(profile_name, chat_id, thread_id, user_id, session_key, session_id, "
                    "linked_at, updated_at) VALUES ('other', 'c', 't', 'u', ?, 's', 0, 0)", (key,)),
    }
    if facet in session_fields:
        create(store, "s", **session_fields[facet])
    if facet in rows:
        write(store, *rows[facet])
    assert sum(store.profile_identity.rekey_profile("alpha", "beta").as_dict().values()) == 1


# ------------------------------------------------------------------ HK-F12: the delete engine's TEMP tables

def test_hk_f12_prepare_on_a_prepared_writer_runs_no_create(store: Any):
    creates = set(delete_engine._TEMP)
    holder = store.holder()
    with measuring(store) as window:
        holder.write(delete_engine._prepare)
    ran = _sql(window)
    assert ran == list(delete_engine._CLEAR), window.listing()   # pre-fix: three CREATE TEMP plus three DELETE
    assert not creates.intersection(ran)


def test_hk_f12_prepare_creates_the_tables_on_a_connection_without_them():
    conn = sqlite3.connect(":memory:", isolation_level=None)
    try:
        delete_engine._prepare(conn)
        names = {r[0] for r in conn.execute("SELECT name FROM temp.sqlite_master WHERE type = 'table'")}
        assert {"_del_closure", "_del_victims", "_del_ids"} <= names
    finally:
        conn.close()


# ------------------------------------------------------------------ HK-F6: the export bound

def test_hk_f6_export_safety_is_one_statement_without_the_node_projection(store: Any):
    create(store, "s")
    store.messages.append_batch(SessionId("s"), [NewMessage("user", f"m{n}") for n in range(3)])
    nodes_sql = sql_registry.get("sessions.nodes").sql
    with measuring(store) as window:
        assert store.maintenance.assert_export_safe(SessionId("s"), 10) == 3
    assert _sql(window) == [sql_registry.get("maintenance.export_count").sql], window.listing()
    assert nodes_sql not in _sql(window)                       # pre-fix: sessions.nodes, then the count
    assert store.maintenance.assert_export_safe(SessionId("nobody"), 10) == 0


# ------------------------------------------------------------------ HK-F13: prune selection off the writer lock

def _catalogs(store: Any, monkeypatch: pytest.MonkeyPatch,
              selections: list[tuple[bool, bool]] | None = None) -> list[tuple[bool, bool]]:
    """Record, per full-store ``Graph(conn)``: whether it was built inside a write transaction (the writer lock held),
    and whether it read the writer's state-only statement forms. With ``selections``, record the same per narrow prune
    selection (``maintenance._Selection``), the read that replaced the whole graph."""
    built: list[tuple[bool, bool]] = []
    inside = [False]
    real_write = store.holder().write

    def write(fn: Any, *args: Any, **kwargs: Any) -> Any:
        def body(conn: Any) -> Any:
            inside[0] = True
            try:
                return fn(conn)
            finally:
                inside[0] = False
        return real_write(body, *args, **kwargs)
    monkeypatch.setattr(store.holder(), "write", write)
    real = Graph.__init__

    def recording(self: Graph, conn: Any, **kwargs: Any) -> None:
        built.append((inside[0], _session_graph._on_writer(conn)))
        real(self, conn, **kwargs)
    monkeypatch.setattr(Graph, "__init__", recording)
    if selections is not None:
        real_selection = maintenance._Selection.__init__

        def selecting(self: Any, conn: Any, *args: Any, **kwargs: Any) -> None:
            selections.append((inside[0], _session_graph._on_writer(conn)))
            real_selection(self, conn, *args, **kwargs)
        monkeypatch.setattr(maintenance._Selection, "__init__", selecting)
    return built


def test_hk_f13_the_ghost_sweep_never_reads_the_catalog(store: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    old = time.time() - 2 * DAY
    for name in ("ghost", "young"):
        create(store, name, "tui")
        end(store, name, started=None if name == "young" else old)
    built = _catalogs(store, monkeypatch)
    assert store.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path)) == ("ghost",)
    assert built == []                                         # pre-fix: the store-wide catalog under the writer lock


def test_hk_f13_an_empty_ghost_sweep_opens_no_write(store: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    writes = _Writes(store.holder(), monkeypatch)
    assert store.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path)) == ()
    assert writes.files == []


def test_hk_f13_prune_reads_its_graph_outside_the_write_transaction(store: Any, monkeypatch: pytest.MonkeyPatch,
                                                                    tmp_path: Path):
    for name in ("old", "new"):
        create(store, name)
        started = time.time() - (200 * DAY if name == "old" else DAY)
        end(store, name, at=started, started=started)
    selections: list[tuple[bool, bool]] = []
    built = _catalogs(store, monkeypatch, selections)
    result = store.maintenance.prune_sessions(90, media_root=str(tmp_path))
    assert result.deleted_ids == ("old",)
    # Outside the write, through the writer's own state-only statements; pre-fix: [(True, True)], under the lock.
    # Since L22 (spec 036 pp-h) the selection is the narrow statement, never a whole Graph.
    assert built == [] and selections == [(False, True)], (built, selections)


def test_hk_f13_a_commit_between_the_snapshot_and_the_write_reselects_inside_the_write(
        store: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A session that stops being a ghost after the snapshot selection read it is never deleted: the write sees the
    commit counter move and selects again under the writer lock."""
    old = time.time() - 2 * DAY
    for name in ("ghost", "revived"):
        create(store, name, "tui")
        end(store, name, started=old)
    real = delete_engine.local_conversations
    revived: list[bool] = []

    def commit_between(conn: Any) -> Any:
        if not revived:
            revived.append(True)
            store.messages.append_batch(SessionId("revived"), [NewMessage("user", "I am back")])
        return real(conn)
    monkeypatch.setattr(delete_engine, "local_conversations", commit_between)
    built = _catalogs(store, monkeypatch)
    assert store.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path)) == ("ghost",)
    assert revived and built == []


def test_hk_f13_prune_after_a_concurrent_pin_keeps_the_pinned_row(store: Any, monkeypatch: pytest.MonkeyPatch,
                                                                  tmp_path: Path):
    for name in ("a", "b"):
        create(store, name)
        end(store, name, at=time.time() - 200 * DAY, started=time.time() - 200 * DAY)
    real = delete_engine.local_conversations
    pinned: list[bool] = []

    def pin_between(conn: Any) -> Any:
        if not pinned:
            pinned.append(True)
            write(store, "INSERT INTO session_views(principal_id, session_id, pinned, updated_at) "
                         "SELECT owner_principal_id, id, 1, 0 FROM sessions WHERE id = 'b'")
        return real(conn)
    monkeypatch.setattr(delete_engine, "local_conversations", pin_between)
    selections: list[tuple[bool, bool]] = []
    built = _catalogs(store, monkeypatch, selections)
    assert store.maintenance.prune_sessions(90, media_root=str(tmp_path)).deleted_ids == ("a",)
    # The snapshot read, then the reselection in the write; since L22 (spec 036 pp-h) narrow selections, no Graph.
    assert built == [] and selections == [(False, True), (True, True)], (built, selections)


# ------------------------------------------------------------------ HK-F3 and HK-F4: the narrow selection

def test_hk_f3_list_prune_candidates_reads_no_catalog_and_matches_the_graph(store: Any,
                                                                            monkeypatch: pytest.MonkeyPatch):
    _seed_selection_store(store)
    catalog = sql_registry.get("sessions.catalog").sql
    criteria = [PruneCriteria(), PruneCriteria(include_pinned=True), PruneCriteria(min_messages=1),
                PruneCriteria(archived=True), PruneCriteria(archived=False), PruneCriteria(user_id="u1"),
                PruneCriteria(lineage_tips_only=True), PruneCriteria(title_like="bot")]
    checked = 0
    for crit in criteria:
        for days in (None, 1, 30, 90, 400):
            for source in (None, "telegram"):
                with measuring(store) as window:
                    got = store.maintenance.list_prune_candidates(days, source, criteria=crit)
                assert catalog not in _sql(window), window.listing()   # pre-fix: the full catalog on every call
                with monkeypatch.context() as m:
                    m.setattr(maintenance, "_narrow", lambda d, c: (c, False, None))
                    want = store.maintenance.list_prune_candidates(days, source, criteria=crit)
                assert got == want, (crit, days, source)
                checked += len(want)
    assert checked > 50


def test_hk_f4_the_selection_applies_ended_source_and_archived_in_sql_and_still_matches(store: Any):
    now = _seed_selection_store(store)
    with store.holder().read(snapshot=True) as conn:
        everything = maintenance._Selection(conn, None)
        ended = maintenance._Selection(conn, None, ended=True)
        assert len(ended.by_id) < len(everything.by_id)          # pre-fix: _Selection takes no ended filter
        assert all(n.ended_at is not None or n["pinned"] for n in ended.by_id.values())
        telegram = maintenance._Selection(conn, None, source="telegram")
        assert all(n.source == "telegram" or n["pinned"] for n in telegram.by_id.values())
        unarchived = maintenance._Selection(conn, None, archived=False)
        assert all(not n.archived or n["pinned"] for n in unarchived.by_id.values())
    hows: list[dict[str, Any]] = [{}, {"pinned_only": True}, {"ended": False}, {"ended": None}]
    for crit in (PruneCriteria(), PruneCriteria(archived=True), PruneCriteria(archived=False),
                 PruneCriteria(include_pinned=True), PruneCriteria(include_open=True)):
        for before in (None, now - 30 * DAY, now + DAY):
            resolved = dataclasses.replace(crit, last_active_before=before)
            for source in (None, "telegram", "tui"):
                for how in hows:
                    with store.holder().read(snapshot=True) as conn:
                        want = {n.id for n in maintenance.select(Graph(conn), maintenance._Facts(conn), None, source,
                                                                 resolved, **how)}
                        got = {n.id for n in maintenance.select(
                            maintenance._selection(conn, before, source, resolved, how.get("ended", True)),
                            maintenance._Facts(conn), None, source, resolved, **how)}
                    assert got == want, (resolved, source, how)


# ------------------------------------------------------------------ HK-F5: the idle archive order

def test_hk_f5_the_idle_archive_result_is_the_statement_s_own_order(store: Any):
    now = time.time()
    for n, name in enumerate(("late", "early", "middle", "corrupt")):
        create(store, name)
        started = {"late": now - 100 * DAY, "early": now - 300 * DAY, "middle": now - 200 * DAY,
                   "corrupt": 9_000_000_000.0}[name]
        end(store, name, at=now - 100 * DAY, started=started)
        _activity(store, name, now - 100 * DAY)                # recency from activity: the corrupt start still counts
    found = store.maintenance.list_idle_archive_candidates(30)
    assert found == ("corrupt", "early", "middle", "late")     # an untrusted start sorts as 0
    statement = sql_registry.get("maintenance.idle_archive_rows")
    with store.holder().read(snapshot=True) as conn:
        rows = [r[0] for r in conn.execute(statement.sql, (now - 30 * DAY, "compression", "Bot Chat"))]
    assert rows == list(found)                                 # pre-fix: unordered rows, sorted in Python


# ------------------------------------------------------------------ Astra R1 follow-ups

def test_astra_f1_prune_counts_from_state_not_a_lagging_rollup(store: Any, tmp_path: Path):
    """The prune's snapshot selection counts messages the writer's way (state.db only): a rollup still counting
    messages the log no longer holds (its removal lags the state commit) never makes an empty row match."""
    from persistence.sqlite_v2.projections import rollup
    started = time.time() - 200 * DAY
    for name in ("emptied", "kept"):
        create(store, name)
        store.messages.append_batch(SessionId(name), [NewMessage("user", "one", started), NewMessage("assistant",
                                                                                                    "two", started)])
        end(store, name, at=started, started=started)
    rollup.fold_now(store.holder())                              # rollup rows count 2 messages each
    write(store, "DELETE FROM messages WHERE session_id = 'emptied'")   # the log empties; the rollup row lags
    deleted = store.maintenance.prune_sessions(90, criteria=PruneCriteria(min_messages=1),
                                               media_root=str(tmp_path)).deleted_ids
    assert deleted == ("kept",)


@pytest.mark.parametrize("kind, raw", [
    # A duplicate key: SQLite's JSON path reads the first ("elsewhere"), the rekey's json.loads the last.
    ("bind", '{"route": "elsewhere", "route": "agent:alpha:telegram:1"}'),
    # The profile spelt by a JSON escape: the raw text never holds "alpha".
    ("create", json.dumps({"entry": {"origin": {"profile": "alpha"}}}).replace("alpha", "\\u0061lpha")),
])
def test_astra_f4_a_receipt_the_rekey_decoder_moves_is_never_skipped(store: Any, kind: str, raw: str):
    write(store, "INSERT INTO receipts(key, kind, result_json, created_at) VALUES (?, ?, ?, 0)", (f"{kind}:x", kind, raw))
    counts = store.profile_identity.rekey_profile("alpha", "beta").as_dict()
    assert counts["api_binding_receipts" if kind == "bind" else "local_policy_receipts"] == 1


def test_astra_f5_a_prefix_with_a_nul_matches_what_the_like_matched(store: Any):
    for key in ("a", "a\x00!", "ab", "A", "b"):
        store.state_meta.set(key, "v")
    like = "SELECT key FROM state_meta WHERE key LIKE ? ESCAPE '\\' ORDER BY rowid"
    with store.holder().read() as conn:
        for prefix in ("a\x00!", "\x00", "A\x00", "ab\x00x"):
            want = [r[0] for r in conn.execute(like, (state_meta._like_prefix(prefix),))]
            assert [e.key for e in store.state_meta.list_prefix(prefix)] == want, repr(prefix)


def test_astra_f6_a_search_page_leaves_no_text_in_the_reader_s_scratch_table(store: Any):
    create(store, "s")
    _append(store, "s", "user", "private words here", T0)
    store.search.feed_now()
    for _ in range(2):
        assert store.search.search_messages("private")
    with store.holder().read() as conn:                         # the same pooled reader (the pool lends its last)
        assert conn.execute("SELECT name FROM temp.sqlite_master WHERE name = 'snip'").fetchall()   # the table stays
        assert conn.execute("SELECT COUNT(*) FROM temp.snip").fetchone()[0] == 0                   # its rows do not


def test_astra_f7_a_read_only_store_still_refuses_the_no_op_mutators(store: Any, tmp_path: Path):
    import persistence_assembly
    from persistence.sqlite_v2._backend import SQLiteV2Backend
    scope = persistence_assembly.profile_scope(home=tmp_path / "home")
    backend = SQLiteV2Backend({scope.hermes_home_key: tmp_path / "home" / "state.db"}, read_only=True)
    try:
        ro = backend.open(scope)
        with pytest.raises(Exception) as rekey:
            ro.profile_identity.rekey_profile("nobody", "beta")
        with pytest.raises(Exception) as ghosts:
            ro.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path))
        with pytest.raises(Exception) as purge:
            search_purge.drain_purge(ro.holder())
        assert all("read" in str(e.value).lower() for e in (rekey, ghosts, purge)), (rekey, ghosts, purge)
    finally:
        backend.close()
