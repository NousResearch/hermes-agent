"""The sqlite-v2 search repository, feeder and postings purge: unit cases, statement budgets (G1) and plans (G2).

Rows are written through the sessions and messages verbs (and raw canonical rows where a case needs a shape no verb
writes); the feeder runs only where a case runs it, since search itself never feeds. Budgets count with the
counter of ``test_stmt_budgets`` (top-level statements through the holder, transaction control and PRAGMAs excluded,
``executemany`` once); plans are judged by ``test_query_plans``' gate.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

import persistence_assembly
from persistence import RowVisibility, SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.search import SearchIndexRebuildStatus, SearchSort
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2._ddl import FtsDetailError, guard_fts_ddl
from persistence.sqlite_v2.conversation import search as search_repo
from persistence.sqlite_v2.projections import search_docs, search_feeder, search_purge, search_query
from tests.persistence_sqlite_v2 import test_query_plans as g2
from tests.persistence_sqlite_v2 import test_stmt_budgets as budgets
from tests.persistence_sqlite_v2.test_stmt_budgets import assert_independent_of_n, assert_within, measuring

_traced_connections = budgets._traced_connections      # autouse: every holder connection carries the budget trace
# The plan gate's four states and its checks, run here over this task's statements (G2).
stores, planners, cli_stores = g2.stores, g2.planners, g2.cli_stores
_plan_gate = g2.test_every_registered_statement_passes_the_plan_gate_in_all_four_states
_cli_gate = g2.test_every_registered_write_fires_no_scanning_program_under_the_cli

T0 = 1_790_000_000.0
OWN_MODULES = {"persistence.sqlite_v2.conversation.search", *(f"persistence.sqlite_v2.projections.{m}" for m in (
    "search_docs", "search_query", "search_feeder", "search_purge"))}


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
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


def session(store: Any, sid: str, source: str = "cli", *, delegate_child_of: str | None = None) -> SessionId:
    store.sessions.create(NewSession(SessionId(sid), source))
    if delegate_child_of is not None:
        store.holder().write(lambda conn: conn.execute(
            "INSERT INTO links(session_id, kind, from_session_id, created_at) VALUES (?, 'delegation', ?, ?)",
            (sid, delegate_child_of, time.time())))
    return SessionId(sid)


def append(store: Any, sid: str, role: str, content: Any, at: float, **fields: Any) -> int:
    return int(store.messages.append(SessionId(sid), NewMessage(role, content, at, **fields)))


def ids(store: Any, query: str, **kwargs: Any) -> list[int]:
    return [int(hit.message_id) for hit in store.search.search_messages(query, **kwargs)]


def pj(store: Any, sql: str, params: Any = ()) -> list[tuple]:
    """A raw read of projections.db (test inspection only)."""
    conn = sqlite3.connect(str(store.holder().paths["projections"]))
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def averages(store: Any, table: str) -> list[int]:
    (block,) = pj(store, f"SELECT block FROM {table}_data WHERE id = 1")[0]
    return search_purge._varints(block)


def recomputed(store: Any, table: str, columns: int) -> list[int]:
    """The averages record as it should read: the document count and per-column token totals of %_docsize."""
    totals = [0] * (columns + 1)
    for (size,) in pj(store, f"SELECT sz FROM {table}_docsize"):
        sizes = search_purge._varints(size)
        totals[0] += 1
        for k in range(columns):
            totals[k + 1] += sizes[k] if k < len(sizes) else 0
    return totals


def assert_averages_exact(store: Any) -> None:
    assert averages(store, "search_msg") == recomputed(store, "search_msg", 3)
    assert averages(store, "search_trigram") == recomputed(store, "search_trigram", 2)


def cursor(store: Any) -> int:
    return pj(store, "SELECT indexed_through_msg FROM search_state")[0][0]


def queue(store: Any, *docids: int) -> None:
    store.holder().write(lambda conn: conn.executemany("INSERT OR IGNORE INTO search_purge(docid) VALUES (?)",
                                                       [(d,) for d in docids]), file="projections")


def delete_entries(store: Any, *entry_ids: int) -> None:
    """Delete log entries from state.db the way a delete commits them (their parts by cascade), nothing else."""
    store.holder().write(lambda conn: conn.executemany("DELETE FROM messages WHERE id = ?", [(i,) for i in entry_ids]))


# ------------------------------------------------------------------ the feeder

def test_search_never_feeds_and_the_feeder_makes_rows_searchable(store):
    session(store, "s1")
    row = append(store, "s1", "user", "feederneedle body", T0)
    with measuring(store) as window:
        assert ids(store, "feederneedle") == []
    assert all(sql.lstrip().upper().startswith(("SELECT", "WITH")) for sql, _many in window.statements), \
        window.listing()
    assert cursor(store) == 0                                   # search read nothing of the backlog and fed nothing
    assert store.search.feed_now() >= 1
    assert ids(store, "feederneedle") == [row]
    assert cursor(store) == pj(store, "SELECT MAX(docid) FROM search_doc")[0][0]
    assert store.search.feed_now() == 0                         # at the head


def test_documents_carry_legacy_columns_flags_and_empty_documents(store):
    session(store, "s1")
    tool_body = "tool body " + "y" * 9000 + " deepneedle"
    rows = {
        "plain": append(store, "s1", "user", "plain words", T0),
        "empty": append(store, "s1", "assistant", "", T0 + 1),
        "tool": append(store, "s1", "tool", tool_body, T0 + 2, tool_name="shell"),
        "hidden": append(store, "s1", "user", "hidden scaffold", T0 + 3, display_kind="hidden"),
        "json": append(store, "s1", "user", [{"type": "text", "text": "桂林 structured"}], T0 + 4),
    }
    store.search.feed_now()
    flags = dict(pj(store, "SELECT docid, flags FROM search_doc"))
    assert flags == {rows["plain"]: search_docs.F_TRI, rows["empty"]: search_docs.F_TRI, rows["tool"]: search_docs.F_TOOL,
                     rows["hidden"]: search_docs.F_HIDDEN | search_docs.F_TRI, rows["json"]: search_docs.F_TRI}
    # Empty documents are indexed (document counts and BM25 IDF as legacy's).
    assert {r[0] for r in pj(store, "SELECT id FROM search_msg_docsize")} == set(rows.values())
    with store.holder().read() as conn:
        docs = search_docs.read_docs(conn, rows.values())
    assert docs[rows["tool"]].words_content == tool_body[:8192]
    assert docs[rows["tool"]].content == tool_body
    assert docs[rows["json"]].content == search_docs.JSON_SENTINEL + json.dumps(
        [{"type": "text", "text": "桂林 structured"}])
    # The word document of a tool row is the 8,192-character prefix; the tool role route reads the whole body.
    assert ids(store, "deepneedle") == []
    assert ids(store, "deepneedle", role_filter=["tool"]) == [rows["tool"]]
    # Structured content is searched as its stored JSON (CJK by its escape), never by substring.
    assert ids(store, "structured") == [rows["json"]]
    assert ids(store, "structured", role_filter=["tool", "user"]) == []
    assert ids(store, "hidden") == []


@pytest.mark.parametrize("excluded", ["cron", "subagent", "delegation"])
def test_trigram_excludes_cron_subagent_and_delegation_children_from_state_alone(store, excluded):
    session(store, "parent")
    if excluded == "delegation":
        session(store, "other", delegate_child_of="parent")
    else:
        session(store, "other", excluded)
    kept = append(store, "parent", "user", "concatenated parent text", T0)
    skipped = append(store, "other", "user", "concatenated other text", T0 + 1)
    tool = append(store, "parent", "tool", "concatenated tool text", T0 + 2)
    store.search.feed_now()
    trigram = {r[0] for r in pj(store, "SELECT id FROM search_trigram_docsize")}
    assert trigram == {kept}
    flags = dict(pj(store, "SELECT docid, flags FROM search_doc"))
    assert flags[kept] & search_docs.F_TRI and not flags[skipped] & search_docs.F_TRI and not flags[tool] & search_docs.F_TRI
    assert ids(store, "cat") == [kept]                          # the substring retry reads the trigram index only
    assert set(ids(store, "concatenated")) == {kept, skipped, tool}


def test_a_content_edit_reindexes_its_target_and_keeps_averages_exact(store):
    session(store, "s1")
    row = append(store, "s1", "user", "uniqueapple brown fox", T0)
    other = append(store, "s1", "user", "uniqueapple sibling", T0 + 1)
    store.search.feed_now()
    assert set(ids(store, "uniqueapple")) == {row, other}
    assert store.messages.set_user_message_content(SessionId("s1"), row, "uniquebanana")
    assert set(ids(store, "uniqueapple")) == {row, other}       # not fed yet: the index answers as it stands
    store.search.feed_now()
    assert ids(store, "uniqueapple") == [other]
    assert ids(store, "uniquebanana") == [row]
    assert pj(store, "SELECT avg_debt FROM search_state") == [("{}",)]
    assert_averages_exact(store)
    store.messages.deactivate_message(SessionId("s1"), row)
    store.search.feed_now()
    assert ids(store, "uniquebanana") == [] and ids(store, "uniquebanana", include_inactive=True) == [row]


def test_a_cas_conflict_writes_nothing(store):
    session(store, "s1")
    append(store, "s1", "user", "casneedle", T0)
    holder = store.holder()
    with holder.read(snapshot=True) as rd:
        docs, own, targets = search_feeder._collect(rd, 0, 10)
    store.search.feed_now()                                     # another runner moved the cursor meanwhile
    before = pj(store, "SELECT COUNT(*) FROM search_doc")
    assert holder.write(lambda conn: search_feeder._write(conn, 0, 10, docs, own, targets), file="projections") is None
    assert pj(store, "SELECT COUNT(*) FROM search_doc") == before


def test_feeder_batches_move_the_cursor_by_the_batch(store):
    session(store, "s1")
    rows = [append(store, "s1", "user", f"batchterm {i}", T0 + i) for i in range(5)]
    holder = store.holder()
    lo = cursor(store)
    assert search_feeder.feed_batch(holder, batch=2) == 2
    assert cursor(store) == lo + 2
    search_feeder.feed_now(holder, batch=2)
    assert set(ids(store, "batchterm")) == set(rows)


# ------------------------------------------------------------------ the purge

def test_drain_purge_removes_postings_and_metadata_in_one_transaction_and_applies_the_debt(store):
    session(store, "s1")
    rows = [append(store, "s1", "user", f"purgeterm word{i} 漓江水 row", T0 + i) for i in range(4)]
    store.search.feed_now()
    delete_entries(store, rows[0], rows[1])
    queue(store, rows[0], rows[1])
    assert search_purge.pending(store.holder()) == 2
    assert search_purge.drain_purge(store.holder()) == 2
    assert {r[0] for r in pj(store, "SELECT docid FROM search_doc")} == {rows[2], rows[3]}
    assert {r[0] for r in pj(store, "SELECT id FROM search_msg_docsize")} == {rows[2], rows[3]}
    assert {r[0] for r in pj(store, "SELECT id FROM search_trigram_docsize")} == {rows[2], rows[3]}
    assert pj(store, "SELECT COUNT(*) FROM search_purge") == [(0,)]
    assert pj(store, "SELECT avg_debt FROM search_state") == [("{}",)]
    assert_averages_exact(store)
    assert search_purge.pending(store.holder()) == 0
    assert set(ids(store, "purgeterm")) == {rows[2], rows[3]}


def test_drain_purge_retains_docids_above_the_cursor_until_the_feeder_passes_them(store):
    session(store, "s1")
    fed = append(store, "s1", "user", "retainterm fed", T0)
    store.search.feed_now()
    unfed = append(store, "s1", "user", "retainterm unfed", T0 + 1)
    # The delete commits after a feeder batch read the entry; its docid is queued before that batch commits.
    holder = store.holder()
    lo = cursor(store)
    with holder.read(snapshot=True) as rd:
        top = rd.execute(search_feeder._TOP).fetchone()[0]
        docs, own, targets = search_feeder._collect(rd, lo, top)
    delete_entries(store, unfed)
    queue(store, unfed)
    assert search_purge.drain_purge(holder) == 0                 # above the cursor: kept queued
    assert pj(store, "SELECT docid FROM search_purge") == [(unfed,)]
    holder.write(lambda conn: search_feeder._write(conn, lo, top, docs, own, targets), file="projections")
    assert unfed in {r[0] for r in pj(store, "SELECT docid FROM search_doc")}   # the late batch wrote it
    assert search_purge.drain_purge(holder) == 1                 # now at or below the cursor: drained, nothing orphaned
    assert {r[0] for r in pj(store, "SELECT docid FROM search_doc")} == {fed}
    assert {r[0] for r in pj(store, "SELECT id FROM search_msg_docsize")} == {fed}
    assert_averages_exact(store)


def test_a_restart_between_the_two_purge_transactions_keeps_the_debt_until_applied(store, monkeypatch):
    session(store, "s1")
    rows = [append(store, "s1", "user", f"restartterm {i}", T0 + i) for i in range(3)]
    store.search.feed_now()
    delete_entries(store, rows[0])
    queue(store, rows[0])

    def crash(_holder: Any) -> bool:
        raise RuntimeError("process died between the purge commit and the averages transaction")
    monkeypatch.setattr(search_purge, "apply_debt", crash)
    with pytest.raises(RuntimeError):
        search_purge.drain_purge(store.holder())
    monkeypatch.undo()
    assert pj(store, "SELECT docid FROM search_doc WHERE docid = ?", (rows[0],)) == []
    assert json.loads(pj(store, "SELECT avg_debt FROM search_state")[0][0])["search_msg"][0] == 1
    assert averages(store, "search_msg") != recomputed(store, "search_msg", 3)
    assert search_purge.pending(store.holder()) == 1             # an unapplied debt is pending work
    assert search_purge.drain_purge(store.holder()) == 0         # nothing queued; the leftover debt is applied
    assert pj(store, "SELECT avg_debt FROM search_state") == [("{}",)]
    assert_averages_exact(store)


def test_the_feeder_moves_past_deleted_unfed_entries_so_the_purge_drains_them(store):
    session(store, "s1")
    kept = append(store, "s1", "user", "gapterm kept", T0)
    store.search.feed_now()
    gone = [append(store, "s1", "user", f"gapterm gone {i}", T0 + 1 + i) for i in range(2)]
    delete_entries(store, *gone)
    queue(store, *gone)
    assert search_purge.drain_purge(store.holder()) == 0         # above the cursor
    assert store.search.feed_now() == max(gone) - kept           # the cursor moved to the AUTOINCREMENT mark
    assert search_purge.drain_purge(store.holder()) == 2
    assert ids(store, "gapterm") == [kept]


def test_an_edit_target_queued_for_purge_is_not_reindexed(store):
    session(store, "s1")
    row = append(store, "s1", "user", "reviveterm original", T0)
    store.search.feed_now()
    store.messages.set_user_message_content(SessionId("s1"), row, "reviveterm edited")
    queue(store, row)                                            # deleted meanwhile; the purge has not drained it yet
    store.search.feed_now()
    assert search_purge.drain_purge(store.holder()) == 1
    assert pj(store, "SELECT COUNT(*) FROM search_doc") == [(0,)]
    assert_averages_exact(store)


# ------------------------------------------------------------------ merge, rebuild, status

def test_merge_and_rebuild_keep_every_answer_and_the_deferred_status(store):
    session(store, "s1")
    rows = [append(store, "s1", "user", text, T0 + i) for i, text in enumerate(
        ("the quick fox", "concatenate it", "漓江水很清", "deploy now"))]
    store.search.feed_now()
    store.messages.set_user_message_content(SessionId("s1"), rows[3], "deploy later")
    store.search.feed_now()
    queries = ("quick", "cat", "漓江水", "later", "now")
    before = {q: ids(store, q) for q in queries}
    search_feeder.merge(store.holder())
    assert {q: ids(store, q) for q in queries} == before
    store.holder().write(lambda c: c.execute(
        "UPDATE projection_state SET deferred_total = 10, deferred_indexed = 4"), file="projections")
    assert store.search.rebuild_search_index() == 2
    assert {q: ids(store, q) for q in queries} == before
    assert before["now"] == [] and before["later"] == [rows[3]]
    assert_averages_exact(store)
    assert store.search.search_index_rebuild_status() == SearchIndexRebuildStatus(total=10, indexed=4)
    assert pj(store, "SELECT job_holder, job_expires_at FROM projection_state") == [(None, None)]   # lease released


def lease(store: Any, owner: Any, expires_at: Any) -> None:
    store.holder().write(lambda c: c.execute("UPDATE projection_state SET job_holder = ?, job_expires_at = ?",
                                             (owner, expires_at)), file="projections")


def test_rebuild_waits_for_the_job_lease_and_refeeds_in_batches(store):
    session(store, "s1")
    rows = [append(store, "s1", "user", f"leaseterm {i}", T0 + i) for i in range(5)]
    lease(store, "runner-elsewhere", time.time() + 600)
    assert search_feeder.rebuild(store.holder(), wait_s=0.2) == 0          # another runner holds the lease
    assert ids(store, "leaseterm") == [] and cursor(store) == 0           # nothing reset, nothing fed
    lease(store, "runner-elsewhere", time.time() - 1)                       # its lease expired
    assert search_feeder.rebuild(store.holder(), batch=2) == 2
    assert set(ids(store, "leaseterm")) == set(rows)
    assert pj(store, "SELECT job_holder FROM projection_state") == [(None,)]
    assert_averages_exact(store)


def test_retry_deferred_recovery_finishes_a_marked_rebuild_once(store):
    session(store, "s1")
    row = append(store, "s1", "user", "deferredterm", T0)
    assert store.search.retry_deferred_search_recovery() is False         # nothing deferred
    store.holder().write(lambda c: c.execute(
        "UPDATE projection_state SET deferred_total = 10, deferred_indexed = 4"), file="projections")
    lease(store, "runner-elsewhere", time.time() + 600)
    assert store.search.retry_deferred_search_recovery() is False         # admission denied: no wait, no change
    assert store.search.search_index_rebuild_status() == SearchIndexRebuildStatus(total=10, indexed=4)
    lease(store, None, None)
    assert store.search.retry_deferred_search_recovery() is True
    assert store.search.search_index_rebuild_status() is None
    assert ids(store, "deferredterm") == [row]
    assert store.search.retry_deferred_search_recovery() is False


def test_rebuild_status_reads_projection_state_only(store):
    assert store.search.search_index_rebuild_status() is None
    for total, indexed in ((10, -5), (3, 1)):
        store.holder().write(lambda c: c.execute("UPDATE projection_state SET deferred_total = ?, deferred_indexed = ?",
                                                 (total, indexed)), file="projections")
        status = store.search.search_index_rebuild_status()
        assert (status.total, status.indexed) == (total, indexed)
    store.holder().write(lambda c: c.execute("UPDATE projection_state SET deferred_total = 0"), file="projections")
    assert store.search.search_index_rebuild_status() is None
    assert cursor(store) == 0


def test_a_read_only_store_searches_and_never_writes(store, tmp_path):
    session(store, "s1")
    row = append(store, "s1", "user", "readonlyneedle", T0)
    store.search.feed_now()
    scope = store.scope
    ro = SQLiteV2Backend({scope.hermes_home_key: store.store_path}, read_only=True)
    try:
        handle = ro.open(scope)
        assert [int(h.message_id) for h in handle.search.search_messages("readonlyneedle")] == [row]
        assert handle.search.feed_now() == 0 and handle.search.rebuild_search_index() == 0
    finally:
        ro.close()


def test_the_contentless_detail_guard_covers_the_scratch_tables():
    for name in ("words", "trigram"):
        assert guard_fts_ddl(sql_registry.get(f"search.snip.{name}.create").sql)
    with pytest.raises(FtsDetailError):
        guard_fts_ddl("CREATE VIRTUAL TABLE x USING fts5(a, content='', contentless_delete=1, detail=column)")


# ------------------------------------------------------------------ query preparation and routes

@pytest.mark.parametrize("query, sanitized", [
    ("chat-send", '"chat-send"'), ("TODO: fix", "TODO  fix"), ("NOT quick", "quick"), ("quick OR", "quick"),
    ("**qui*", "qui*"), ('"quick bro"*', '"quick bro"*'), ("quick%", "quick"), ("广西%", "广西%"),
])
def test_sanitize_is_legacy_s(query, sanitized):
    assert search_query.sanitize(query) == sanitized


def test_any_term_query_is_pure(store):
    assert store.search.any_term_query('"docker networking" tls') == '"docker networking" OR tls'
    assert store.search.any_term_query("quick OR fox") is None and store.search.any_term_query("one") is None


def test_visibility_session_scope_and_superseded_originals(store):
    session(store, "own")
    session(store, "near")
    live = append(store, "own", "user", "scopeterm live", T0)
    rewound = append(store, "own", "user", "scopeterm rewound", T0 + 1)
    archived = append(store, "own", "user", "scopeterm archived", T0 + 2)
    original = append(store, "own", "tool", "scopeterm full body", T0 + 3, message_uid="u-tail")
    append(store, "own", "tool", "scopeterm demoted stub", T0 + 4, message_uid="u-tail")
    near = append(store, "near", "user", "scopeterm near", T0 + 5)

    def cover(conn: Any, entry: int, kind: str) -> None:
        sid, seq = conn.execute("SELECT session_id, seq FROM messages WHERE id = ?", (entry,)).fetchone()
        (nxt,) = conn.execute("SELECT MAX(seq) + 1 FROM messages WHERE session_id = ?", (sid,)).fetchone()
        if kind == "rewind":
            conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                         "VALUES (?, ?, 'edit', ?, ?, ?, 'deactivate')", (sid, nxt, time.time(), seq, seq))
        else:
            conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
                         "VALUES (?, ?, 'prune', ?, ?, ?)", (sid, nxt, time.time(), seq, seq))
    store.holder().write(lambda c: (cover(c, rewound, "rewind"), cover(c, archived, "prune"),
                                    cover(c, original, "rewind")))
    store.search.feed_now()
    assert set(ids(store, "scopeterm")) == {live, archived, near, original + 1}
    assert set(ids(store, "scopeterm", include_inactive=True)) == {live, rewound, archived, original, original + 1, near}
    assert ids(store, "scopeterm", session_ids=["near"]) == [near] and ids(store, "scopeterm", session_ids=[]) == []
    assert set(ids(store, "scopeterm", compacted_in_session="own")) == {archived, original}
    assert store.messages.message_storage_state(original).superseded
    assert store.messages.message_storage_state(archived).visibility is RowVisibility.COMPACTION_ARCHIVED


def test_substring_routes_answer_from_indexed_shown_documents(store):
    session(store, "s1")
    tool = append(store, "s1", "tool", "unfedprobe 東京 body", T0, tool_name="shell")
    assert ids(store, "unfedprobe", role_filter=["tool"]) == [] and ids(store, "東京") == []   # not indexed yet
    store.search.feed_now()
    assert ids(store, "unfedprobe", role_filter=["tool"]) == [tool] and ids(store, "東京") == [tool]
    assert store.messages.set_latest_matching_message_display_kind(
        SessionId("s1"), role="tool", content="unfedprobe 東京 body", display_kind="hidden")
    store.search.feed_now()
    assert ids(store, "unfedprobe") == []
    assert ids(store, "unfedprobe", role_filter=["tool"]) == [] and ids(store, "東京") == []


def test_substring_routes_read_spilled_tool_call_json_whole(store):
    session(store, "s1")
    call = {"id": "c1", "type": "function", "function": {"name": "run", "arguments": "a" * 80_000 + " endmarker 深核"}}
    row = append(store, "s1", "assistant", "calling", T0, tool_calls=(call,))
    store.search.feed_now()
    assert pj(store, "SELECT 1 FROM search_doc WHERE docid = ?", (row,)) == [(1,)]
    assert ids(store, "endmarker", role_filter=["tool", "assistant"]) == [row]
    assert ids(store, "深核") == [row]


def test_role_filter_reads_the_public_role(store):
    session(store, "s1")
    row = append(store, "s1", "developer", "devprobe text", T0)
    store.search.feed_now()
    (hit,) = store.search.search_messages("devprobe")
    assert hit.role == "developer"
    assert ids(store, "devprobe", role_filter=["developer"]) == [row]
    assert ids(store, "devprobe", role_filter=["system"]) == []
    assert ids(store, "devprobe", role_filter=["tool", "developer"]) == [row]


def test_a_rewound_copy_never_supersedes_a_rewound_original(store):
    session(store, "own")
    original = append(store, "own", "tool", "twinterm first body", T0, message_uid="u-twin")
    copy = append(store, "own", "tool", "twinterm second body", T0 + 1, message_uid="u-twin")
    store.messages.deactivate_message(SessionId("own"), original)
    store.messages.deactivate_message(SessionId("own"), copy)
    store.search.feed_now()
    assert ids(store, "twinterm", role_filter=["tool"], compacted_in_session="own") == []
    assert set(ids(store, "twinterm", include_inactive=True)) == {original, copy}


def test_hits_carry_fields_snippets_and_context(store):
    store.sessions.create(NewSession(SessionId("lex"), "telegram", model="lex-model"))
    rows = [append(store, "lex", "user", "ctxterm alpha lead", T0),
            append(store, "lex", "tool", "toolbody quick result", T0 + 1, tool_name="web_search"),
            append(store, "lex", "user", "closing words", T0 + 2)]
    store.search.feed_now()
    (hit,) = store.search.search_messages("toolbody")
    assert (int(hit.message_id), hit.session_id, hit.role, hit.timestamp, hit.tool_name) == (
        rows[1], "lex", "tool", T0 + 1, "web_search")
    assert (hit.source, hit.model, isinstance(hit.session_started, float)) == ("telegram", "lex-model", True)
    assert hit.snippet == ">>>toolbody<<< quick result"
    assert [(c.role, c.content) for c in hit.context] == [
        ("user", "ctxterm alpha lead"), ("tool", "toolbody quick result"), ("user", "closing words")]
    (bare,) = store.search.search_messages("toolbody", fields=["id"])
    assert int(bare.message_id) == rows[1] and bare.snippet is None and bare.context == ()
    assert [int(h.message_id) for h in store.search.search_messages("quick", sort=SearchSort.NEWEST)] == [rows[1]]


# ------------------------------------------------------------------ relevance pages off the best-ranked candidates

class _Walks(dict):
    """``search_query._MATCH`` recording which full ranked walks a search ran."""

    def __init__(self, inner: dict) -> None:
        super().__init__(inner)
        self.used: list[tuple[str, str, bool]] = []

    def __getitem__(self, key: tuple[str, str, bool]) -> Any:
        self.used.append(key)
        return super().__getitem__(key)


def _ranked_corpus(store: Any) -> None:
    """Rank ties (identical rows), distinct ranks (repeated terms), tool rows, a hidden row, a cron session."""
    for sid, source in (("rk-a", "cli"), ("rk-b", "telegram"), ("rk-c", "cron")):
        session(store, sid, source)
        for n in range(12):
            role = ("user", "assistant", "tool")[n % 3]
            body = "rankterm " * (1 + n % 4) + ("filler " * (n % 5))
            append(store, sid, role, body.strip(), T0 + n, **({"tool_name": "terminal"} if role == "tool" else {}))
    hidden = append(store, "rk-a", "user", "rankterm hidden", T0 + 50, display_kind="hidden")
    assert hidden
    store.search.feed_now()


_RANKED_SHAPES: list[dict[str, Any]] = [
    {}, {"role_filter": ["user", "assistant"]}, {"exclude_sources": ["cli", "telegram"]}, {"include_inactive": True},
    {"role_filter": ["user"]}, {"source_filter": ["cron"]}, {"session_ids": ["rk-b"]}]
_RANKED_PAGES = ((5, 0), (5, 3), (20, 0), (1, 11), (40, 0), (-1, 0), (0, 0))


@pytest.mark.parametrize("bounds", [(2000, 20000, 8), (3, 50, 1)], ids=["default", "tight"])
def test_a_relevance_page_off_the_best_ranked_candidates_is_the_full_walk_s_page(store, monkeypatch, bounds):
    _ranked_corpus(store)
    for name, value in zip(("_TOPK_FLOOR", "_TOPK_ROLES", "_TOPK_PER_ROW"), bounds):
        monkeypatch.setattr(search_query, name, value)
    full = dict(search_query._MATCH)
    walks = _Walks(full)
    monkeypatch.setattr(search_query, "_MATCH", walks)
    walk = full[("search_msg", "relevance", True)]             # the session-joined form binds every filter
    answered_by_walk = 0
    with store.holder().read(snapshot=True) as conn:
        ranked = [int(r[0]) for r in conn.execute(walk, {"q": "rankterm", **search_query.Filters(
            limit=-1, include_inactive=True).params()})]
        for shape in _RANKED_SHAPES:
            passing = {int(r[0]) for r in conn.execute(walk, {"q": "rankterm", **search_query.Filters(
                limit=-1, **shape).params()})}
            for limit, offset in _RANKED_PAGES:
                filters = search_query.Filters(limit=limit, offset=offset, **shape)
                expected = [int(r[0]) for r in conn.execute(walk, {"q": "rankterm", **filters.params()})]
                walks.used.clear()
                assert [i for i, _ts in search_query._match(conn, "words", "rankterm", "relevance", filters)] == expected, (
                    shape, limit, offset)
                k = search_query._topk(filters)
                assert bool(walks.used) == (k is None)               # a narrowing filter takes the walk statement
                if k is not None:
                    candidates = [i for i in ranked[:k] if i in passing][offset:offset + limit]
                    answered_by_walk += len(candidates) < len(expected) <= limit
    # 37 matches: the default bounds hold all of them; under tight bounds the in-statement walk answers short pages.
    assert (answered_by_walk > 0) == (bounds == (3, 50, 1))


def test_a_word_page_runs_one_match_statement_whether_or_not_its_candidates_answer(store, monkeypatch):
    monkeypatch.setattr(search_query, "_TOPK_FLOOR", 3)
    monkeypatch.setattr(search_query, "_TOPK_PER_ROW", 1)
    session(store, "keep")
    hit = append(store, "keep", "user", "alpha only here", T0)
    session(store, "cron-noise", "cron")
    store.search.feed_now()
    store.search.search_messages("alpha")                                # warm: the reader creates its scratch table
    windows = []
    for count in (2, 40):                                  # fewer, then more excluded matches than the bound
        while len(pj(store, "SELECT docid FROM search_doc")) < count + 1:
            append(store, "cron-noise", "user", "alpha beta noise", T0 + 1)
            store.search.feed_now()
        with measuring(store) as window:
            assert ids(store, "alpha beta", exclude_sources=["cron"]) == [hit]   # the relaxed OR retry finds it
        windows.append(window)
    assert_within(windows[1], SEARCH_PAGE_BUDGET + 2, "search with a filtered-out best-ranked set")
    assert_independent_of_n(*windows, "search with a filtered-out best-ranked set")


@pytest.mark.parametrize("paging", [{"limit": 2**63 - 1}, {"offset": 2**63 - 1}, {"limit": 2501}])
def test_a_page_past_the_largest_bound_reads_the_walk(store, paging):
    session(store, "deep")
    row = append(store, "deep", "user", "deepterm body", T0)
    store.search.feed_now()
    assert search_query._topk(search_query.Filters(**paging)) is None
    assert ids(store, "deepterm", **paging) == ([] if "offset" in paging else [row])


def test_relevance_ties_keep_the_full_walk_s_order_and_a_miss_runs_one_match(store, monkeypatch):
    session(store, "ties")
    rows = [append(store, "ties", "user", "tieterm same body", T0 + n) for n in range(30)]
    store.search.feed_now()
    walks = _Walks(search_query._MATCH)
    monkeypatch.setattr(search_query, "_MATCH", walks)
    assert ids(store, "tieterm", limit=10, offset=5) == rows[5:15]           # equal ranks: docid order
    assert ids(store, "tieterm", limit=10, sort=SearchSort.NEWEST) == rows[::-1][:10]
    assert walks.used == [("search_msg", "newest", False)]           # no source or start filter: the plain form
    walks.used.clear()
    with measuring(store) as window:
        assert ids(store, "zzmissterm") == []
    # The word miss is the top-k statement alone (no full walk); the trigram retry is its own route's walk.
    assert walks.used == [("search_trigram", "relevance", False)] and window.count == 2, window.listing()


@pytest.mark.parametrize("filters, k", [
    (search_query.Filters(), 2000), (search_query.Filters(limit=300, offset=10), 2480),
    (search_query.Filters(role_filter=["user", "assistant"]), 20000),
    (search_query.Filters(role_filter=["system", "user", "assistant"]), 20000),
    (search_query.Filters(exclude_sources=["cron"], include_inactive=True), 2000),
    (search_query.Filters(role_filter=["user"]), None), (search_query.Filters(role_filter=["system"]), None),
    (search_query.Filters(session_ids=["s"]), None), (search_query.Filters(session_ids=[]), None),
    (search_query.Filters(source_filter=["cli"]), None), (search_query.Filters(after_ts=1), None),
    (search_query.Filters(before_ts=1), None), (search_query.Filters(compacted_in_session="s"), None),
    (search_query.Filters(limit=2500), 20000), (search_query.Filters(limit=2490, offset=11), None),
    (search_query.Filters(limit=-1), None), (search_query.Filters(limit=0), None)])
def test_only_unnarrowed_bounded_pages_read_the_best_ranked_candidates(filters, k):
    assert search_query._topk(filters) == k


# ------------------------------------------------------------------ G1: statement budgets

def _corpus(store: Any, sessions: int, *, start: int = 0) -> None:
    for n in range(start, sessions):
        session(store, f"g1-{n}")
        append(store, f"g1-{n}", "user", f"budgetterm row {n}", T0 + n)
        append(store, f"g1-{n}", "assistant", f"budgetterm reply {n}", T0 + n + 0.5)
    store.search.feed_now()


# match + neighbours + one docs read + scratch put/get (the page's rows are rolled back once read): the reader's
# scratch table is created once, by its first snippet page (each case warms its reader first).
SEARCH_PAGE_BUDGET = 6


@pytest.mark.parametrize("query, kwargs", [("budgetterm", {}), ("budgetterm", {"sort": SearchSort.NEWEST}),
                                           ("budgetterm", {"role_filter": ["tool", "user"]}), ("udgette", {})])
def test_a_search_page_runs_a_constant_number_of_statements(store, query, kwargs):
    _corpus(store, 5)
    store.search.search_messages(query, limit=20, **kwargs)              # warm: the reader creates its scratch table
    with measuring(store) as small:
        assert store.search.search_messages(query, limit=20, **kwargs)
    _corpus(store, 50, start=5)
    with measuring(store) as large:
        assert store.search.search_messages(query, limit=20, **kwargs)
    assert_within(large, SEARCH_PAGE_BUDGET + 2, f"search {query!r} {kwargs}")   # +2: a retry route's extra match
    assert_independent_of_n(small, large, f"search {query!r} {kwargs}")


def test_a_feeder_batch_runs_a_constant_number_of_statements(store):
    for n in range(2):
        session(store, f"f-{n}")
    holder = store.holder()
    windows = []
    for count in (5, 50):
        for i in range(count):
            append(store, f"f-{i % 2}", "user", f"feedterm {i}", T0 + i)
        store.messages.set_user_message_content(SessionId("f-0"), append(store, "f-0", "user", "x", T0), "y")
        with measuring(store) as window:
            assert search_feeder.feed_batch(holder) > 0
        windows.append(window)
    assert_independent_of_n(*windows, "feeder batch")


def test_a_purge_drain_runs_a_constant_number_of_statements(store):
    session(store, "p")
    windows = []
    for count in (5, 50):
        rows = [append(store, "p", "user", f"drainterm {i}", T0 + i) for i in range(count)]
        store.search.feed_now()
        delete_entries(store, *rows)
        queue(store, *rows)
        with measuring(store) as window:
            assert search_purge.drain_purge(store.holder()) == count
        windows.append(window)
    assert_independent_of_n(*windows, "purge drain")


# ------------------------------------------------------------------ G2: registration and plans

def test_every_statement_this_task_runs_is_registered_and_planned():
    names = {s.name for s in sql_registry.all_statements() if s.module in OWN_MODULES}
    assert {"search.docs.read", "search.feed.range", "search.feed.cas", "search.purge.batch", "search.purge.done",
            "search.match.words.relevance", "search.match.trigram.oldest", "search.substring",
            "search.context.neighbours", "search.snip.words.get", "search.rebuild_status"} <= names
    for name in names:
        statement = sql_registry.get(name)
        if statement.expect is not None:
            assert statement.reason, name
    assert not getattr(search_repo, "__stub__", False)
    for module in (search_docs, search_feeder, search_purge, search_query):
        assert not getattr(module, "__stub__", False)


OWN_STATEMENTS = sorted(s.name for s in sql_registry.all_statements() if s.module in OWN_MODULES)


@pytest.mark.parametrize("name", [n for n in OWN_STATEMENTS if g2.query_of(sql_registry.get(n).sql) is not None])
def test_this_task_s_statements_pass_the_plan_gate_in_all_four_states(name, planners):
    _plan_gate(name, planners)


@pytest.mark.parametrize("name", [n for n in OWN_STATEMENTS if g2.is_write(g2.query_of(sql_registry.get(n).sql) or "")])
def test_this_task_s_writes_fire_no_scanning_program_under_the_cli(name, planners, cli_stores):
    _cli_gate(name, planners, cli_stores)
