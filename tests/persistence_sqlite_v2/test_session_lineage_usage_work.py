"""Regression tests for the sqlite-v2 session, lineage, usage and rollup verbs.

Each test pins one finding of ``evidence/FINDINGS-TABLE.md`` by the work the verb no longer does: the statements it
runs (by registered name), the transactions it opens, the Python it no longer runs, or the growth it no longer has.
Each fails on the base tree (``sqlite-v2/perf-r3-measure``) and passes on the fix.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from typing import Any

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import (
    NewSession, SessionCountQuery, SessionLineageKind, SessionQuery, SessionRecord, SessionWindow,
)
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.conversation import _session_graph, _session_listing, _session_rows
from persistence.sqlite_v2.conversation._session_rows import LazySessionRecord
from persistence.sqlite_v2.projections import rollup
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, measuring, store


def _names(window: Any) -> list[str]:
    by_sql = {st.sql: st.name for st in sql_registry.all_statements()}
    return [by_sql.get(sql, "<unregistered>") for sql, _many in window.statements]


def _began(window: Any) -> bool:
    """Whether the measured block opened a transaction (a snapshot BEGIN or a write's BEGIN IMMEDIATE)."""
    return any(sql.lstrip().upper().startswith("BEGIN") for sql in window.traced)


def _raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    with store.holder().read() as conn:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]


def _write(store: Any, fn: Any) -> Any:
    return store.holder().write(fn)


def _seed(store: Any, sid: str, n: int, *, source: str = "cli", **fields: Any) -> SessionId:
    store.sessions.create(NewSession(SessionId(sid), source, **fields))
    rows = [NewMessage("user" if k % 2 == 0 else "assistant", f"m{k}") for k in range(n)]
    for start in range(0, n, 200):
        store.messages.append_batch(SessionId(sid), rows[start:start + 200])
    return SessionId(sid)


def _delta(k: int, *, cache: int = 0) -> UsageDelta:
    return UsageDelta(tokens=TokenCounts(input_tokens=100 + k, output_tokens=10, cache_read_tokens=cache),
                      api_call_count=1, estimated_cost_usd=0.01, source="cli")


# ------------------------------------------------------------------ V2C-F08, V2C-F07, V2C-F25: the record itself


def test_record_hashes_and_decodes_only_on_first_access_and_eager_fields_have_no_hook(store: Any):
    """V2C-F08 (Option B), V2C-F07, V2C-F25: a record from ``sessions.get`` holds its prompt and tools hashes, its
    decoded tools pin, config (with its markers) and origin unset until first read, computes each from its own row then,
    and reads every other field as a plain slot (no ``__getattribute__`` hook, no per-field descriptor)."""
    s = store.sessions
    s.create(NewSession(SessionId("parent"), "cli"))
    s.create(NewSession(SessionId("d"), "cli", system_prompt="the prompt", model_config={"k": 2},
                        origin={"platform": "cli"}, parent_session_id=SessionId("parent"),
                        lineage_kind=SessionLineageKind.BRANCH))
    s.update_tool_pin(SessionId("d"), [{"name": "terminal"}])
    record = s.get(SessionId("d"))
    deferred = ("system_prompt_hash", "tool_pin", "model_config", "model_config_corrupt", "lineage_kind",
                "branched_from", "lineage_origin_id", "fork_after_row_id", "origin", "message_count",
                "input_tokens", "rewind_count")
    for name in deferred:
        with pytest.raises(AttributeError):
            SessionRecord.__dict__[name].__get__(record)            # the slot is still unset
    assert type(record).__getattribute__ is object.__getattribute__
    assert "session_id" not in type(record).__dict__ and "system_prompt" not in type(record).__dict__
    assert record.system_prompt_hash == hashlib.sha256(b"the prompt").hexdigest()
    assert record.tool_pin == [{"name": "terminal"}] and json.loads(record.tool_names) == [{"name": "terminal"}]
    assert dict(record.model_config)["k"] == 2 and record.branched_from == "parent"
    assert record.lineage_kind is SessionLineageKind.BRANCH and record.lineage_origin_id == "parent"
    assert record.origin == {"platform": "cli"} and record.model_config_corrupt is False
    for name in ("system_prompt_hash", "tool_pin", "model_config", "origin", "lineage_kind"):
        SessionRecord.__dict__[name].__get__(record)                # now set: read as a plain slot
    plain = SessionRecord(*(getattr(record, f) for f in SessionRecord.__dataclass_fields__))
    assert record == plain and plain == record


def test_a_replaced_or_copied_lazy_record_holds_plain_cells(store: Any):
    import copy
    import dataclasses

    sid = _seed(store, "rp", 4, system_prompt="p")
    record = store.sessions.get(sid)
    moved = dataclasses.replace(record, title="new")
    assert moved.title == "new" and moved.message_count == 4 and moved.system_prompt_hash == record.system_prompt_hash
    for clone in (copy.copy(record), copy.deepcopy(record)):
        assert type(clone) is SessionRecord and clone == record


# ------------------------------------------------------------------ V2C-F03: the lazy groups


def test_message_count_reads_the_counts_alone_without_a_drain_or_the_usage(store: Any):
    """V2C-F03: reading ``message_count`` runs the counts statement only: no usage drain (a write), no usage sums or
    route walks, no edits count; the usage and the revision counts load on their own first access."""
    sid = _seed(store, "g", 6)
    unfolded = store.sessions.get(sid)
    with measuring(store) as walked:                                    # no rollup row yet: the counts walk the log
        assert unfolded.message_count == 6
    assert not {"p3.totals", "sessions.rewinds"} & set(_names(walked)) and _names(walked)[0] == "p3.counts"
    rollup.fold_now(store.holder())
    store.usage.queue_usage(sid, _delta(1))
    assert store.holder().usage_buffer.pending() == 1
    record = store.sessions.get(sid)
    with measuring(store) as counts:
        assert record.message_count == 6 and record.tool_call_count == 0
    assert _names(counts) == ["p3.counts"]
    assert store.holder().usage_buffer.pending() == 1                   # not drained by a count
    with measuring(store) as usage:
        assert record.input_tokens == 101 and record.api_call_count == 1
    assert "p3.totals.usage" in _names(usage) and "p3.totals" not in _names(usage) and store.holder().usage_buffer.pending() == 0
    with measuring(store) as revisions:
        assert (record.rewind_count, record.transcript_revision) == (0, 0)
    assert _names(revisions) == ["sessions.rewinds.all"] and not _began(revisions)


def test_the_lazy_groups_agree_with_the_whole_totals_after_rewinds_and_compaction(store: Any):
    sid = _seed(store, "gw", 10)
    store.messages.compact(sid, [NewMessage("user", "summary"), NewMessage("assistant", "tail")])
    record = store.sessions.get(sid)
    with store.holder().read(snapshot=True) as conn:
        totals = rollup.read_session_totals(conn, str(sid))
    assert (record.message_count, record.tool_call_count) == (totals.message_count, totals.tool_call_count)
    assert record.transcript_revision >= 1


# ------------------------------------------------------------------ V2C-F09: listings read no tools text


def _rows_listed(store: Any, ids: list[str]) -> list[Any]:
    with store.holder().read() as conn:
        return _session_rows.read_rows(conn, ids, listed=True)


def test_a_listing_reads_no_tools_text_until_a_tools_hash_is_read(store: Any):
    """V2C-F09: the listing's row read leaves every tools text out (``sessions.rows.listed``); the first listed record
    whose ``tool_names`` hash is read fetches the listing's tools texts in one statement, once."""
    s = store.sessions
    for n in range(4):
        s.create(NewSession(SessionId(f"l{n}"), "cli", system_prompt=f"prompt {n}"))
        s.update_tool_pin(SessionId(f"l{n}"), [{"name": f"tool-{n}", "schema": "x" * 2000}])
    with measuring(store) as listing:
        rows = s.list_sessions(SessionQuery(), SessionWindow(limit=10))
    names = _names(listing)
    assert "sessions.rows.listed" in names and "sessions.rows" not in names and "sessions.rows.tools" not in names
    with measuring(store) as hashed:
        hashes = {str(e.session.session_id): e.session.tool_names for e in rows}
        again = [e.session.tool_names for e in rows]
    assert _names(hashed) == [] and list(hashes.values()) == again
    groups = LazySessionRecord.__dict__["_lazy_groups"]
    for entry in rows:                                              # resolved: no loader (or text) is kept
        assert "tool_names" not in groups.__get__(entry.session)
    listed = _session_rows.ListedTools(store.holder(), [r for r in _rows_listed(store, list(hashes))])
    listed.of(_rows_listed(store, ["l0"])[0])()
    assert listed._digests and all(d is None or len(d) == 64 for d in listed._digests.values())
    for sid, digest in hashes.items():
        (text,) = _raw(store, "SELECT t.tools_json FROM messages m CROSS JOIN prefixes x ON x.sha256 = m.prefix_sha256 "
                              "CROSS JOIN prefix_tools t ON t.sha256 = x.tools_sha256 "
                              "WHERE m.session_id = ? AND m.kind = 'prefix' ORDER BY m.seq DESC LIMIT 1", (sid,))[0]
        assert digest == hashlib.sha256(text.encode()).hexdigest()
        assert s.get(SessionId(sid)).tool_names == text          # a get still resolves the pin itself


def test_whole_session_revisions_have_no_seq_bound(store: Any):
    """Astra F6: a whole session's rewind and revising entries are counted at any seq the schema allows."""
    sid = _seed(store, "big-seq", 2)
    _write(store, lambda conn: conn.execute(
        "INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) VALUES ('big-seq', ?, 'rewind', 0, 1, 1)",
        (1 << 62,)))
    record = store.sessions.get(sid)
    assert (record.rewind_count, record.transcript_revision) == (1, 1)


# ------------------------------------------------------------------ V2C-F06, V2C-F21, V2C-F22: narrow reads


def test_get_model_config_value_reads_the_config_alone(store: Any):
    """V2C-F06: one narrow statement (the latest prefix's config off ``p1_prefixes_narrow``), not ``p1.get.core``."""
    s = store.sessions
    s.create(NewSession(SessionId("c"), "cli", system_prompt="x" * 5000, model_config={"yolo": True, "n": 1}))
    s.patch_model_config(SessionId("c"), {"n": 2})
    with measuring(store) as window:
        assert s.get_model_config_value(SessionId("c"), "n") == 2
        assert s.get_model_config_value(SessionId("c"), "missing", "dflt") == "dflt"
        assert s.get_model_config_value(SessionId("nope"), "n", 7) == 7
    assert _names(window) == ["sessions.model_config"] * 3


def test_declared_scope_identity_reads_one_narrow_row(store: Any):
    """V2C-F21: no node read (``sessions.nodes``: message tail MAX, wide prefix join), one narrow statement."""
    s = store.sessions
    s.create(NewSession(SessionId("root"), "telegram"))
    s.create(NewSession(SessionId("br"), "cli", parent_session_id=SessionId("root"),
                        lineage_kind=SessionLineageKind.BRANCH))
    s.create(NewSession(SessionId("tool"), "tool", parent_session_id=SessionId("root")))
    with measuring(store) as window:
        found = [s.declared_scope_identity(SessionId(i)) for i in ("root", "br", "tool", "missing")]
    assert [(f.is_fork_child, f.source) for f in found] == [(False, "telegram"), (True, "cli"), (True, "tool"),
                                                            (False, "")]
    assert _names(window) == ["sessions.scope_identity"] * 4


def test_create_reads_its_parents_facets_without_the_texts(store: Any):
    """V2C-F20: inside the create transaction the parent is read for its facets and routing only
    (``sessions.rows.facts``: no prompt or tools text); the child still inherits the workspace and the project."""
    s = store.sessions
    s.create(NewSession(SessionId("pp"), "cli", cwd="/w/p", git_repo_root="/w", system_prompt="z" * 20000))
    s.update_tool_pin(SessionId("pp"), [{"name": "t", "schema": "y" * 20000}])
    with measuring(store) as window:
        s.create(NewSession(SessionId("kid"), "cli", parent_session_id=SessionId("pp"),
                            lineage_kind=SessionLineageKind.BRANCH))
    names = _names(window)
    assert names.count("p1.get.facts") == 2 and names.count("p1.get.core") == 0, names
    kid = s.get(SessionId("kid"))
    assert (kid.cwd, kid.git_repo_root, kid.parent_session_id, kid.system_prompt) == ("/w/p", "/w", "pp", None)


def test_end_reads_no_wide_row_inside_its_write(store: Any):
    """V2C-F22: ``end`` learns the tip flag and the routing by one narrow statement inside its write transaction."""
    s = store.sessions
    s.create(NewSession(SessionId("e"), "telegram", session_key="agent:main:telegram:dm:9", system_prompt="y" * 9000))
    with measuring(store) as window:
        s.end(SessionId("e"), "session_reset")
    assert _names(window) == ["sessions.end.target", "sessions.end", "maintenance.projection_revision.bump",
                              "sessions.peer_boundary"]
    assert s.get(SessionId("e")).end_reason == "session_reset"


# ------------------------------------------------------------------ V2C-F04, V2C-F05: the prompt-cache clock


_OLD_GENERATION = """SELECT COUNT(*) FROM messages m WHERE m.session_id = ?1 AND m.kind IN ('message', 'observation', 'compaction')
  AND EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq WHERE c.session_id = ?1 AND c.kind != 'message'
              AND c.kind IN ('compaction', 'prune') AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)
  AND NOT EXISTS (SELECT 1 FROM messages c INDEXED BY messages_edits_seq WHERE c.session_id = ?1
                  AND c.kind != 'message' AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq
                  AND (c.kind = 'rewind' OR c.edit_op = 'deactivate'))"""


def _cover_log(store: Any, sid: str, entries: int, covers: list[tuple[str, int, int]], *,
               observations: bool = True) -> None:
    """``entries`` message entries (every seventh an observation, with ``observations``), then each cover
    ``(kind, lo, hi)`` appended after them (``deactivate`` an edit)."""
    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, 'uid:1', 'cli', 1)",
                     (sid,))
        conn.executemany("INSERT INTO messages(session_id, seq, kind, role, created_at) VALUES (?, ?, ?, 'user', ?)",
                         [(sid, seq, "observation" if observations and seq % 7 == 0 else "message", float(seq))
                          for seq in range(1, entries + 1)])
        seq = entries
        for kind, lo, hi in covers:
            seq += 1
            if kind == "deactivate":
                conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                             "VALUES (?, ?, 'edit', 0, ?, ?, 'deactivate')", (sid, seq, lo, lo))
            elif kind == "compaction":
                conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at, from_seq, to_seq) "
                             "VALUES (?, ?, 'compaction', 'user', 0, ?, ?)", (sid, seq, lo, hi))
            else:
                conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
                             "VALUES (?, ?, ?, 0, ?, ?)", (sid, seq, kind, lo, hi))
    _write(store, write)


def test_cache_generation_counts_as_the_per_entry_statement_did(store: Any):
    """V2C-F04 parity: the interval form counts exactly the entries a later compaction or prune covers and no later
    rewind or deactivate covers, on random layouts (nested, overlapping, adjacent covers; covers of covers)."""
    rnd = random.Random(36)
    for case in range(60):
        sid = f"gen-{case}"
        entries = rnd.randint(1, 60)
        covers = []
        top = entries
        for _ in range(rnd.randint(0, 8)):
            kind = rnd.choice(("compaction", "prune", "rewind", "deactivate"))
            lo = rnd.randint(1, top)
            hi = rnd.randint(lo, top)
            covers.append((kind, lo, hi))
            top += 1                                                  # a later cover may cover an earlier one
        _cover_log(store, sid, entries, covers)
        with store.holder().read() as conn:
            expected = conn.execute(_OLD_GENERATION, (sid,)).fetchone()[0]
        assert store.usage.prompt_cache_generation(SessionId(sid)) == expected, (case, entries, covers)


def _steps(store: Any, sql: str, sid: str) -> int:
    """SQLite VM steps one run of ``sql`` takes (a progress handler counted every instruction)."""
    count = [0]
    with store.holder().read() as conn:
        raw = conn._conn if hasattr(conn, "_conn") else conn
        raw.set_progress_handler(lambda: count.__setitem__(0, count[0] + 1) or 0, 1)
        try:
            conn.execute(sql, (sid,)).fetchone()
        finally:
            raw.set_progress_handler(None, 0)
    return count[0]


def test_cache_generation_work_tracks_the_covered_entries_not_the_session(store: Any):
    """V2C-F04 (MD6 axis B leak): the same covers over a 200-entry and a 3,000-entry session cost about the same; the
    per-entry form walked every entry with two cover probes each."""
    covers = [("compaction", 1, 40), ("prune", 50, 60), ("rewind", 55, 58), ("deactivate", 10, 10)]
    _cover_log(store, "small", 200, covers, observations=False)
    _cover_log(store, "large", 3000, covers, observations=False)
    statement = sql_registry.get("usage.cache_generation").sql
    small, large = _steps(store, statement, "small"), _steps(store, statement, "large")
    assert store.usage.prompt_cache_generation(SessionId("large")) == 40 + 11 - 4 - 1
    assert large < 1.5 * small, (small, large)


def test_prompt_cache_clock_tests_the_cache_tokens_without_the_whole_totals(store: Any):
    """V2C-F05: the cache-token test reads the two cache sums (``p3.cache_tokens``), never ``p3.totals`` with its
    route-winner and label walks; the answer is unchanged."""
    sid = _seed(store, "clk", 4)
    store.usage.queue_usage(sid, _delta(1))
    assert store.usage.flush_usage()
    with measuring(store) as cold:
        clock = store.usage.prompt_cache_clock(sid)
    assert clock is not None and clock.last_assistant_at is None
    store.usage.queue_usage(sid, _delta(2, cache=500))
    assert store.usage.flush_usage()
    with measuring(store) as warm:
        clock = store.usage.prompt_cache_clock(sid)
    assert clock is not None and clock.last_assistant_at is not None
    for window in (cold, warm):
        assert "p3.totals" not in _names(window) and "p3.cache_tokens" in _names(window)
        assert "p3.usage.full" not in _names(window)
    for name in ("p3.cache_tokens", "p3.cache_tokens.full"):           # Astra F8: the two cache sums alone
        text = sql_registry.get(name).sql
        assert "input_tokens" not in text and "estimated_cost_usd" not in text and "cost_status" not in text
    with store.holder().read(snapshot=True) as conn:
        assert rollup.read_cache_tokens(conn, str(sid)) == rollup.read_session_totals(conn, str(sid)).cache_read_tokens
    rollup.fold_now(store.holder())
    with store.holder().read(snapshot=True) as conn:
        assert rollup.read_cache_tokens(conn, str(sid)) == 500


# ------------------------------------------------------------------ V2C-F11, V2C-F12: store-wide reads


def _legacy_chain(store: Any) -> None:
    """A legacy compression edge: a parent ended by compression with no creating surface, a child that has one."""
    s = store.sessions
    s.create(NewSession(SessionId("lp"), "local"))
    s.end(SessionId("lp"), "compression")
    s.create(NewSession(SessionId("lc"), "telegram", parent_session_id=SessionId("lp")))

    def unset(conn: Any) -> None:
        conn.execute("UPDATE session_origins SET created_source = NULL WHERE session_id = 'lp'")
    _write(store, unset)


def test_stamp_legacy_compression_chains_reads_no_catalog_and_skips_the_writer_when_done(store: Any):
    """V2C-F11 (MD6 axis A leak): the sweep finds its edges on the links table outside the writer lock; the steady
    state (nothing left to stamp) reads one statement and opens no write transaction."""
    for n in range(30):
        _seed(store, f"bulk-{n}", 3)
    _legacy_chain(store)
    with measuring(store) as first:
        assert store.lineage.stamp_legacy_compression_chains() == 1
    assert "sessions.catalog.writer" not in _names(first) and "sessions.catalog" not in _names(first)
    assert _raw(store, "SELECT created_source FROM session_origins WHERE session_id = 'lp'") == [("telegram",)]
    with measuring(store) as steady:
        assert store.lineage.stamp_legacy_compression_chains() == 0
    assert _names(steady) == ["lineage.legacy_edges"]
    assert not any("IMMEDIATE" in sql.upper() for sql in steady.traced)


def test_fold_reads_no_session_catalog(store: Any):
    """V2C-F12: the fold's default-filter count reads narrow rows (``rollup.fold.default_count``), not the session
    catalog; the count still equals ``count_sessions`` with the default query."""
    for n in range(5):
        _seed(store, f"f{n}", 2)
    store.sessions.set_archived(SessionId("f0"), True)
    expected = store.sessions.count_sessions(SessionCountQuery())
    with measuring(store) as window:
        rollup.fold_now(store.holder())
    assert "sessions.catalog" not in _names(window) and "rollup.fold.default_count" in _names(window)
    assert _raw(store, "SELECT session_count FROM pj.rollup_state")[0][0] == expected == 4


# ------------------------------------------------------------------ V2C-F10: node timestamps


def test_a_node_parses_its_start_and_recency_once(store: Any, monkeypatch: Any):
    """V2C-F10: ``Node.started`` and ``Node.last_active`` are sort keys; each parses its stored stamps once."""
    _seed(store, "n", 2)
    with store.holder().read() as conn:
        node = _session_graph.nodes(conn, ["n"])["n"]
    calls = []
    real = _session_graph.stored_instant
    monkeypatch.setattr(_session_graph, "stored_instant", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = (node.started, node.last_active())
    parsed = len(calls)
    for _ in range(5):
        assert (node.started, node.last_active()) == first
    assert len(calls) == parsed and parsed >= 1


# ------------------------------------------------------------------ V2C-F17: one billing walk per usage row


def _usage_walks(sql: str) -> int:
    """How many ``usage_session`` searches the plan of ``sql`` holds, on the canonical schema."""
    from tests.persistence_sqlite_v2.conftest import null_params
    from tests.persistence_sqlite_v2.test_stmt_budgets import _canonical_connections

    for canonical in _canonical_connections():
        try:
            plan = canonical.execute("EXPLAIN QUERY PLAN " + sql, null_params(sql)).fetchall()
        except sqlite3.OperationalError:
            continue
        return sum(1 for row in plan if "USING INDEX usage_session" in row[3])
    raise AssertionError("statement plans on no layout")


def test_the_inherited_route_insert_walks_the_ledger_once_for_provider_and_base_url():
    """V2C-F17: provider and base URL come from one backward walk (``b``); the mode keeps its own walk (it stops at a
    different row). The base tree ran three usage walks per inherited row."""
    assert _usage_walks(sql_registry.get("usage.buffer.flush_inherit").sql) == 2
    assert _usage_walks(sql_registry.get("usage.session.billing").sql) == 4


def test_the_inherited_route_insert_keeps_the_sessions_route(store: Any):
    sid = _seed(store, "route", 2)
    route = BillingRoute(model="m1", billing_provider="prov", billing_base_url="https://x", billing_mode="chat")
    store.usage.queue_usage(sid, UsageDelta(tokens=TokenCounts(input_tokens=5), api_call_count=1, route=route,
                                            source="cli"))
    assert store.usage.flush_usage()
    store.usage.queue_usage(sid, _delta(3))                             # no route: inherits it
    assert store.usage.flush_usage()
    rows = _raw(store, "SELECT billing_provider, billing_base_url, billing_mode FROM usage "
                       "WHERE session_id = 'route' AND entry = 'call' ORDER BY id")
    assert rows[-1] == ("prov", "https://x", "chat")


# ------------------------------------------------------------------ V2C-F18: single-statement reads


def test_single_statement_lineage_reads_open_no_snapshot(store: Any):
    """V2C-F18: ``tip`` of an id compression never ended, ``conversation_root``, ``is_fork_child`` and
    ``last_active`` run one statement with no BEGIN/ROLLBACK around it."""
    _seed(store, "t", 2)
    reads = (lambda: store.lineage.tip(SessionId("t")), lambda: store.lineage.conversation_root(SessionId("t")),
             lambda: store.lineage.is_fork_child(SessionId("t")), lambda: store.sessions.last_active(SessionId("t")))
    for read in reads:
        read()
        with measuring(store) as window:
            read()
        assert window.count == 1 and not _began(window), _names(window)
    assert store.lineage.tip(SessionId("t")) == "t"


def test_tip_still_walks_a_compression_chain(store: Any):
    s = store.sessions
    s.create(NewSession(SessionId("a1"), "cli"))
    s.end(SessionId("a1"), "compression")
    s.create(NewSession(SessionId("a2"), "cli", parent_session_id=SessionId("a1")))
    assert store.lineage.tip(SessionId("a1")) == "a2" and store.lineage.tip(SessionId("a2")) == "a2"


# ------------------------------------------------------------------ V2C-F23: the skill filter in the engine


def test_skill_call_payloads_filter_in_the_statement(store: Any):
    """V2C-F23: the skill payload filter runs in SQL (``insight.skill_calls``), with the Python filter's answer."""
    sid = _seed(store, "sk", 0)
    calls = ({"id": "c1", "type": "function", "function": {"name": "skill_view", "arguments": "{}"}},)
    others = ({"id": "c2", "type": "function", "function": {"name": "terminal", "arguments": "{}"}},)
    store.messages.append_batch(sid, [NewMessage("user", "go"), NewMessage("assistant", "", tool_calls=calls),
                                      NewMessage("assistant", "", tool_calls=others)])
    analytics = store.usage_analytics
    with measuring(store) as window:
        found = analytics.insight_skill_call_payloads(started_since=0.0)
    every = analytics.insight_tool_call_payloads(started_since=0.0)
    expected = [r["tool_calls"] for r in every if "skill_view" in r["tool_calls"] or "skill_manage" in r["tool_calls"]]
    assert [r["tool_calls"] for r in found] == expected and len(found) == 1 and set(found[0]) == {"tool_calls",
                                                                                                    "timestamp"}
    assert _names(window) == ["usage_analytics.insight.skill_calls"]


# ------------------------------------------------------------------ V2C-F27: numbered titles by index ranges


def test_numbered_titles_seek_the_title_index_and_keep_the_folded_match(store: Any):
    """V2C-F27: the numbered-title read takes title-index ranges (one per case spelling of the prefix's head) instead
    of walking every titled row; mixed-case titles still match as the folded LIKE did."""
    s = store.sessions
    for n, title in enumerate(("Foo #2", "foo #3", "FOO #4", "Foobar #9", "zzz", "Bar #1")):
        s.create(NewSession(SessionId(f"t{n}"), "cli"))
        s.set_title(SessionId(f"t{n}"), title)
    assert s.next_title_in_lineage("Foo") == "Foo #5"
    assert s.resolve_by_title("Foo") is not None
    with store.holder().read() as conn:
        assert sorted(t for _i, t, _s in _session_listing.numbered_titles(conn, "foo")) == ["FOO #4", "Foo #2", "foo #3"]
        plan = conn.execute("EXPLAIN QUERY PLAN " + sql_registry.get("sessions.numbered_titles").sql,
                            ("foo #%", json.dumps(_session_listing._case_ranges("foo #")))).fetchall()
    details = " | ".join(row[3] for row in plan)
    assert "sessions_title (title>? AND title<?)" in details


def test_case_ranges_cover_every_spelling_of_the_head():
    ranges = _session_listing._case_ranges("ab #")
    assert sorted(lo for lo, _hi in ranges) == sorted(["AB #", "Ab #", "aB #", "ab #"])
    for lo, hi in ranges:
        assert lo < hi and (lo + "anything") < hi
    assert len(_session_listing._case_ranges("abcdefgh #")) == 16
    top = chr(0x10FFFF)                                             # Astra F7: a head ending in maximum code points
    for lo, hi in _session_listing._case_ranges(top * 2 + "abcd" + top + "e #"):
        assert lo <= lo + top * 3 + "z" < hi
    assert _session_listing._case_ranges(top * 3) is None


def test_numbered_titles_match_titles_with_maximum_code_points(store: Any):
    """Astra F7: a title whose prefix head ends in (or is all) U+10FFFF is still found."""
    top = chr(0x10FFFF)
    s = store.sessions
    for n, base in enumerate((top * 2 + "abcd" + top + "e", top * 2)):
        s.create(NewSession(SessionId(f"u{n}"), "cli"))
        s.set_title(SessionId(f"u{n}"), base + " #2")
        assert s.next_title_in_lineage(base) == base + " #3"


# ------------------------------------------------------------------ backfill_session_owners


def test_backfill_session_owners_takes_no_writer_when_nothing_is_left(store: Any):
    """The steady state probes outside the writer lock and returns."""
    _seed(store, "o", 1)
    store.sessions.backfill_session_owners(stamp="default")
    with measuring(store) as window:
        assert store.sessions.backfill_session_owners(stamp="default") == 0
    assert _names(window) == ["sessions.backfill_owners.probe"]
    assert not any("IMMEDIATE" in sql.upper() for sql in window.traced)

    def clear(conn: Any) -> None:
        conn.execute("UPDATE session_origins SET profile_name = NULL WHERE session_id = 'o'")
    _write(store, clear)
    assert store.sessions.backfill_session_owners(stamp="default") == 1


def test_delete_empty_keeps_a_voice_only_chat(store: Any):
    """A voice-only chat holds no message by design; ``count_empty`` already leaves it out."""
    for name, config in (("voice", {"_voice_chat": True}), ("abandoned", None)):
        store.sessions.create(NewSession(SessionId(name), "desktop", model_config=config))
        store.sessions.end(SessionId(name), "tui_close")
    assert store.sessions.count_empty() == 1
    assert store.sessions.delete_empty(media_root="") == ("abandoned",)
    assert store.sessions.get(SessionId("voice")) is not None


def test_a_voice_only_chat_keeps_its_title_when_another_chat_asks_for_it(store: Any):
    """An ended, empty chat yields its title; a voice-only chat holds no message by design."""
    from persistence.conversation.sessions import TitleConflict, TitleSource

    for name, config in (("voice", {"_voice_chat": True}), ("abandoned", None)):
        store.sessions.create(NewSession(SessionId(name), "desktop", model_config=config))
        store.sessions.set_auto_title(SessionId(name), f"Title of {name}", source=TitleSource.DERIVED)
        store.sessions.end(SessionId(name), "tui_close")
    store.sessions.create(NewSession(SessionId("other"), "desktop"))
    with pytest.raises(TitleConflict):
        store.sessions.set_title(SessionId("other"), "Title of voice")
    assert store.sessions.get_title(SessionId("voice")) == "Title of voice"
    assert store.sessions.set_title(SessionId("other"), "Title of abandoned")


def test_a_turn_holds_one_lease_across_a_chain_of_200_sessions(store: Any):
    """A lease taken on the first session of a chat older releases split is the one its newest session checks: a second
    turn cannot start there, the running one can write, and a delete of the newest session is refused."""
    from persistence.core.errors import HandoffUnsettled, SessionWriteGuarded

    parts = [SessionId(f"part-{n:03}") for n in range(200)]
    for parent, part in zip([None, *parts], parts):
        if parent is not None:
            store.sessions.end(parent, "compression")
        store.sessions.create(NewSession(part, "cli", parent_session_id=parent))
    first, tip, coord = parts[0], parts[-1], store.coordination
    store.messages.append(tip, NewMessage("user", "ask"))
    assert store.lineage.tip(first) == tip
    assert coord.try_acquire_turn_lease(session_id=first, holder="first")
    assert coord.refresh_turn_lease(session_id=tip, holder="first")
    store.messages.append_batch(tip, [NewMessage("assistant", "reply")], turn_lease_holder="first")
    assert not coord.try_acquire_turn_lease(session_id=tip, holder="second")
    with pytest.raises(HandoffUnsettled, match="session_busy"):
        coord.check_handoff_settled(session_id=first)
    with pytest.raises(SessionWriteGuarded):
        store.sessions.delete(tip, refuse_guarded=True, media_root="")
    assert store.sessions.delete_many([tip], skip_guarded=True, media_root="").skipped_guarded == (tip,)
    coord.release_turn_lease(session_id=tip, holder="first")
    assert store.sessions.delete(tip, refuse_guarded=True, media_root="") == (tip,)


@pytest.mark.parametrize("folded", [False, True])
def test_a_chat_whose_messages_were_all_undone_is_below_a_minimum_of_one(store: Any, folded: bool):
    """The list and its count leave it out; the delete-empty sweep, which keeps it, does not count it."""
    from persistence.conversation.sessions import SessionQuery, SessionWindow

    for name in ("undone", "kept", "empty"):
        store.sessions.create(NewSession(SessionId(name), "cli"))
        if name != "empty":
            store.messages.append_batch(SessionId(name), [NewMessage("user", "ask"), NewMessage("assistant", "reply")])
    if folded:
        rollup.fold_now(store.holder())
    store.messages.rewind_user_turn(SessionId("undone"), -1)
    for window in (SessionWindow(limit=10), SessionWindow(limit=None)):
        listed = store.sessions.list_sessions(SessionQuery(min_message_count=1), window=window)
        assert [e.session.session_id for e in listed] == ["kept"]
    assert store.sessions.count_sessions(SessionCountQuery(min_message_count=1)) == 1
    assert [e.session.session_id for e in store.sessions.search_sessions(skip_launch_stubs=True)] == ["kept"]
    for name in ("undone", "empty"):
        store.sessions.end(SessionId(name), "tui_close")
    assert store.sessions.count_empty() == 1
    assert store.sessions.delete_empty(media_root="") == ("empty",)


@pytest.mark.parametrize("folded", [False, True])
def test_a_listing_previews_the_first_message_the_user_can_see(store: Any, folded: bool):
    from persistence.conversation.sessions import SessionQuery

    store.sessions.create(NewSession(SessionId("welcome"), "local"))
    store.messages.append_batch(SessionId("welcome"), [
        NewMessage("user", "hidden opening", display_kind="hidden"), NewMessage("assistant", "Hello")])
    if folded:
        rollup.fold_now(store.holder())
    assert [e.preview for e in store.sessions.list_sessions(SessionQuery())] == [""]
    store.messages.append(SessionId("welcome"), NewMessage("user", "visible question"))
    if folded:
        rollup.fold_now(store.holder())
    assert [e.preview for e in store.sessions.list_sessions(SessionQuery())] == ["visible question"]
    with store.holder().read() as conn:
        assert rollup.read_batch_previews(conn, ["welcome"]) == {"welcome": "visible question"}


def test_a_read_only_stores_records_are_read_after_it_closes(store: Any):
    """A cron completion, a plugin and resume-most-recent close their reader before they read the record."""
    from persistence.conversation.sessions import SessionQuery
    from persistence.sqlite_v2._backend import SQLiteV2Backend

    for name in ("root", "tip"):
        parent = SessionId("root") if name == "tip" else None
        store.sessions.create(NewSession(SessionId(name), "cli", system_prompt=f"prompt of {name}",
                                         parent_session_id=parent))
        store.messages.append_batch(SessionId(name), [NewMessage("user", "ask"), NewMessage("assistant", "reply")])
        store.usage.queue_usage(SessionId(name), UsageDelta(tokens=TokenCounts(input_tokens=7), api_call_count=2,
                                                            route=BillingRoute("m", "p")))
        if name == "root":
            store.sessions.end(SessionId("root"), "compression")
    store.sessions.set_title(SessionId("tip"), "Titled")
    assert store.usage.flush_usage()

    def records(handle: Any) -> list[Any]:
        s = handle.sessions
        return [s.get(SessionId("tip")), s.get_by_title("Titled"), s.summary(SessionId("tip")).session,
                *(e.session for e in s.list_sessions(SessionQuery(project_compression_tips=True))),
                *(e.session for e in s.list_sessions(SessionQuery(), compact_rows=True)),
                *(e.session for e in s.search_sessions())]

    backend = SQLiteV2Backend({store.scope.hermes_home_key: store.store_path}, read_only=True)
    try:
        read = records(backend.open(store.scope))
    finally:
        backend.close()
    assert [r.as_session_row() for r in read] == [r.as_session_row() for r in records(store)]
    assert read[0].api_call_count == 2 and read[0].message_count == 2 and read[-1].system_prompt == "prompt of root"
