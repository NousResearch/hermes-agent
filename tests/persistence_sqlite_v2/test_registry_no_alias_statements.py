"""After the six families are folded onto the stack, no registered statement
names the alias table or a segment column except the two refusal probes that go with the table, no registered
statement names ``messages_prefix_segment``, and every read of a session's newest prefix entry seeks
``messages_edits`` (ruled form M) with no sort in its plan on a fresh store.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from typing import Any

import pytest

import persistence.sqlite_v2 as v2
from persistence.sqlite_v2 import sql_registry
from tests.persistence_sqlite_v2.test_session_graph_statements import ALIAS_OR_SEGMENT
from tests.persistence_sqlite_v2.test_stmt_budgets import store

for _mod in pkgutil.walk_packages(v2.__path__, v2.__name__ + "."):
    importlib.import_module(_mod.name)

#: The refusal probes that read the alias table itself; they go with the table (p3-sc9-close).
ALIAS_PROBES = frozenset({"admin.recover.alias_rows", "admin.profile.move.alias_rows"})

#: Every registered statement that reads a session's newest prefix entry and moved to messages_edits in this task.
MOVED = (
    "p1.get.core", "sessions.rows", "sessions.rows.listed", "sessions.rows.facts", "sessions.model_config",
    "sessions.model_config.sidecars", "sessions.scope_identity", "sessions.config_key_ids.sidecars",
    "messages.rewrite.prefix", "usage.prefix.facets", "usage.buffer.flush_inherit", "lineage.legacy_edges",
    "usage_analytics.by_model", "usage_analytics.totals.model", "usage_analytics.by_route",
    "usage_analytics.tool_calls_by_route", "usage_analytics.insight.sessions",
    "usage_analytics.insight.sessions.source", "workers.exec.route_facts", "p3.totals", "rollup.fold.row",
    "rollup.reconcile.row", "search.docs.read",
)
#: A newest-prefix read: the prefix kind term, read newest first.
_NEWEST_PREFIX = re.compile(r"kind = 'prefix'.{0,40}ORDER BY \w+\.seq DESC LIMIT 1", re.DOTALL)
#: The ruled form's seek: the messages_edits hint, then the session, the restating kind term and the prefix kind, in
#: either order of the two kind terms (one newest-prefix read each).
_EDITS_SEEK = re.compile(r"INDEXED BY messages_edits\b(?:(?!SELECT).){0,160}?WHERE (\w+)\.session_id = \S+ AND "
                         r"(?:\1\.kind != 'message' AND \1\.kind = 'prefix'|\1\.kind = 'prefix' AND \1\.kind != 'message')",
                         re.DOTALL)


def _registered() -> dict[str, str]:
    return {s.name: s.sql for s in sql_registry.all_statements()}


def test_no_registered_statement_names_the_alias_table_or_a_segment_column_but_the_alias_probes():
    named = {n: ALIAS_OR_SEGMENT.findall(sql) for n, sql in _registered().items() if n not in ALIAS_PROBES}
    assert {n: found for n, found in named.items() if found} == {}


def test_no_registered_statement_names_messages_prefix_segment():
    assert [n for n, sql in _registered().items() if "messages_prefix_segment" in sql] == []


def test_every_newest_prefix_read_seeks_messages_edits():
    reads = sorted(n for n, sql in _registered().items() if _NEWEST_PREFIX.search(sql))
    assert set(MOVED) <= set(reads)
    for name in reads:
        sql = sql_registry.get(name).sql
        assert len(_EDITS_SEEK.findall(sql)) == len(_NEWEST_PREFIX.findall(sql)), name


def _params(sql: str) -> Any:
    names = re.findall(r"(?<![:\w]):([A-Za-z_]\w*)", sql)
    if names:
        return dict.fromkeys(names)
    numbered = [int(n) for n in re.findall(r"\?(\d+)", sql)]
    return (None,) * max(numbered + [sql.count("?") if not numbered else 0])


@pytest.mark.parametrize("name", MOVED)
def test_a_moved_read_plans_its_prefix_entry_on_messages_edits_with_no_sort(store: Any, name: str):
    sql = sql_registry.get(name).sql
    with store.holder().read() as conn:
        plan = [row[-1] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, _params(sql)).fetchall()]
    assert any("messages_edits (session_id=? AND kind=?)" in line for line in plan), plan
    assert not any("messages_prefix_segment" in line for line in plan), plan


def _subtree(rows: list[Any], node: int) -> list[Any]:
    out: list[Any] = []
    for row in rows:
        if row[1] == node:
            out += [row, *_subtree(rows, row[0])]
    return out


@pytest.mark.parametrize("name", MOVED)
def test_each_newest_prefix_subquery_of_a_moved_read_carries_no_sort(store: Any, name: str):
    """The subquery that holds each messages_edits seek has no USE TEMP B-TREE in its own subtree."""
    sql = sql_registry.get(name).sql
    with store.holder().read() as conn:
        rows = conn.execute("EXPLAIN QUERY PLAN " + sql, _params(sql)).fetchall()
    seeks = [row for row in rows if "messages_edits (session_id=? AND kind=?)" in row[-1]]
    assert seeks, rows
    for seek in seeks:
        assert [r[-1] for r in _subtree(rows, seek[1]) if "TEMP B-TREE" in r[-1]] == [], (seek, rows)


#: The upper seq bound the removed segment_range stub passed (1 << 62), kept as a literal by review R1 F3.
_SEQ_END = 1 << 62


def _message_at(store: Any, session_id: str, seq: int, *, queued: bool) -> None:
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession

    store.sessions.create(NewSession(SessionId(session_id), "cli"))

    def write(conn: Any) -> None:
        mid = conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) "
                           "VALUES (?, ?, 'message', 'user', 1.0)", (session_id, seq)).lastrowid
        if queued:
            conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, audience, body, blob_sha256) "
                         "VALUES (?, 7, 'annotation', 'json', 'display', '{\"_queued_prompt\": 1}', NULL)", (mid,))
    store.holder().write(write)


@pytest.mark.parametrize(("seq", "inside"), [(_SEQ_END - 1, True), (_SEQ_END, False)])
def test_target_has_history_keeps_the_seq_bound_the_stub_passed(store: Any, seq: int, inside: bool):
    """A message at seq 1 << 62 was outside the stub's range and stays outside the literal bound."""
    _message_at(store, "b-hist", seq, queued=False)
    assert store.bindings.target_has_history("b-hist") is inside


@pytest.mark.parametrize(("seq", "inside"), [(_SEQ_END - 1, True), (_SEQ_END, False)])
def test_queued_rows_keep_the_seq_bound_the_stub_passed(store: Any, seq: int, inside: bool):
    """A queued prompt at seq 1 << 62 was outside the stub's range and stays outside the literal bound."""
    from persistence import SessionId

    _message_at(store, "b-queue", seq, queued=True)
    assert store.sessions.retire_undrained_queue_rows(SessionId("b-queue")) == int(inside)
