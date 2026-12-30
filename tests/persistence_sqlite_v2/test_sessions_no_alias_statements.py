"""The sessions family: the statements declared in
``conversation/_session_rows.py``, ``_session_writes.py`` and ``sessions.py`` name neither ``session_aliases`` nor a
segment column, the statements that existed only for aliases or segments are gone, and what the store answers for its
sessions is unchanged.

The schema holds neither the alias table nor a segment column (``p3-sc9-close`` removed them); these tests read the
registered texts and drive the repository on today's schema.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.conversation import _session_rows
from persistence.sqlite_v2.conversation._session_rows import live_counts, read_rows
# The store fixture comes with the budget helpers.
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, store
from tests.persistence_sqlite_v2.test_sessions_repo import add_messages, new, sid

ALIAS_TABLE = re.compile(r"\bsession_aliases\b")
#: A segment column by name (``messages.segment``, ``usage.segment``, ``runs.segment``, ``topic_bindings.segment``,
#: ``links.from_segment``, ``runs.origin_segment``); an index name such as ``messages_prefix_segment`` is not a column.
SEGMENT_COLUMN = re.compile(r"\b(?:segment|from_segment|origin_segment)\b")

#: The family's statements that stay, rewritten, by declaring file.
REWRITTEN: dict[str, tuple[str, ...]] = {
    "_session_rows": ("p1.get.core", "sessions.rows", "sessions.rows.listed", "sessions.rows.facts",
                      "sessions.segment_live_counts"),
    "_session_writes": ("sessions.link.insert", "sessions.prefix.entry", "sessions.title.holders"),
    "sessions": ("sessions.activity.touch", "sessions.segment_sessions", "sessions.title", "sessions.model_config",
                 "sessions.end.target", "sessions.scope_identity"),
}
#: The family's statements that existed only for aliases or segments, deleted with their callers.
DELETED: dict[str, tuple[str, ...]] = {
    "_session_rows": ("sessions.next_segment_seq", "sessions.segment_usage", "sessions.rewinds"),
    "_session_writes": ("sessions.title.set_segment",),
    "sessions": ("sessions.title.drop_canonical_segments", "sessions.title.source_segment"),
}
#: Statements of another file assembled from this family's fragment ``_session_rows.BOUNDS``.
ON_BOUNDS = ("sessions.last_rows", "sessions.last_lines", "sessions.last_replies", "sessions.first_user_texts")


def _all(by_file: dict[str, tuple[str, ...]]) -> list[str]:
    return [name for names in by_file.values() for name in names]


def _names_alias_or_segment(sql: str) -> list[str]:
    return ALIAS_TABLE.findall(sql) + SEGMENT_COLUMN.findall(sql)


@pytest.mark.parametrize("name", _all(REWRITTEN))
def test_a_rewritten_statement_names_no_alias_table_and_no_segment_column(name: str) -> None:
    assert _names_alias_or_segment(sql_registry.get(name).sql) == []


@pytest.mark.parametrize("name", _all(DELETED))
def test_an_alias_only_statement_is_no_longer_registered(name: str) -> None:
    with pytest.raises(KeyError):
        sql_registry.get(name)


@pytest.mark.parametrize("name", ON_BOUNDS)
def test_a_statement_built_on_the_family_fragment_names_no_alias_table_and_no_segment_column(name: str) -> None:
    from persistence.sqlite_v2.conversation import _session_listing  # declares the statements

    sql = sql_registry.get(name).sql
    assert _session_rows.BOUNDS in sql
    assert _names_alias_or_segment(sql) == []


# ------------------------------------------------------------------ the rows of sessions, unchanged


def _child_of(store: Any, child: str, parent: str) -> None:
    from persistence.conversation.sessions import SessionLineageKind

    store.sessions.create(new(child, parent_session_id=sid(parent), lineage_kind=SessionLineageKind.BRANCH))


def test_a_row_reads_its_session_with_the_kept_columns_constant(store: Any) -> None:
    """The columns that carried a folded segment stay in the row, constant, for the callers in other files."""
    store.sessions.create(new("a", model="m1", cwd="/w/a", model_config={"k": 1}))
    _child_of(store, "b", "a")
    with store.holder().read() as conn:
        rows = {row["id"]: row for row in read_rows(conn, ["a", "b", "absent"])}
        listed = {row["id"]: row for row in read_rows(conn, ["a", "b"], listed=True)}
        facts = {row["id"]: row for row in read_rows(conn, ["a", "b"], texts=False)}
        one = read_rows(conn, ["b"])
    assert set(rows) == set(listed) == set(facts) == {"a", "b"} and [r["id"] for r in one] == ["b"]
    for row in (*rows.values(), *listed.values(), *facts.values(), *one):
        assert (row["sid"], row["seg"], row["first_seq"], row["link_from_segment"], row["next_start"],
                row["prev_segment"]) == (row["id"], None, 1, None, None, None)
        assert not hasattr(row, "is_root")
    assert rows["b"].parent_id == "a" and rows["a"].parent_id is None
    assert (rows["a"]["model"], rows["a"]["cwd"], json.loads(rows["a"]["model_config_json"])) == ("m1", "/w/a", {"k": 1})
    assert rows["a"]["prefix_sha256"] is not None and rows["a"]["prefix_sha256"] == facts["a"]["prefix_sha256"]


def test_a_row_reads_the_latest_prefix_entry_and_the_workspace_claim_count(store: Any) -> None:
    """The prefix the row joins is the session's newest prefix entry; ``git_generation`` is the newest workspace
    entry's seq, even with a later non-workspace entry after it (both read by MAX over the session's prefix entries
    since the rewrite)."""
    s = store.sessions
    s.create(new("a", model="m1"))
    add_messages(store, "a", ("user", "one"))
    first = s.update_cwd(sid("a"), "/w/1")
    add_messages(store, "a", ("user", "two"))
    second = s.update_cwd(sid("a"), "/w/2")
    s.update_model(sid("a"), "m2")                               # a later prefix entry that is not a workspace claim
    add_messages(store, "a", ("user", "three"))
    with store.holder().read() as conn:
        (row,) = read_rows(conn, ["a"])
        newest = conn.execute("SELECT prefix_sha256, seq, prefix_cause FROM messages WHERE session_id = 'a' "
                              "AND kind = 'prefix' ORDER BY seq DESC LIMIT 1").fetchone()
    assert first is not None and second is not None and first < second < newest[1] and newest[2] != "workspace"
    assert row["git_generation"] == second
    assert (row["model"], row["cwd"], row["prefix_sha256"]) == ("m2", "/w/2", newest[0])
    record = s.get(sid("a"))
    assert (record.model, record.cwd, record.git_metadata_generation) == ("m2", "/w/2", second)


def test_live_counts_read_every_row_by_its_session(store: Any) -> None:
    store.sessions.create(new("a"))
    store.sessions.create(new("b"))
    add_messages(store, "a", ("user", "1"), ("assistant", "2"), ("user", "3"))
    add_messages(store, "b", ("user", "1"))
    with store.holder().read() as conn:
        rows = read_rows(conn, ["a", "b"])
        counts = live_counts(conn, rows)
        assert live_counts(conn, []) == {}
    assert {k: v["message_count"] for k, v in counts.items()} == {"a": 3, "b": 1}


def test_the_writer_counts_equal_the_reader_counts(store: Any) -> None:
    """``sessions.segment_live_counts`` (a state.db writer's counts, no rollup row) agrees with the reader's."""
    store.sessions.create(new("a"))
    store.sessions.create(new("b"))
    add_messages(store, "a", ("user", "1"), ("assistant", "2"))
    with store.holder().read() as conn:
        reader = live_counts(conn, read_rows(conn, ["a", "b"]))
    writer = store.holder().write(lambda conn: conn.execute(
        _session_rows._SEGMENT_LIVE_COUNTS, (json.dumps(["a", "b", "absent"]),)).fetchall())
    assert {sid_: (count, tools) for sid_, count, tools in writer} == {
        k: (v["message_count"], v["tool_call_count"]) for k, v in reader.items()}


def test_a_record_reads_its_usage_and_revisions_from_the_whole_session(store: Any) -> None:
    """The lazy groups read the whole session: a rewind entry retracts and counts, a usage row adds its tokens."""
    import time

    store.sessions.create(new("a"))
    add_messages(store, "a", ("user", "1"), ("assistant", "2"))
    store.holder().write(lambda conn: conn.execute(
        "INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
        "SELECT 'a', MAX(seq) + 1, 'rewind', 0, 2, 2 FROM messages WHERE session_id = 'a'"))
    store.holder().usage_buffer.enqueue({"session_id": "a", "at": time.time(), "input_tokens": 7, "output_tokens": 3})
    record = store.sessions.get(sid("a"))
    assert (record.message_count, record.rewind_count, record.transcript_revision) == (1, 1, 1)
    assert (record.input_tokens, record.output_tokens, record.api_call_count) == (7, 3, 1)


# ------------------------------------------------------------------ writes: links, prefix entries, titles


def _raises_unique_title(excinfo: Any) -> bool:
    text = f"{excinfo.value} {excinfo.value.__cause__ or ''}"
    return "UNIQUE constraint failed: sessions.title" in text


def test_a_child_link_names_its_parent_session(store: Any) -> None:
    store.sessions.create(new("a"))
    _child_of(store, "b", "a")
    with store.holder().read() as conn:
        found = conn.execute("SELECT session_id, kind, from_session_id FROM links").fetchall()
    assert [tuple(r) for r in found] == [("b", "branch", "a")]


def test_a_prefix_entry_refuses_a_segment(store: Any) -> None:
    """A prefix entry has no segment: ``append_prefix`` refuses one loudly instead of dropping it."""
    from persistence.sqlite_v2.conversation._session_writes import FACETS, append_prefix

    store.sessions.create(new("a"))
    with pytest.raises(ValueError, match="a prefix entry has no segment"):
        store.holder().write(lambda conn: append_prefix(conn, "a", "a-seg", dict.fromkeys(FACETS), "config"))
    seq = store.holder().write(lambda conn: append_prefix(conn, "a", None, {"model": "m9"}, "model"))
    with store.holder().read() as conn:
        found = conn.execute("SELECT kind, prefix_cause FROM messages WHERE session_id = 'a' AND seq = ?",
                             (seq,)).fetchone()
    assert tuple(found) == ("prefix", "model")
    assert store.sessions.get(sid("a")).model == "m9"


def test_a_title_stays_unique_among_sessions_without_the_title_namespace_triggers(store: Any) -> None:
    """With the alias half gone a title's uniqueness rests on the ``sessions_title`` unique index (and the title
    write's own holder check, which raises ``TitleConflict`` first): the schema has no title-namespace trigger, and a
    second session can neither take a held title through the repository nor through a raw write."""
    from persistence.conversation.sessions import TitleConflict
    from persistence.sqlite_v2.conversation._session_writes import title_holder

    s = store.sessions
    s.create(new("a"))
    s.create(new("b"))
    assert s.set_title(sid("a"), "Plan")

    with store.holder().read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sqlite_schema WHERE type = 'trigger' AND name LIKE '%title_ns%'"
                            ).fetchone()[0] == 0
        assert title_holder(conn, "Plan", excluding="b") == "a" and title_holder(conn, "Plan", excluding="a") is None
    with pytest.raises(TitleConflict):
        s.set_title(sid("b"), "Plan")
    with pytest.raises(Exception) as update:
        store.holder().write(lambda conn: conn.execute("UPDATE sessions SET title = 'Plan' WHERE id = 'b'"))
    assert _raises_unique_title(update)
    with pytest.raises(Exception) as insert:
        store.holder().write(lambda conn: conn.execute(
            "INSERT INTO sessions(id, owner_principal_id, created_via, created_at, title) "
            "VALUES ('c', 'hermes:local', 'cli', 0, 'Plan')"))
    assert _raises_unique_title(insert)
    assert (s.get_title(sid("a")), s.get_title(sid("b"))) == ("Plan", None)
    assert s.set_title(sid("b"), "Other") and s.title_holder("Other", excluding=sid("a")) == "b"


# ------------------------------------------------------------------ the repository verbs over the rewrites


def test_end_and_reopen_a_session(store: Any) -> None:
    s = store.sessions
    s.create(new("a", session_key="agent:main:telegram:dm:1", chat_id="1", chat_type="dm"))
    s.end(sid("a"), "user_exit")
    record = s.get(sid("a"))
    assert record.ended_at is not None and record.end_reason == "user_exit"
    s.end(sid("absent"), "user_exit")
    s.reopen(sid("a"))
    record = s.get(sid("a"))
    assert (record.ended_at, record.end_reason) == (None, None)
    assert s.promote_to_reset(sid("a")) and s.get(sid("a")).end_reason == "session_reset"


def test_title_and_title_source_of_a_session(store: Any) -> None:
    from persistence.conversation.sessions import TitleSource

    s = store.sessions
    s.create(new("a"))
    assert s.get_title(sid("a")) is None and s.get_title_source(sid("a")) is None
    assert not s.set_title_source(sid("a"), TitleSource.LLM)               # no title, nothing to tag
    assert s.set_title(sid("a"), "Plan")
    assert (s.get_title(sid("a")), s.get_title_source(sid("a"))) == ("Plan", TitleSource.USER)
    assert s.set_title_source(sid("a"), TitleSource.LLM)
    assert s.get_title_source(sid("a")) is TitleSource.LLM
    assert s.get_title(sid("absent")) is None and not s.set_title_source(sid("absent"), TitleSource.LLM)


def test_model_config_value_reads_the_latest_prefix_entry(store: Any) -> None:
    s = store.sessions
    s.create(new("a", model_config={"k": 1}))
    assert s.get_model_config_value(sid("a"), "k") == 1
    s.update_model(sid("a"), "m2")
    s.patch_model_config(sid("a"), {"k": 2})
    assert s.get_model_config_value(sid("a"), "k") == 2
    assert s.get_model_config_value(sid("absent"), "k", "d") == "d"


def test_declared_scope_identity_reads_the_parent_edge(store: Any) -> None:
    from persistence.conversation.sessions import SessionLineageKind

    s = store.sessions
    s.create(new("a"))
    s.create(new("cont", parent_session_id=sid("a")))
    _child_of(store, "branch", "a")
    s.create(new("tool", source="tool", parent_session_id=sid("a"), lineage_kind=SessionLineageKind.DELEGATE))
    assert not s.declared_scope_identity(sid("a")).is_fork_child
    assert not s.declared_scope_identity(sid("cont")).is_fork_child
    assert s.declared_scope_identity(sid("branch")).is_fork_child
    scope = s.declared_scope_identity(sid("tool"))
    assert scope.is_fork_child and scope.source == "tool"
    assert s.declared_scope_identity(sid("absent")).source == ""


def test_activity_touch_writes_a_session_and_skips_an_absent_id(store: Any) -> None:
    s = store.sessions
    s.create(new("a"))
    s.touch_activity(sid("a"), 100.0, description="reading")
    s.touch_activity(sid("absent"), 100.0)
    with store.holder().read() as conn:
        found = conn.execute("SELECT session_id, activity_at FROM session_runtime ORDER BY session_id").fetchall()
    assert [tuple(r) for r in found] == [("a", 100.0)]
    assert s.get(sid("a")).last_activity_description == "reading"


def test_sessions_of_keeps_the_sessions_once_in_order(store: Any) -> None:
    from persistence.sqlite_v2.conversation.sessions import _sessions_of

    store.sessions.create(new("a"))
    store.sessions.create(new("b"))
    with store.holder().read() as conn:
        assert _sessions_of(conn, ["b", "absent", "a", "b"]) == ["b", "a"]
        assert _sessions_of(conn, []) == []
