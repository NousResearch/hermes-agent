"""The listing statements read sessions only.

The statements declared in ``conversation/_session_listing.py`` name neither ``session_aliases`` nor a segment column,
and on a store that holds the rows each reads (a log per session, titled rows, prefix configs, links) they return those
rows: an id resolves by prefix, titles number by the session title index, a config key finds its live sessions newest
first, a session's newest entry, dialogue line, replies and first user text read its own log.
"""

from __future__ import annotations

import json
import time
from typing import Any

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2 import sql_registry
from tests.contracts._waiting import wait_past
from tests.persistence_sqlite_v2.test_session_graph_statements import ALIAS_OR_SEGMENT

LISTING_STATEMENTS = (
    "sessions.last_rows", "sessions.last_lines", "sessions.last_replies", "sessions.first_user_texts",
    "sessions.count_at_least", "sessions.config_key_ids", "sessions.resolve_prefix", "sessions.resolve_folded",
    "sessions.numbered_titles", "sessions.numbered_titles.folded", "sessions.empty_facts",
)


def _run(store: Any, name: str, params: tuple) -> list[tuple]:
    with store.holder().read() as conn:
        return [tuple(r) for r in conn.execute(sql_registry.get(name).sql, params).fetchall()]


def _seed(store: Any) -> None:
    s, m = store.sessions, store.messages
    s.create(NewSession(SessionId("abc-1"), "cli", model_config={"probe": 1}))
    m.append_batch(SessionId("abc-1"), [NewMessage("user", "first question"), NewMessage("assistant", "an answer"),
                                        NewMessage("user", "second question")])
    s.set_title(SessionId("abc-1"), "Plan #1")
    wait_past(time.time())                               # the next session is strictly newer
    s.create(NewSession(SessionId("abd-2"), "cli", model_config={"probe": 2}))
    m.append_batch(SessionId("abd-2"), [NewMessage("user", "hello"), NewMessage("assistant", "a reply")])
    s.set_title(SessionId("abd-2"), "plan #2")
    wait_past(time.time())                               # the next session is strictly newer
    s.create(NewSession(SessionId("xyz-3"), "cli", parent_session_id=SessionId("abc-1")))
    s.create(NewSession(SessionId("empty"), "cli"))


def test_the_listing_statements_name_no_alias_table_and_no_segment_column():
    named = {name: ALIAS_OR_SEGMENT.findall(sql_registry.get(name).sql) for name in LISTING_STATEMENTS}
    assert {name: found for name, found in named.items() if found} == {}


def test_ids_resolve_and_count_over_sessions(store: Any):
    _seed(store)
    assert _run(store, "sessions.resolve_prefix", ("ab", "ab\U0010ffff")) == [("abc-1",), ("abd-2",)]
    assert _run(store, "sessions.resolve_prefix", ("xy", "xy\U0010ffff")) == [("xyz-3",)]
    assert _run(store, "sessions.resolve_folded", ("abc%",)) == [("abc-1",)]
    assert _run(store, "sessions.count_at_least", (3,)) == [(3,)]
    assert _run(store, "sessions.count_at_least", (10,)) == [(4,)]
    assert store.sessions.resolve_id("xyz") == "xyz-3"
    assert store.sessions.count_at_least(4) and not store.sessions.count_at_least(5)


def test_numbered_titles_read_the_session_title_index(store: Any):
    _seed(store)
    ranges = json.dumps([["PLAN #", "PLAN $"], ["Plan #", "Plan $"], ["plan #", "plan $"]])
    found = sorted(r[:2] for r in _run(store, "sessions.numbered_titles", ("plan #%", ranges)))
    assert found == [("abc-1", "Plan #1"), ("abd-2", "plan #2")]
    assert sorted(r[:2] for r in _run(store, "sessions.numbered_titles.folded", ("plan #%",))) == found
    assert store.sessions.next_title_in_lineage("Plan") == "Plan #3"


def test_config_key_ids_read_the_newest_prefix_newest_first(store: Any):
    _seed(store)
    assert [r[0] for r in _run(store, "sessions.config_key_ids", ("$.probe", 10))] == ["abd-2", "abc-1"]
    store.sessions.patch_model_config(SessionId("abd-2"), {"probe": None})   # its newest prefix drops the key
    assert [r[0] for r in _run(store, "sessions.config_key_ids", ("$.probe", 10))] == ["abc-1"]
    store.sessions.end(SessionId("abc-1"), "compression")                      # a compressed session is not live
    assert _run(store, "sessions.config_key_ids", ("$.probe", 10)) == []


def test_per_session_reads_walk_each_session_log(store: Any):
    _seed(store)
    ids = json.dumps(["abc-1", "abd-2", "empty", "absent", "abc-1"])
    rows = _run(store, "sessions.last_rows", (ids,))
    assert [(r[0], r[1]) for r in rows] == [("abc-1", "user"), ("abd-2", "assistant"), ("empty", None),
                                            ("abc-1", "user")]
    assert _run(store, "sessions.last_lines", (json.dumps(["abc-1", "abd-2", "empty"]),)) == [
        ("abc-1", "second question"), ("abd-2", "a reply"), ("empty", None)]
    replies = dict(_run(store, "sessions.last_replies", (json.dumps(["abc-1", "abd-2"]),)))
    assert [r[1] for r in json.loads(replies["abd-2"])] == ["a reply"]
    assert _run(store, "sessions.first_user_texts", (json.dumps(["abc-1", "abd-2"]),)) == [
        ("abc-1", "first question"), ("abd-2", "hello")]


def test_empty_facts_read_messages_and_child_links(store: Any):
    """The third cell is the constant 1 the alias probe returned on every store without aliases (the row keeps its
    shape)."""
    _seed(store)
    assert _run(store, "sessions.empty_facts", ("empty",)) == [(1, 1, 1)]
    assert _run(store, "sessions.empty_facts", ("abc-1",)) == [(0, 0, 1)]
    assert _run(store, "sessions.empty_facts", ("xyz-3",)) == [(1, 1, 1)]
    assert _run(store, "sessions.empty_facts", ("missing",)) == [(1, 1, 1)]
    assert store.sessions.is_empty_candidate(SessionId("empty"))
    assert not store.sessions.is_empty_candidate(SessionId("abc-1"))
