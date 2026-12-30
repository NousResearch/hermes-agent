"""Gateway family: the routing and hosted-rooms statements name neither ``session_aliases`` nor a segment
column, and the routing answers a store without alias or segment data gives are the ones it gave with the alias
branch: a routing entry, a retired session, a peer move, a fork marker read through the latest prefix entry, a topic
binding and a never-active prune.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import DeleteManyOutcome, NewSession
from persistence.gateway.routing import TopicAlreadyLinked
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2.gateway import hosted_rooms as _hosted_rooms, routing as _routing
from tests.contracts._waiting import wait_past
from tests.persistence_sqlite_v2.test_stmt_budgets import _traced_connections, store

__all__ = ["_traced_connections", "store"]

_FAMILY = (_hosted_rooms.__name__, _routing.__name__)
_ALIAS_OR_SEGMENT = re.compile(r"\b(session_aliases|segment|from_segment|origin_segment)\b", re.IGNORECASE)
SRC = "telegram"


def entry(session_id: str) -> str:
    return json.dumps({"session_id": session_id})


def create(store: Any, sid: str, **kwargs: Any) -> SessionId:
    created = store.sessions.create(NewSession(SessionId(sid), SRC, **kwargs))
    wait_past(time.time())
    return created


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    return store.holder().write(lambda conn: conn.execute(sql, params).fetchall())


@pytest.mark.parametrize("module", _FAMILY)
def test_no_statement_of_the_module_names_an_alias_or_a_segment_column(module: str):
    declared = [s for s in sql_registry.all_statements() if s.module == module]
    assert len(declared) > 10                                           # imported above: its statements are declared
    assert sorted(s.name for s in declared if _ALIAS_OR_SEGMENT.search(s.sql)) == []


def test_the_alias_only_topic_statement_is_gone():
    with pytest.raises(KeyError):
        sql_registry.get("routing.topic.segment_of")


def test_the_routing_answers_hold_without_the_alias_branch(store: Any, monkeypatch: pytest.MonkeyPatch):
    routing = store.routing
    # A routing entry of a live session.
    create(store, "g-live", session_key="telegram:a", chat_id="1", chat_type="dm")
    store.messages.append(SessionId("g-live"), NewMessage("user", "x"))
    routing.upsert_routing_entry("agent:main:telegram:dm:1", entry("g-live"))
    assert routing.load_routing_entries() == {"agent:main:telegram:dm:1": entry("g-live")}
    assert routing.routing_entry_for_session("g-live") == {"session_id": "g-live"}
    assert routing.route_retired("agent:main:telegram:dm:1", entry("g-live")) is False

    # A retired session: this store's retirement receipt skips its main routes; a fence on an id the store does not
    # hold covers the main namespace too, one on a held id only its own namespace.
    raw(store, "INSERT INTO receipts(key, kind, session_id, created_at) VALUES (?, 'retired_session', ?, ?)",
        ("retired_session:g-gone", "g-gone", time.time()))
    routing.upsert_routing_entry("agent:main:telegram:dm:2", entry("g-gone"))
    assert "agent:main:telegram:dm:2" not in routing.load_routing_entries()
    assert routing.route_retired("agent:main:x", entry("g-gone")) is True
    routing.upsert_routing_entry("agent:work:telegram:dm:3", entry("g-live"))
    routing.fence_retired_routes(["g-live", "g-absent"], namespace="work")
    assert routing.load_routing_entries() == {"agent:main:telegram:dm:1": entry("g-live")}
    assert [routing.route_retired(key, entry(sid)) for key, sid in (
        ("agent:main:x", "g-live"), ("agent:work:x", "g-live"), ("agent:main:x", "g-absent"),
        ("agent:work:x", "g-absent"), ("agent:other:x", "g-absent"))] == [False, True, True, True, False]
    assert routing.replace_routing_entries({"agent:main:y": entry("g-absent"), "agent:main:z": entry("g-live")},
                                           routing_scope="s") == {"agent:main:y"}

    # A peer move: the stamp moves the session to another key; recovery follows it, the old key finds nothing.
    routing.record_session_peer("g-live", source=SRC, session_key="telegram:b", chat_id="2", chat_type="dm")
    assert routing.latest_session_for_peer(source=SRC, session_key="telegram:b").session.session_id == "g-live"
    assert routing.latest_session_for_peer(source=SRC, session_key="telegram:a") is None

    # A fork marker is read from the session's latest prefix entry: a delegate child is never recovered until a
    # later entry clears the marker.
    create(store, "g-kid", session_key="telegram:b", model_config={"_delegate_from": "g-live"})
    store.messages.append(SessionId("g-kid"), NewMessage("user", "y"))
    store.sessions.touch_activity(SessionId("g-kid"), time.time() + 60)
    assert routing.latest_session_for_peer(source=SRC, session_key="telegram:b").session.session_id == "g-live"
    store.sessions.patch_model_config(SessionId("g-kid"), {"_delegate_from": None})
    assert raw(store, "SELECT count(*) FROM messages WHERE session_id = 'g-kid' AND kind = 'prefix'")[0][0] >= 2
    assert routing.latest_session_for_peer(source=SRC, session_key="telegram:b").session.session_id == "g-kid"

    # A topic binding reads back as the session it was bound with, and moves only on request.
    routing.bind_topic(chat_id="c", thread_id="t1", user_id="u", session_key="k", session_id="g-live")
    assert raw(store, "SELECT session_id FROM topic_bindings") == [("g-live",)]
    assert routing.get_topic_binding(chat_id="c", thread_id="t1").session_id == "g-live"
    assert routing.get_topic_binding_for_session(session_id="g-live").thread_id == "t1"
    assert routing.is_session_linked_to_topic(session_id="g-live") is True
    assert routing.is_session_linked_to_topic(session_id="g-kid") is False
    with pytest.raises(TopicAlreadyLinked):
        routing.bind_topic(chat_id="c", thread_id="t2", user_id="u", session_key="k", session_id="g-live")
    assert routing.bind_topic(chat_id="c", thread_id="t2", user_id="u", session_key="k", session_id="g-live",
                              move_session=True) is True
    assert routing.bind_topic(chat_id="c", thread_id="t2", user_id="u", session_key="k", session_id="g-kid",
                              expected_session_id="g-live") is True
    assert [(b.thread_id, b.session_id) for b in routing.list_topic_bindings_for_chat(chat_id="c")] == \
        [("t2", "g-kid")]

    # A never-active keyed session with two routes: both are counted.
    create(store, "g-idle", session_key="telegram:idle")
    routing.upsert_routing_entry("telegram:idle", entry("g-idle"), routing_scope="ns")
    routing.upsert_routing_entry("telegram:idle2", entry("g-idle"), routing_scope="ns")
    wait_past(time.time())
    monkeypatch.setattr(store.sessions, "delete_many",
                        lambda ids, **_kw: DeleteManyOutcome(len(ids), (), tuple(SessionId(i) for i in ids)))
    pruned = routing.prune_never_active(older_than_days=0, media_root="/m")
    assert (pruned.deleted_ids, pruned.routing_entries_deleted) == ((SessionId("g-idle"),), 2)
