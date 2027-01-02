"""``sessions.last_completed_at`` is materialized on the write that moves it, so no listing walks a
compression chain to order chats. These pin the maintenance contract that the read-time expression used
to satisfy on every read."""

from __future__ import annotations

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionQuery, SessionWindow

SID = SessionId("s")


def _listed(store, session_id=SID):
    [entry] = store.sessions.list_sessions(
        SessionQuery(ids=[session_id]) if "ids" in SessionQuery.__dataclass_fields__ else SessionQuery(),
        SessionWindow(limit=10), compact_rows=True)
    return entry.as_list_row()["last_completed_at"]


def test_a_finished_reply_is_stored_at_append_time(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    assert _listed(store) is None
    for extra, stamp in (({"tool_calls": [{"id": "call"}]}, 1.5), ({"finish_reason": "error"}, 2.5),
                         ({"content": ""}, 3.5), ({"display_kind": "internal_notification"}, 4.5)):
        store.messages.append(SID, NewMessage(**{"role": "assistant", "content": "work", "timestamp": stamp, **extra}))
        assert _listed(store) is None
    store.messages.append(SID, NewMessage(role="assistant", content="done", timestamp=5.5, finish_reason="stop"))
    assert _listed(store) == 5.5


def test_a_reply_written_inside_a_live_turn_waits_for_the_turn(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="assistant", content="first", timestamp=10.0))
    store.sessions.touch_activity(SID, at=20.0, turn_started_at=11.0)
    store.messages.append(SID, NewMessage(role="assistant", content="second", timestamp=21.0))
    # The chat keeps the reply the reader has already been shown until the turn settles.
    assert _listed(store) == 10.0
    store.sessions.clear_activity_labels(SID)
    assert _listed(store) == 21.0


def test_deactivating_rows_re_derives_the_clock(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="assistant", content="keep", timestamp=10.0))
    store.messages.append(SID, NewMessage(role="assistant", content="pivot", timestamp=20.0,
                                          display_kind="final"))
    assert _listed(store) == 20.0
    assert store.messages.deactivate_messages_by_display_kind(SID, "final") == 1
    assert _listed(store) == 10.0


def test_importing_a_session_stores_its_clock(backend, scope_a, scope_b):
    from hermes_cli.session_export import to_legacy_export_dict

    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    store.messages.append(SID, NewMessage(role="user", content="hi", timestamp=1.0))
    store.messages.append(SID, NewMessage(role="assistant", content="done", timestamp=2.0, finish_reason="stop"))
    payload = to_legacy_export_dict(store.maintenance.export_session(SID))
    payload["id"] = "copy"
    other = backend.open(scope_b)
    assert other.maintenance.import_sessions([payload]).ok
    [entry] = other.sessions.list_sessions(SessionQuery(), SessionWindow(limit=10), compact_rows=True)
    assert entry.as_list_row()["last_completed_at"] == 2.0
