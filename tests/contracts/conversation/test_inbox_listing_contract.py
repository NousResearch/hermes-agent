"""Contract: a session filed to the Inbox lives in the Inbox, not in the session listings.

Every Sessions surface (the Desktop sidebar, ``hermes sessions list``, the TUI and gateway pickers)
reads ``list_sessions``; what files a row to the Inbox is the ``INBOX_MARKER`` key on its live tip's
``model_config`` (``cron/inbox.py``), whatever its source. A listing that names its sources (the
Desktop cron section, ``--source``) still gets every row of them.
"""

from __future__ import annotations

import pytest

from cron.inbox import INBOX_MARKER
from persistence import SessionId
from persistence.conversation.sessions import NewSession, SessionCountQuery, SessionOrder, SessionQuery, SessionWindow

_FILED = {INBOX_MARKER: {"job_id": "j", "job_name": "Awareness", "delivered_at": 1.0, "preview": "p"}}


def _ids(store, query: SessionQuery) -> list[str]:
    return [str(e.session.session_id) for e in store.sessions.list_sessions(query, SessionWindow(limit=50))]


@pytest.mark.parametrize("order", [SessionOrder.STARTED_AT, SessionOrder.LAST_ACTIVE])
@pytest.mark.parametrize("source", ["awareness", "gui", "telegram"])
def test_a_filed_session_is_left_out_of_the_session_listing(backend, scope_a, source, order):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SessionId("chat"), source="cli"))
    store.sessions.create(NewSession(session_id=SessionId("filed"), source=source))
    store.sessions.patch_model_config_at_tip(SessionId("filed"), _FILED)

    assert _ids(store, SessionQuery(order=order)) == ["chat"]
    assert _ids(store, SessionQuery(order=order, exclude_sources=("cron",))) == ["chat"]
    # The "N chats" total beside the list counts what it lists; a raw total still counts every row.
    assert store.sessions.count_sessions(SessionCountQuery(exclude_children=True)) == 1
    assert store.sessions.count_sessions(SessionCountQuery()) == 2
    # A listing that asks for this source by name is not the Sessions list.
    assert _ids(store, SessionQuery(order=order, sources=(source,))) == ["filed"]
    assert store.sessions.count_sessions(SessionCountQuery(sources=(source,))) == 1


def test_a_session_filed_after_it_compressed_is_left_out_through_its_root(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=SessionId("root"), source="awareness"))
    store.sessions.end(SessionId("root"), "compression")
    store.sessions.create(NewSession(session_id=SessionId("tip"), source="awareness",
                                     parent_session_id=SessionId("root")))
    store.sessions.create(NewSession(session_id=SessionId("chat"), source="cli"))
    # Filing writes the live tip only: the compressed root, which the listing projects, has no marker.
    assert store.sessions.patch_model_config_at_tip(SessionId("root"), _FILED) == SessionId("tip")

    for order in (SessionOrder.STARTED_AT, SessionOrder.LAST_ACTIVE):
        assert _ids(store, SessionQuery(order=order)) == ["chat"]
    assert store.sessions.count_sessions(SessionCountQuery(exclude_children=True)) == 1
