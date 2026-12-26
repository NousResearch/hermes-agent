"""A listing read without previews, completed by the two by-id reads, is the listing read with them."""

import dataclasses

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind, SessionOrder, SessionQuery, SessionWindow
from persistence.core.identity import SessionId
from tests.contracts._scopes import MEDIA_ROOT

LATER = 4_000_000_000.0  # past every fork's own start


def _chat(store, sid, *texts, **fields):
    store.sessions.create(NewSession(session_id=SessionId(sid), source="cli", **fields))
    return [store.messages.append(SessionId(sid), NewMessage(role=role, content=text, timestamp=LATER + i))
            for i, (role, text) in enumerate(texts)]


def _rotate(store, sid, child, text):
    store.lineage.publish_compression_child(
        SessionId(sid), CompressionChild(session_id=SessionId(child), source="cli"),
        [NewMessage(role="user", content=text, timestamp=LATER + 50)], require_compression_lease=False)


@pytest.fixture
def store(backend, scope_a):
    store = backend.open(scope_a)
    _chat(store, "plain", ("user", "ask plain"), ("assistant", "ok"))
    _chat(store, "empty")
    _chat(store, "no-user", ("assistant", "hello"))
    _chat(store, "long", ("user", "word " * 200))
    fork = dict(parent_session_id=SessionId("plain"), lineage_kind=SessionLineageKind.BRANCH)
    _chat(store, "fork", ("user", "ask fork"), **fork)
    _chat(store, "quiet-fork", **fork)
    _chat(store, "rotated", ("user", "ask rotated"))
    _rotate(store, "rotated", "rotated-tip", "carried on")
    _chat(store, "rotated-fork", ("user", "ask rotated fork"), **fork)
    _rotate(store, "rotated-fork", "rotated-fork-tip", "fork carried on")
    _chat(store, "pinned", ("user", "ask pinned"))
    store.sessions.set_archived(SessionId("pinned"), True)
    store.sessions.set_pinned(SessionId("pinned"), True)
    return store


def _list(store, order, limit, include_preview):
    return store.sessions.list_sessions(SessionQuery(order=order, include_pinned=True), SessionWindow(limit=limit),
                                        compact_rows=True, include_preview=include_preview)


@pytest.mark.parametrize("limit", [2, None])
@pytest.mark.parametrize("order", list(SessionOrder))
def test_the_by_id_reads_complete_a_listing_read_without_previews(store, order, limit):
    whole, bare = _list(store, order, limit, True), _list(store, order, limit, False)
    assert {entry.session.session_id for entry in whole} >= {"pinned"}
    if limit is None:
        shown = {entry.session.session_id: entry.preview for entry in whole}
        assert (shown["plain"], shown["empty"], shown["rotated-tip"]) == ("ask plain", "", "carried on")
    assert not any(entry.preview or entry.first_branch_message for entry in bare)
    previews = store.sessions.previews_for([entry.session.session_id for entry in bare])
    first = store.sessions.first_branch_messages_for(
        [entry.lineage_root_id or entry.session.session_id for entry in bare])
    assert tuple(dataclasses.replace(
        entry, preview=previews[entry.session.session_id],
        first_branch_message=first.get(entry.lineage_root_id or entry.session.session_id)) for entry in bare) == whole


def test_previews_are_keyed_by_the_asked_id_and_unknown_ids_are_absent(store):
    asked = [SessionId(sid) for sid in ("plain", "gone", "plain", "no-user", "rotated", "rotated-tip")]
    assert store.sessions.previews_for(asked) == {
        "plain": "ask plain", "no-user": "", "rotated": "ask rotated", "rotated-tip": "carried on"}
    assert store.sessions.previews_for([]) == {}


def test_first_branch_messages_skip_unknown_and_unforked_ids(store):
    many = [SessionId(f"gone-{i}") for i in range(2000)]  # more ids than one statement may bind
    found = store.sessions.first_branch_messages_for([*many, SessionId("plain"), SessionId("quiet-fork"), SessionId("fork")])
    listed = {entry.session.session_id: entry.first_branch_message for entry in _list(store, SessionOrder.STARTED_AT, None, True)}
    assert found == {sid: text for sid, text in listed.items() if text and sid == "fork"}
    assert store.sessions.first_branch_messages_for([]) == {}


def test_a_chat_deleted_after_the_row_read_is_absent_from_both_reads(store):
    [listed] = [e for e in _list(store, SessionOrder.STARTED_AT, None, False) if e.session.session_id == "fork"]
    assert store.sessions.delete(SessionId("fork"), media_root=MEDIA_ROOT) == ("fork",)
    assert store.sessions.previews_for([listed.session.session_id]) == {}
    assert store.sessions.first_branch_messages_for([listed.session.session_id]) == {}
