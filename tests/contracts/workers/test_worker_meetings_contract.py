"""Contract suite for the worker meeting-gate verbs of ``WorkerSessionVerbs``: ``session.meeting_tagged``, ``session.mark_meeting`` and ``session.inherit_meeting``.

The owner answers ``agent.meeting_recall`` for a managed worker's own session; tags are read back through ``StateMetaRepository.list_prefix``, the table every recall reader uses.
"""

from __future__ import annotations

from persistence import SessionId
from persistence.conversation.sessions import (
    END_REASON_COMPRESSION, SESSION_MEETING_WORKSPACE, NewSession, SessionLineageKind, meeting_tag_digest, meeting_tag_row,
    meeting_tag_session_prefix,
)
from tests.contracts.workers._support import SESSION, ident, last_sequence, refused, register
from tests.contracts.workers.test_worker_sessions_contract import _Worker

PARENT = SessionId("sess-parent")
CHILD = SessionId("sess-child")
OTHER = SessionId("sess-other")


def _tags(store, session_id):
    return {entry.key[len(meeting_tag_session_prefix(session_id)):]: entry.value
            for entry in store.state_meta.list_prefix(meeting_tag_session_prefix(session_id))}


def _tag(store, session_id, meeting="board"):
    key, value = meeting_tag_row(session_id, meeting_tag_digest("meeting", meeting), meeting_tag_digest("workspace", "acme"),
                                 meeting_tag_digest("profile", "p"))
    store.state_meta.set(key, value)


def test_mark_meeting_tags_only_the_workers_own_session_once(backend, scope_a):
    worker = _Worker(backend, scope_a)
    store = worker.store
    store.sessions.create(NewSession(session_id=OTHER, source="contract"))
    with refused("invalid_params"):
        worker.persist_operation(sequence=1, operation="session.mark_meeting", payload={"meeting": "x"})
    # Owner-only: the receipt fence refuses another session before any tag is written.
    with refused("permission_denied"):
        store.worker_executions.mark_meeting_session(**ident(worker.epoch, session_id=OTHER))
    assert last_sequence(backend, scope_a, worker.epoch) == 0
    assert worker.meeting_lineage_tagged(sequence=1) is False
    assert worker.mark_meeting_session(sequence=2) is True
    key, value = meeting_tag_row(SESSION, meeting_tag_digest("meeting", SESSION), meeting_tag_digest("workspace", SESSION_MEETING_WORKSPACE),
                                 meeting_tag_digest("profile", scope_a.hermes_home_key))
    assert {meeting_tag_session_prefix(SESSION) + k: v for k, v in _tags(store, SESSION).items()} == {key: value}
    # A second mark keeps the existing tag; the read-only receipt replays the answer recorded then.
    assert worker.mark_meeting_session(sequence=3) is False
    assert worker.meeting_lineage_tagged(sequence=1) is False
    assert worker.meeting_lineage_tagged(sequence=4) is True
    assert len(_tags(store, SESSION)) == 1 and _tags(store, OTHER) == {}


def test_meeting_tagged_walks_the_lineage_up_to_a_reset_boundary(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=PARENT, source="contract"))
    _tag(store, PARENT)
    worker = _Worker(backend, scope_a, session=NewSession(session_id=SESSION, source="contract", parent_session_id=PARENT,
                                                          lineage_kind=SessionLineageKind.BRANCH))
    assert worker.meeting_lineage_tagged(sequence=1) is True
    # A lineage tag is kept: marking adds no session-scoped tag of its own.
    own = meeting_tag_row(SESSION, meeting_tag_digest("meeting", SESSION), meeting_tag_digest("workspace", SESSION_MEETING_WORKSPACE),
                          meeting_tag_digest("profile", scope_a.hermes_home_key))[0]
    assert worker.mark_meeting_session(sequence=2) is False and store.state_meta.get(own) is None

    # A /new reset child starts empty: the walk stops at its own row.
    store.sessions.create(NewSession(session_id=CHILD, source="contract", parent_session_id=PARENT, lineage_kind=SessionLineageKind.RESET))
    register(backend, scope_a, worker.epoch, execution_id="exec-reset", session_id=CHILD)
    assert store.worker_executions.meeting_lineage_tagged(**ident(worker.epoch, execution_id="exec-reset", session_id=CHILD)) is False


def test_inherit_meeting_copies_tags_only_from_a_subagent_this_conversation_delegated(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=PARENT, source="contract"))
    store.sessions.end(PARENT, END_REASON_COMPRESSION)
    # The worker's session is a compression continuation of PARENT; the subagent was delegated before that rotation.
    worker = _Worker(backend, scope_a, session=NewSession(session_id=SESSION, source="contract", parent_session_id=PARENT))
    store.sessions.create(NewSession(session_id=CHILD, source="contract", parent_session_id=PARENT, lineage_kind=SessionLineageKind.DELEGATE))
    store.sessions.end(CHILD, END_REASON_COMPRESSION)
    tip = SessionId("sess-child-tip")
    store.sessions.create(NewSession(session_id=tip, source="contract", parent_session_id=CHILD))
    grandchild = SessionId("sess-grandchild")
    store.sessions.create(NewSession(session_id=grandchild, source="contract", parent_session_id=tip, lineage_kind=SessionLineageKind.DELEGATE))
    store.sessions.create(NewSession(session_id=OTHER, source="contract"))
    for session_id in (CHILD, grandchild, OTHER):
        _tag(store, session_id, meeting=str(session_id))

    for source, reason in (("", "invalid_params"), (SESSION, "invalid_params"), (PARENT, "permission_denied"),
                           (OTHER, "permission_denied"), (grandchild, "permission_denied"), ("missing", "permission_denied")):
        with refused(reason):
            worker.inherit_meeting_tags(sequence=1, source_session_id=source)
    assert last_sequence(backend, scope_a, worker.epoch) == 0 and _tags(store, SESSION) == {}

    # The child's compressed tip follows its chain back to the delegated first segment, and copies that lineage's tags.
    assert worker.inherit_meeting_tags(sequence=1, source_session_id=tip) is True
    assert _tags(store, SESSION) == _tags(store, CHILD) and len(_tags(store, SESSION)) == 1
    assert worker.meeting_lineage_tagged(sequence=2) is True
