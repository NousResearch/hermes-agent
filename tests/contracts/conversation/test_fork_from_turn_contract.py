"""Contract: ``SessionRepository.fork_from_turn`` copies the parent's active rows through a boundary into a
branch child on every backend, records parentage and the child-space boundary durably, never writes the
parent, and refuses a bad boundary or a missing parent with nothing written."""

from dataclasses import asdict
from datetime import UTC, datetime

import pytest

from persistence import AuthorityRefusal, MessageId, SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.core.errors import NotFound

T0 = datetime(2026, 1, 1, tzinfo=UTC).timestamp()


def _new(session_id: str, **kwargs) -> NewSession:
    return NewSession(session_id=SessionId(session_id), source="cli", **kwargs)


def _msg(role: str, content: str, n: int, **kwargs) -> NewMessage:
    return NewMessage(role=role, content=content, timestamp=T0 + n, **kwargs)


def _parent(store, session_id: str = "fork-parent") -> SessionId:
    """Three finished turns: user/assistant pairs at rows 1-6."""
    store.sessions.create(_new(session_id, model="test-model", system_prompt="the system prompt", cwd="/tmp"))
    for n in (1, 2, 3):
        store.messages.append(SessionId(session_id), _msg("user", f"prompt {n}", n * 10))
        store.messages.append(SessionId(session_id), _msg("assistant", f"reply {n}", n * 10 + 1))
    return SessionId(session_id)


def _active(store, session_id):
    return store.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.ACTIVE))


def _shape(store, session_id):
    return [(row.role, row.content, row.timestamp) for row in
            store.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.ALL))]


def test_child_carries_exactly_the_parent_rows_through_the_turn_and_parentage_is_durable(backend, scope_a):
    store = backend.open(scope_a)
    parent = _parent(store)
    parent_rows = _shape(store, parent)
    parent_row = asdict(store.sessions.get(parent))
    boundary = _active(store, parent)[3].id  # turn 2 ends at its reply

    result = store.sessions.fork_from_turn(parent, child_session_id=SessionId("fork-child"),
                                           through_row_id=boundary, title="my fork")

    # CONTRACT: the child carries exactly the parent's rows through the boundary, byte for byte.
    assert result.child_session_id == SessionId("fork-child")
    assert result.copied_rows == 4
    assert _shape(store, SessionId("fork-child")) == parent_rows[:4]
    child = store.sessions.get(SessionId("fork-child"))
    assert (child.parent_session_id, child.branched_from, child.lineage_kind) == (parent, parent, SessionLineageKind.BRANCH)
    assert (child.title, child.message_count, child.model, child.system_prompt) == ("my fork", 4, "test-model", "the system prompt")
    # CONTRACT: the boundary marker is the CHILD's own last shared row id (child-space), as a branch child computes it.
    assert result.fork_after_row_id == _active(store, SessionId("fork-child"))[-1].id == child.fork_after_row_id
    # CONTRACT: the parent is never written: rows and session row are identical, and the parent stays open.
    assert _shape(store, parent) == parent_rows
    assert asdict(store.sessions.get(parent)) == parent_row
    assert store.sessions.get(parent).ended_at is None

    # CONTRACT: durable across a reopen.
    again = backend.open(scope_a)
    reopened = again.sessions.get(SessionId("fork-child"))
    assert (reopened.parent_session_id, reopened.branched_from, reopened.fork_after_row_id) == (parent, parent, result.fork_after_row_id)
    assert _shape(again, SessionId("fork-child")) == parent_rows[:4]


def test_whole_transcript_by_default_and_an_assistant_boundary_pulls_its_tool_results(backend, scope_a):
    store = backend.open(scope_a)
    parent = SessionId("fork-tools")
    store.sessions.create(_new("fork-tools"))
    store.messages.append_batch(parent, [
        _msg("user", "look", 1),
        _msg("assistant", "checking", 2, tool_calls=({"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},)),
        _msg("tool", "file contents", 3, tool_call_id="call_1", tool_name="read_file"),
        _msg("assistant", "done", 4),
        _msg("user", "and now", 5),
        _msg("assistant", "final", 6),
    ])
    rows = _active(store, parent)
    closure = NewMessage(role="assistant", content="", api_content="closed", display_kind="hidden", finish_reason="interrupted",
                         display_metadata={"interrupted": True})

    # CONTRACT: a boundary on the tool-calling assistant row pulls in the tool results that directly follow it;
    # that tail is a raw tool result, so the fork carries its closure row after the copy (counted apart from the copy).
    result = store.sessions.fork_from_turn(parent, child_session_id=SessionId("fork-tools-a"), through_row_id=rows[1].id,
                                           closure_rows=[closure])
    assert result.copied_rows == 3
    child_rows = _active(store, SessionId("fork-tools-a"))
    assert [row.role for row in child_rows] == ["user", "assistant", "tool", "assistant"]
    assert result.closure_row_ids == (MessageId(child_rows[-1].id),)

    # CONTRACT: the same fork without its closure row is a typed refusal and nothing is written (the child id stays free).
    with pytest.raises(AuthorityRefusal) as excinfo:
        store.sessions.fork_from_turn(parent, child_session_id=SessionId("fork-tools-c"), through_row_id=rows[1].id)
    assert excinfo.value.reason == "invalid_params"
    assert store.sessions.get(SessionId("fork-tools-c")) is None

    # CONTRACT: closure rows with a prefix that does not end on a tool row are refused the same way.
    with pytest.raises(AuthorityRefusal):
        store.sessions.fork_from_turn(parent, child_session_id=SessionId("fork-tools-d"), through_row_id=rows[3].id,
                                      closure_rows=[closure])
    assert store.sessions.get(SessionId("fork-tools-d")) is None

    # CONTRACT: no boundary copies the whole active transcript.
    result = store.sessions.fork_from_turn(parent, child_session_id=SessionId("fork-tools-b"))
    assert result.copied_rows == 6
    assert _shape(store, SessionId("fork-tools-b")) == _shape(store, parent)
    assert store.sessions.get(SessionId("fork-tools-b")).title  # untitled fork: the next title in the lineage


@pytest.mark.parametrize("bad_row", [999, 0])
def test_unknown_boundary_is_a_typed_refusal_with_nothing_written(backend, scope_a, bad_row):
    store = backend.open(scope_a)
    parent = _parent(store)
    parent_rows = _shape(store, parent)
    with pytest.raises(AuthorityRefusal) as excinfo:
        store.sessions.fork_from_turn(parent, child_session_id=SessionId("fork-never"), through_row_id=bad_row)
    assert excinfo.value.reason == "invalid_params"
    assert store.sessions.get(SessionId("fork-never")) is None
    assert _shape(store, parent) == parent_rows


def test_missing_parent_and_taken_child_id_are_typed_refusals(backend, scope_a):
    store = backend.open(scope_a)
    with pytest.raises(NotFound):
        store.sessions.fork_from_turn(SessionId("fork-missing"), child_session_id=SessionId("fork-orphan"))
    assert store.sessions.get(SessionId("fork-orphan")) is None
    parent = _parent(store)
    before = (_shape(store, parent), store.sessions.get(parent))          # captured BEFORE the refused fork
    with pytest.raises(AuthorityRefusal):
        store.sessions.fork_from_turn(parent, child_session_id=parent)
    assert (_shape(store, parent), store.sessions.get(parent)) == before  # the parent is its own unchanged self
