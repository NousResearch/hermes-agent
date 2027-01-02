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
    from agent.agent_runtime_helpers_placeholders import _INTERRUPTED_PLACEHOLDER
    closure = NewMessage(role="assistant", content="", api_content=_INTERRUPTED_PLACEHOLDER, display_kind="hidden",
                         finish_reason="interrupted", display_metadata={"interrupted": True})   # the real closure shape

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


def _snapshot(store, session_id):
    return (_shape(store, session_id), store.sessions.get(session_id))


def _canonical_closure():
    from agent.agent_runtime_helpers_placeholders import _INTERRUPTED_PLACEHOLDER
    return NewMessage(role="assistant", content="", api_content=_INTERRUPTED_PLACEHOLDER, display_kind="hidden",
                      finish_reason="interrupted", display_metadata={"interrupted": True})


def _tool_tailed(store, session_id="fork-tool-tail"):
    """A parent whose transcript ends on a raw tool result (the shape that needs its closure row)."""
    from persistence.conversation.messages import NewMessage as _New
    store.sessions.create(_new(session_id))
    store.messages.append_batch(SessionId(session_id), [
        _msg("user", "look", 1),
        _msg("assistant", "checking", 2, tool_calls=({"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},)),
        _msg("tool", "file contents", 3, tool_call_id="call_1", tool_name="read_file"),
    ])
    return SessionId(session_id)


def test_fork_refuses_a_non_canonical_closure_row_before_any_write(backend, scope_a):
    """F02 (whole-row closure shape) on both backends: a canonical hidden row with bogus content, one carrying an
    extra tool call, and a list of two canonical rows are each refused with nothing written; the single canonical
    row then succeeds on the same parent (F09: the case cannot pass without the validator)."""
    store = backend.open(scope_a)
    parent = _tool_tailed(store)
    before = _snapshot(store, parent)
    bogus = NewMessage(role="assistant", content="bogus", api_content=_canonical_closure().api_content, display_kind="hidden",
                       finish_reason="interrupted", display_metadata={"interrupted": True})
    extra_call = NewMessage(role="assistant", content="", api_content=_canonical_closure().api_content, display_kind="hidden",
                            finish_reason="interrupted", display_metadata={"interrupted": True},
                            tool_calls=({"id": "c9", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},))
    for closure in ((bogus,), (extra_call,), (_canonical_closure(), _canonical_closure())):
        child = SessionId("fork-bad-closure")
        with pytest.raises(AuthorityRefusal) as info:
            store.sessions.fork_from_turn(parent, child_session_id=child, closure_rows=closure)
        assert info.value.field == "closure_rows"
        assert _snapshot(store, parent) == before
        assert store.sessions.get(child) is None
    result = store.sessions.fork_from_turn(parent, child_session_id=SessionId("fork-good-closure"),
                                           closure_rows=(_canonical_closure(),))
    assert len(result.closure_row_ids) == 1 and store.sessions.get(result.child_session_id) is not None
    assert _snapshot(store, parent) == before


def test_fork_title_held_by_another_session_is_refused_with_no_child(backend, scope_a):
    store = backend.open(scope_a)
    """F05 / F13(a): a user title held by any other session (a sibling here) is refused before the child exists."""
    parent = _parent(store)
    holder = SessionId("fork-title-holder")
    store.sessions.fork_from_turn(parent, child_session_id=holder, title="audit")
    assert store.sessions.get(holder).title == "audit"
    second = SessionId("fork-title-second")
    with pytest.raises(AuthorityRefusal) as info:
        store.sessions.fork_from_turn(parent, child_session_id=second, title="audit")
    assert info.value.field == "title"
    assert "fork-title-holder" in (info.value.detail or "")
    assert store.sessions.get(second) is None
    assert store.sessions.get(holder).title == "audit"


def test_fork_refuses_a_retired_child_id_with_nothing_written(backend, scope_a):
    store = backend.open(scope_a)
    """F06: a deleted (retired) id is never resurrected as a fork child; the refusal names the id."""
    parent = _parent(store)
    retired = SessionId("fork-retired-child")
    store.sessions.create(NewSession(session_id=retired, source="cli", model="m", system_prompt="p"))
    store.sessions.delete(retired, media_root=None)
    before = _snapshot(store, parent)
    with pytest.raises(AuthorityRefusal) as info:
        store.sessions.fork_from_turn(parent, child_session_id=retired)
    assert info.value.field == "child_session_id"
    assert _snapshot(store, parent) == before


def test_fork_title_held_in_its_cleaned_form_by_a_ghost_is_refused(backend, scope_a):
    """F05b: the holder lookup compares the stored (sanitized) form, so a padded or zero-width-padded user title
    cannot clear a ghost's title (an ended empty session, which _resolve_title_conflict would otherwise free)."""
    store = backend.open(scope_a)
    parent = _parent(store)
    ghost = SessionId("fork-title-ghost")            # no messages: the shape _resolve_title_conflict clears
    store.sessions.create(_new("fork-title-ghost"))
    store.sessions.set_title(ghost, "audit")
    store.sessions.end(ghost, "completed")                      # the ghost predicate needs ended_at
    ghost_record = store.sessions.get(ghost)
    assert ghost_record.title == "audit" and ghost_record.ended_at is not None
    child = SessionId("fork-title-padded")
    with pytest.raises(AuthorityRefusal) as info:
        store.sessions.fork_from_turn(parent, child_session_id=child, title="  audit \u200b")
    assert info.value.field == "title"
    assert "fork-title-ghost" in (info.value.detail or "")
    assert store.sessions.get(child) is None
    assert store.sessions.get(ghost) == ghost_record           # the ghost stays empty, ended and titled
    assert _active(store, ghost) == ()                     # empty and ended: the ghost shape


def test_fork_with_an_over_cap_derived_title_is_refused_before_any_child(backend, scope_a):
    """F06: the effective title (here the derived ` #2` of a 100-character parent title) is capped before the child
    exists, on both backends: the refusal, no child record, the parent unchanged."""
    store = backend.open(scope_a)
    parent = _parent(store)
    store.sessions.set_title(parent, "x" * 100)
    before = _snapshot(store, parent)
    child = SessionId("fork-derived-over-cap")
    with pytest.raises(AuthorityRefusal) as info:
        store.sessions.fork_from_turn(parent, child_session_id=child)
    assert info.value.field == "title"
    assert store.sessions.get(child) is None
    assert _snapshot(store, parent) == before


def test_fork_with_a_whitespace_title_takes_the_derived_name(backend, scope_a):
    """F08: the cleaned title decides and is assigned: a whitespace-only title yields the derived name."""
    store = backend.open(scope_a)
    parent = _parent(store)
    child = SessionId("fork-blank-title")
    store.sessions.fork_from_turn(parent, child_session_id=child, title="   ")
    title = store.sessions.get(child).title
    assert title and title.strip()                              # named, never NULL
