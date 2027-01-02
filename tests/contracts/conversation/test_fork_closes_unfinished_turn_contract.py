"""Contract: forking past an unfinished turn closes it in the CHILD copy through the one call site; the parent
is byte-identical in every case. One test per shape the design enumerated (F1, U1, U2, U3, U4, the partial
batch, the user-only tail), built through the real append verbs and read back through the transcript verbs."""

from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
import json

import pytest

from agent.agent_runtime_helpers_placeholders import _INTERRUPTED_PLACEHOLDER
from persistence import AuthorityRefusal, SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from session_rules.recovery import is_projected_orphan
from session_rules.turns import _DB_PERSISTED_MARKER, repair_message_sequence

T0 = datetime(2026, 1, 1, tzinfo=UTC).timestamp()


def _call(cid, name="read_file"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}


def _rows(sid, *roles_content):
    out = []
    for n, (role, content) in enumerate(roles_content):
        row = NewMessage(role=role, content=content, timestamp=T0 + n)
        out.append(row)
    return out


def _hidden_closure():
    """The row the interrupted-turn call site appends for a raw tool tail (the shape read from a real store)."""
    return NewMessage(role="assistant", content="", api_content=_INTERRUPTED_PLACEHOLDER, display_kind="hidden",
                      finish_reason="interrupted", display_metadata={"interrupted": True})


SHAPES = {
    "F1": [NewMessage(role="user", content="look", timestamp=T0),
           NewMessage(role="assistant", content="checking", tool_calls=(_call("c1"),), timestamp=T0 + 1),
           NewMessage(role="tool", content="file", tool_call_id="c1", tool_name="read_file", timestamp=T0 + 2),
           NewMessage(role="assistant", content="done", timestamp=T0 + 3)],
    "U1": [NewMessage(role="user", content="look", timestamp=T0),
           NewMessage(role="assistant", content="checking", tool_calls=(_call("c2", "write_file"),), timestamp=T0 + 1)],
    "U2": [NewMessage(role="user", content="look", timestamp=T0),
           NewMessage(role="assistant", content="checking", tool_calls=(_call("c3"),), timestamp=T0 + 1),
           NewMessage(role="tool", content="file", tool_call_id="c3", tool_name="read_file", timestamp=T0 + 2)],
    "U3": [NewMessage(role="user", content="look", timestamp=T0),
           NewMessage(role="assistant", content="partial", finish_reason="interrupted", display_metadata={"interrupted": True}, timestamp=T0 + 1)],
    "U4": [NewMessage(role="user", content="look", timestamp=T0),
           _hidden_closure()],
    "partial": [NewMessage(role="user", content="look", timestamp=T0),
                NewMessage(role="assistant", content="checking", tool_calls=(_call("a"), _call("b", "write_file")), timestamp=T0 + 1),
                NewMessage(role="tool", content="a done", tool_call_id="a", tool_name="read_file", timestamp=T0 + 2)],
    "user_only": [NewMessage(role="user", content="look", timestamp=T0)],
}
TOOL_TAILED = {"U2", "partial"}


def _parent(store, shape):
    sid = SessionId(f"closes-{shape}")
    store.sessions.create(NewSession(session_id=sid, source="cli"))
    store.messages.append_batch(sid, SHAPES[shape])
    return sid


def _fingerprint(store, sid):
    """Every column of every row plus the session record: the parent's byte identity."""
    rows = [asdict(row) for row in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))]
    return hashlib.sha256(json.dumps([rows, asdict(store.sessions.get(sid))], sort_keys=True, default=str).encode()).hexdigest()


def _child_tail(store, child):
    return store.messages.read_transcript(child, TranscriptRead(view=TranscriptView.ALL))[-1]


def _projected(store, sid):
    """The dicts the request path hands the repair pass (every row born durable), repaired in place by the pass
    the request path runs; the count is the projected orphan-recovery notices."""
    dicts = [{**{k: getattr(row, k) for k in ("role", "content", "tool_calls", "tool_call_id", "tool_name", "api_content",
                                            "display_kind", "finish_reason", "display_metadata", "timestamp")},
              _DB_PERSISTED_MARKER: True}
             for row in store.messages.read_transcript(sid, TranscriptRead(view=TranscriptView.ALL))]
    repair_message_sequence(None, dicts, store_read=True)
    return dicts, sum(1 for m in dicts if is_projected_orphan(m))


def _unanswered(projected):
    """Tool call ids on assistant rows that no tool row answers in the projected messages."""
    answered = {m.get("tool_call_id") for m in projected if m.get("role") == "tool"}
    return [call.get("id") for m in projected if m.get("role") == "assistant" for call in (m.get("tool_calls") or ())
            if call.get("id") not in answered]


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_fork_closes_an_unfinished_turn_in_the_child_only(backend, scope_a, shape):
    store = backend.open(scope_a)
    parent = _parent(store, shape)
    before = _fingerprint(store, parent)
    prefix = [(row.role, row.content) for row in store.messages.read_transcript(parent, TranscriptRead(view=TranscriptView.ALL))]

    if shape in TOOL_TAILED:
        # CONTRACT: a raw tool tail needs its closure row; without it the store refuses and writes nothing.
        with pytest.raises(AuthorityRefusal):
            store.sessions.fork_from_turn(parent, child_session_id=SessionId("never-written"))
        assert store.sessions.get(SessionId("never-written")) is None
        result = store.sessions.fork_from_turn(parent, child_session_id=SessionId("child"), closure_rows=[_hidden_closure()])
        assert len(result.closure_row_ids) == 1
        assert result.copied_rows == len(prefix)
    else:
        # CONTRACT: a finished, already-closed, unanswered-call or user-only tail appends nothing.
        result = store.sessions.fork_from_turn(parent, child_session_id=SessionId("child"))
        assert result.closure_row_ids == ()

    child = SessionId("child")
    rows = store.messages.read_transcript(child, TranscriptRead(view=TranscriptView.ALL))
    assert [(row.role, row.content) for row in rows[:len(prefix)]] == prefix
    if shape in TOOL_TAILED:
        tail = _child_tail(store, child)
        # CONTRACT: the closure row is the hidden, interrupted row the call site writes, model-visible through api_content.
        assert (tail.display_kind, tail.finish_reason, tail.api_content) == ("hidden", "interrupted", _INTERRUPTED_PLACEHOLDER)
        assert len(rows) == len(prefix) + 1
    else:
        assert len(rows) == len(prefix)
    # CONTRACT: the parent's rows and session row are byte-identical.
    assert _fingerprint(store, parent) == before

    if shape == "U1":
        # CONTRACT: U1 is copied verbatim; the store-read repair pass projects an orphan-recovery notice for the
        # unanswered call, so the child's next request is well-formed without a stored closure row.
        projected, notices = _projected(store, child)
        assert notices >= 1 and _unanswered(projected) == []
    if shape == "partial":
        projected, notices = _projected(store, child)
        assert notices >= 1 and _unanswered(projected) == []  # the unanswered call "b" is projected too
