"""get_messages_as_conversation(repair_alternation=True): heal durable
alternation violations at the restore boundary.

A turn that persists a user row but no assistant row (e.g. its reply was
suppressed, or two concurrent turns interleaved their flushes) leaves a
``user;user`` pair in state.db. Without repair at restore, the defensive
pre-request ``repair_message_sequence`` re-fires on EVERY request for the
rest of the session's life, because it mutates only the per-request list.

Default (``repair_alternation=False``) must stay verbatim: inspection and
export consumers (trace upload, context guard) read the transcript as-is.
"""

import pytest

from persistence.sqlite.conversation._store.messages import append_message, get_messages_as_conversation
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture()
def holder(backend, scope_a):
    return backend.open(scope_a).holder()


def _seed_wedged_session(holder, session_id="s1"):
    """assistant → user → user (no assistant row between): the durable wedge."""
    create_session(holder, session_id, "system prompt")
    append_message(holder, session_id=session_id, role="user", content="first ask")
    append_message(holder, session_id=session_id, role="assistant", content="first reply")
    append_message(holder, session_id=session_id, role="user", content="unanswered turn")
    append_message(holder, session_id=session_id, role="user", content="next turn")
    append_message(holder, session_id=session_id, role="assistant", content="next reply")


def test_repair_alternation_merges_user_pair(holder):
    _seed_wedged_session(holder)
    messages = get_messages_as_conversation(holder, "s1", repair_alternation=True)
    roles = [m["role"] for m in messages]
    assert roles == ["user", "assistant", "user", "assistant"]
    # Both user texts survive, merged in order: no user input is lost.
    merged = messages[2]["content"]
    assert "unanswered turn" in merged and "next turn" in merged
    assert merged.index("unanswered turn") < merged.index("next turn")


def test_repaired_load_is_stable_under_prerequest_repair(holder):
    """The restored list must yield ZERO further repairs: this is the whole
    point: the pre-request defensive repair stops firing every turn."""
    from session_rules.turns import repair_message_sequence

    _seed_wedged_session(holder)
    messages = get_messages_as_conversation(holder, "s1", repair_alternation=True)
    assert repair_message_sequence(None, messages) == 0


def _stored_batch(holder, session_id, *, sent_at=(), row=None):
    """One turn with three parallel calls; ``row`` (default: a ``hermes send`` mirror) is stored ahead of the
    results whose positions are in ``sent_at``. Returns what the next turn loads."""
    tools = ("terminal", "terminal", "read_file")
    create_session(holder, session_id, "telegram")
    append_message(holder, session_id=session_id, role="user", content="look at three things")
    append_message(holder, session_id=session_id, role="assistant", content="", finish_reason="tool_calls", tool_calls=[
        {"id": f"call_{n}", "type": "function", "function": {"name": tool, "arguments": "{}"}}
        for n, tool in enumerate(tools)])
    for n, tool in enumerate(tools):
        if n in sent_at:
            append_message(holder, session_id=session_id, **(row or {"role": "assistant", "content": f"sent {n}"}))
        append_message(holder, session_id=session_id, role="tool", content=f"RESULT {n}",
                       tool_call_id=f"call_{n}", tool_name=tool)
    append_message(holder, session_id=session_id, role="assistant", content="all fine", finish_reason="stop")
    return get_messages_as_conversation(holder, session_id, repair_alternation=True)


def _wire(messages):
    return [(m["role"], m["content"], [c["id"] for c in m.get("tool_calls") or ()], m.get("tool_call_id"))
            for m in messages]


@pytest.mark.parametrize("sent_at", [(0,), (1,), (2,), (0, 1, 2)])
def test_a_message_sent_during_a_tool_batch_hides_no_saved_result(holder, sent_at):
    """The next turn replays the batch byte for byte as the running turn sent it (so the prompt cache still
    matches), with the sent text behind it."""
    from session_rules.turns import repair_message_sequence

    undisturbed = _wire(_stored_batch(holder, "undisturbed"))
    loaded = _stored_batch(holder, "sent", sent_at=sent_at)
    assert _wire(loaded)[:-1] == undisturbed[:-1]
    assert loaded[-1]["role"] == "assistant"
    assert loaded[-1]["content"] == "\n".join([*(f"sent {n}" for n in sent_at), "all fine"])
    assert repair_message_sequence(None, loaded) == 0


def test_a_result_stored_after_the_models_own_reply_stays_unpaired(holder):
    """A row with a finish reason is the model speaking: it answered without the result, so replay keeps saying so."""
    loaded = _stored_batch(holder, "moved-on", sent_at=(2,), row={
        "role": "assistant", "content": "moving on", "finish_reason": "stop"})
    assert [m["content"] for m in loaded if m["role"] == "tool"] == ["RESULT 0", "RESULT 1"]
