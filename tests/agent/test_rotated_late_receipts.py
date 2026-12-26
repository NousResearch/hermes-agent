"""A receipt arriving at the retained boundary must travel with its call, even under an alias."""

import sqlite3

import pytest

from tests.agent.test_conversation_compression_manual import (
    _compress_here, _exchanges, _resume, _stored_agent, conversation, seed_messages, session_db as _stored_chat,
)


stored_chat = _stored_chat


@pytest.mark.parametrize("rollback", [False, True])
@pytest.mark.parametrize(("call_id", "receipt_id"), [("call_A", "call_A"), ("call_A|fc_A", "call_A"), ("call_A", "fc_A")])
def test_late_result_replaces_the_retained_interruption_notice(stored_chat, tmp_path, call_id, receipt_id, rollback):
    session_db = stored_chat
    agent, _ = _stored_agent(session_db, _exchanges(15))
    agent.compression_in_place = False
    call = {"id": call_id, "response_item_id": "fc_A", "type": "function",
            "function": {"name": "terminal", "arguments": '{"command":"pwd"}'}}
    seed_messages(session_db, "sid", {"role": "user", "content": "retained request"},
                  {"role": "assistant", "content": "checking", "tool_calls": [call]})
    held = _resume(session_db, "sid")[0]
    assert any(m.get("_projected_orphan") for m in held)
    seed_messages(session_db, "sid", {"role": "tool", "tool_name": "terminal", "tool_call_id": receipt_id,
                                      "content": "confirmed result"}, {"role": "user", "content": "later request"})
    if rollback:
        conn = sqlite3.connect(tmp_path / "state.db")
        try:
            conn.execute("CREATE TRIGGER no_child BEFORE INSERT ON sessions WHEN NEW.parent_session_id IS NOT NULL "
                         "BEGIN SELECT RAISE(ABORT, 'publication refused'); END")
            conn.commit()
        finally:
            conn.close()
    result = _compress_here(agent, held, 1)
    assert (agent.session_id == "sid") == rollback
    for rows in (result.after_messages, _resume(session_db, agent.session_id)[0]):
        assert sum(len(m.get("tool_calls") or ()) for m in rows) == 1
        assert sum(m.get("content") == "confirmed result" for m in rows) == 1
        assert sum(m.get("content") == "later request" for m in rows) == 1
        assert not any(m.get("_projected_orphan") for m in rows)


def _call(call_id):
    return {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": f'{{"c":"{call_id}"}}'}}


def _receipt(call_id, text):
    return {"role": "tool", "tool_name": "terminal", "tool_call_id": call_id, "content": text}


@pytest.mark.parametrize("case", ["receipt_after_late_turn", "one_of_two_merged_calls_answered"])
def test_rotation_never_drops_a_late_receipt_or_an_interrupted_call(stored_chat, case):
    session_db = stored_chat
    agent, _ = _stored_agent(session_db, _exchanges(15))
    agent.compression_in_place = False
    split = case == "one_of_two_merged_calls_answered"
    calls = [_call("call_A"), _call("call_B")] if split else [_call("call_A")]
    assistants = ([{"role": "assistant", "content": "first", "tool_calls": calls[:1]},
                   {"role": "assistant", "content": "second", "tool_calls": calls[1:]}] if split
                  else [{"role": "assistant", "content": "checking", "tool_calls": calls}])
    seed_messages(session_db, "sid", {"role": "user", "content": "retained request"}, *assistants)
    held = _resume(session_db, "sid")[0]
    late = ([_receipt("call_A", "confirmed result")] if split
            else [{"role": "user", "content": "later request"}, _receipt("call_A", "confirmed result")])
    seed_messages(session_db, "sid", *late)
    result = _compress_here(agent, held, 1)
    for rows in (result.after_messages, _resume(session_db, agent.session_id)[0]):
        ids = {c.get("id") for m in rows for c in m.get("tool_calls") or ()}
        assert {"call_A", "call_B"} & ids == {c["id"] for c in calls}
        if split:
            assert sum(m.get("content") == "confirmed result" for m in rows) == 1
            assert [m.get("tool_call_id") for m in rows if m.get("_projected_orphan")] == ["call_B"]
    # Whichever cut is taken, the open chat and the child keep the late result as a row.
    for rows in (result.after_messages, conversation(session_db, agent.session_id)):
        assert sum(m.get("content") == "confirmed result" for m in rows) >= 1
