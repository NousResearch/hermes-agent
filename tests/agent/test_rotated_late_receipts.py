"""A receipt arriving at the retained boundary must travel with its call, even under an alias."""

import sqlite3

import pytest

from tests.agent.test_conversation_compression_manual import (
    _compress_here, _exchanges, _resume, _stored_agent, seed_messages, session_db as _stored_chat,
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
