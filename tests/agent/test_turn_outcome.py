import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.agent_runtime_helpers_placeholders import _INTERRUPTED_PLACEHOLDER
from agent.context_compressor import _DB_PERSISTED_MARKER
from agent.turn_outcome import settle_terminal_turn
from agent.turn_recovery import interruptible_backoff_sleep
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize(("partial", "cause", "reason", "pending"), [
    ("", "explicit stop requested", "user_stop", None),
    ("The first part of the reply.", "watchdog", "system_interrupt", "Use fractions\nAdd an example"),
])
def test_interrupt_during_backoff_keeps_partial_and_tool_alternation(partial, cause, reason, pending):
    agent = SimpleNamespace(
        _interrupt_requested=True,
        _tool_interrupt_reason=cause,
        _hard_interrupt_requested=SimpleNamespace(is_set=lambda: reason == "user_stop"),
        _drain_pending_steer=Mock(return_value=pending),
        _drop_trailing_empty_response_scaffolding=Mock(),
        _current_streamed_assistant_text=partial,
        _strip_think_blocks=lambda text: text,
        _persist_session=Mock(),
        clear_interrupt=Mock(),
        _vprint=Mock(),
        log_prefix="",
    )
    messages = [
        {"role": "user", "content": "Please help"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "content": "Tool result", "tool_call_id": "call-1"},
    ]
    result = interruptible_backoff_sleep(
        agent, 30, None, messages=messages, conversation_history=[], api_call_count=1,
        abort_message="Cancelled during retry.", interrupt_text="Interrupted during API retry.",
        activity_label="retry",
    )
    assert result["interrupted"] is True
    assert result["interruption_reason"] == reason
    assert result.get("pending_steer") == pending
    assert result["final_response"] == partial
    assert "Interrupted during API retry" not in json.dumps(messages)
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"] == partial
    if not partial:
        assert messages[-1]["display_kind"] == "hidden"
        assert messages[-1]["api_content"] == _INTERRUPTED_PLACEHOLDER
    agent._persist_session.assert_called_once_with(messages, [])
    if pending:
        agent.clear_interrupt.assert_called_once_with()
    else:
        agent.clear_interrupt.assert_called_once_with(hard_cancel=True)
        agent._drain_pending_steer.assert_not_called()


def test_terminal_outcome_is_durable_and_does_not_replace_existing_metadata(tmp_path, monkeypatch):
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "chat", "web")

    def append(role, content, **fields):
        return db.messages.append("chat", NewMessage.from_live({"role": role, "content": content, **fields}))

    user_id = append("user", "Please help")
    steer_id = append("user", "Make it shorter")
    reply_id = append("assistant", "Partial reply", display_metadata={"other": "value"})
    hidden_id = append("assistant", "", display_kind="hidden")
    rows = [
        {"role": role, "_row_id": row_id, _DB_PERSISTED_MARKER: True, **extra}
        for role, row_id, extra in [
            ("user", user_id, {}),
            ("user", steer_id, {}),
            ("assistant", reply_id, {}),
            ("assistant", hidden_id, {"display_kind": "hidden"}),
        ]
    ]
    agent = SimpleNamespace(session_id="chat", persistence=db, _session_db=db)
    report = Mock()
    monkeypatch.setattr("agent.turn_outcome.report_terminal_turn", report)
    result = {
        "messages": rows, "current_turn_user_idx": 0,
        "interrupted": True, "interruption_reason": "user_stop",
    }
    settle_terminal_turn(agent, result, "turn-one")
    outcome = {"id": "turn-one", "status": "interrupted", "reason": "user_stop"}
    assert result["terminal"] == outcome
    assert result["terminal_row_id"] == reply_id
    assert db.messages.read_transcript("chat")[2].as_wire_row()["display_metadata"] == {"other": "value", "turn_outcome": outcome}
    assert db.messages.set_turn_outcome("chat", reply_id, {
        "id": "turn-one", "status": "complete", "reason": "completed",
    }) == outcome
    assert db.messages.set_turn_outcome("chat", reply_id, {
        "id": "an-unrelated-turn", "status": "complete", "reason": "completed",
    }) is None
    report.assert_called_once_with(agent, outcome, None)
    db.close()
