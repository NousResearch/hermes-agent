"""A stale contender only crosses a context boundary on confirmed adoption."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.compaction import conversation_compression_recovery as recovery


@pytest.mark.parametrize("confirmed_tip", ["child", "successor"])
def test_guard_reset_requires_confirmed_child(monkeypatch, confirmed_tip):
    messages = [{"role": "user", "content": "compacted tail"}]
    tips = iter(["child", confirmed_tip])

    class DB:
        def get_compression_tip(self, sid):
            return next(tips)

        def get_session(self, sid):
            return {"ended_at": None}

        def get_messages_as_conversation(self, sid):
            return messages

    monkeypatch.setattr(recovery, "_rebind_session_context", Mock())
    monkeypatch.setattr(recovery, "_hand_off_session_segment", Mock())
    agent = SimpleNamespace(session_id="parent", context_compressor=None, _memory_manager=Mock())
    resets = []
    agent._tool_guardrails = SimpleNamespace(reset_after_context_boundary=lambda: resets.append(agent.session_id))
    result = recovery._adopt_live_compression_child(agent, DB(), "parent")
    if confirmed_tip == "child":
        assert result is messages
        assert resets == ["child"]
        agent._memory_manager.on_session_switch.assert_called_once_with(
            "child", parent_session_id="parent", reset=False, reason="compression"
        )
    else:
        assert result is None
        assert agent.session_id == "parent"
        assert resets == []
        agent._memory_manager.on_session_switch.assert_not_called()
