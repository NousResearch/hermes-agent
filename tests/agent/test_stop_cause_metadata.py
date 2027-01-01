"""The row closing an interrupted turn names who stopped it, so a reopened chat never says
"you stopped" for a restart or a watchdog."""
import threading
from types import SimpleNamespace

import pytest

from agent.interrupt_control import _REASON_GATEWAY_SHUTDOWN, _REASON_HARD_STOP, _REASON_NEW_MESSAGE, _REASON_USER_INTERRUPT, stopped_display_metadata
from agent.message_sanitization import close_interrupted_tool_sequence
from run_agent import AIAgent


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        (_REASON_HARD_STOP, {"interrupted": True}),
        (_REASON_USER_INTERRUPT, {"interrupted": True}),
        (None, {"interrupted": True}),
        (_REASON_NEW_MESSAGE, {"interrupted": True}),
        (_REASON_GATEWAY_SHUTDOWN, {"interrupted": True, "stop_cause": "gateway_shutdown"}),
        ("turn liveness watchdog", {"interrupted": True, "stop_cause": "turn_liveness_watchdog"}),
    ],
)
def test_stopped_row_names_who_stopped_the_turn(reason, expected):
    agent = SimpleNamespace(_tool_interrupt_reason=reason)
    messages = [{"role": "tool", "tool_call_id": "c1", "content": "partial"}]

    assert close_interrupted_tool_sequence(messages, "", stopped=stopped_display_metadata(agent))
    assert messages[-1]["display_metadata"] == expected
    assert messages[-1]["finish_reason"] == "interrupted"


def test_a_watchdog_after_the_users_stop_does_not_take_the_credit():
    agent = object.__new__(AIAgent)
    agent._execution_thread_id = None
    agent._active_children, agent._active_children_lock = [], threading.Lock()
    agent.quiet_mode = True
    agent.interrupt(hard_cancel=True)
    agent.interrupt("stalled", hard_cancel=True, tool_reason="turn liveness watchdog")

    assert stopped_display_metadata(agent) == {"interrupted": True}
