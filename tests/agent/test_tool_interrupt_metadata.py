"""Interrupted tool results carry a typed display reason as well as legacy text."""
from types import SimpleNamespace

import pytest

from agent.tool_executor import _append_skipped_tool_results


@pytest.mark.parametrize(
    ("reason", "expected_reason", "legacy_text"),
    [
        ("user interrupt", "user_interrupt", "User interrupt"),
        ("user sent a new message", "user_message", "User sent a new message"),
        ("gateway shutdown", "gateway_shutdown", "Turn aborted — gateway shutdown"),
        ("turn liveness watchdog", "turn_liveness_watchdog", "Turn aborted — turn liveness watchdog"),
    ],
)
def test_skipped_tool_result_keeps_structured_reason_and_legacy_content(reason, expected_reason, legacy_text):
    agent = SimpleNamespace(_tool_interrupt_reason=reason)
    messages = []
    calls = [SimpleNamespace(function=SimpleNamespace(name="terminal"), id="call-1")]

    assert _append_skipped_tool_results(
        agent,
        messages,
        calls,
        "default",
        content=f"[Tool execution cancelled — {{name}} was skipped. {legacy_text}]",
    )

    assert messages[0]["role"] == "tool"
    assert messages[0]["content"].endswith(legacy_text + "]")
    assert messages[0]["display_metadata"]["tool_execution"] == {
        "status": "skipped",
        "reason": expected_reason,
        "started": False,
    }


def test_unknown_interrupt_reason_uses_safe_structured_fallback():
    agent = SimpleNamespace(_tool_interrupt_reason=None)
    messages = []
    calls = [SimpleNamespace(function=SimpleNamespace(name="web_search"), id="call-2")]

    _append_skipped_tool_results(
        agent,
        messages,
        calls,
        "default",
        content="[Tool execution cancelled — {name} was skipped. Turn interrupted]",
    )

    assert messages[0]["display_metadata"]["tool_execution"] == {
        "status": "skipped",
        "reason": "unknown",
        "started": False,
    }
