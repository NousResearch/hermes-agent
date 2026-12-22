"""agent.reasoning_effort.result_effort_fields — the turn's resolved effort for the footer."""

from __future__ import annotations

from agent.reasoning_effort import result_effort_fields


class _Agent:
    def __init__(self, reasoning_config):
        self.reasoning_config = reasoning_config


def test_resolved_effort_is_reported():
    assert result_effort_fields(_Agent({"enabled": True, "effort": "high"})) == {"reasoning_effort": "high"}


def test_disabled_thinking_reports_none():
    """Explicitly disabled thinking is a real state, distinct from unset."""
    assert result_effort_fields(_Agent({"enabled": False})) == {"reasoning_effort": "none"}


def test_unset_effort_reports_none_value():
    """No effort configured (provider default) leaves the footer field skipped."""
    assert result_effort_fields(_Agent(None)) == {"reasoning_effort": None}
    assert result_effort_fields(_Agent({})) == {"reasoning_effort": None}
    assert result_effort_fields(_Agent({"enabled": True})) == {"reasoning_effort": None}


def test_effort_is_normalized():
    assert result_effort_fields(_Agent({"enabled": True, "effort": "  High "})) == {"reasoning_effort": "high"}
