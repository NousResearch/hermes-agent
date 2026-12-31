"""``tool.output_risk`` on a gateway-owned local viewer turn.

The TUI sidecar projects the risk metadata ``agent/tool_executor.py`` fires as ``tool.output_risk``
(``tui_gateway/tool_progress._progress_output_risk``), but ``publish_progress`` only forwarded
``subagent.*`` / ``tool.progress`` / ``reasoning.available`` / the MoA events, so Desktop lost the
prompt-injection / secret badge on the tool row.
"""
from __future__ import annotations

from types import SimpleNamespace

from gateway.config import Platform
from tests.gateway.test_local_viewer_events_turn import _turn


def _publish(published, *, name="terminal", reasoning=False, **kwargs):
    from gateway import local_viewer_events
    live = SimpleNamespace(tool_progress_mode=None, show_reasoning=reasoning)
    local_viewer_events.publish_progress(_turn(Platform.LOCAL, published, live=live), "tool.output_risk",
                                         name, None, kwargs)
    return published


def test_local_viewer_turn_gets_the_risk_badge_payload_with_reasoning_hidden():
    published = _publish(
        [], reasoning=False, tool_call_id="call-1",
        risk_metadata={"risk": "high", "findings": ["ignore previous instructions"], "redacted": True},
    )
    assert published == [("tool.output_risk", {
        "tool_id": "call-1", "name": "terminal", "risk": "high",
        "findings": ["ignore previous instructions"], "redacted": True,
    })]
    from tui_gateway.contracts.registry import EVENTS
    EVENTS["tool.output_risk"].payload.model_validate(published[0][1])


def test_progress_without_usable_risk_metadata_publishes_nothing():
    assert _publish([]) == []
    assert _publish([], risk_metadata="high") == []
