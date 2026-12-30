"""A notification-only gateway turn is muted by ``notification_turn`` alone.

The gateway's turn wiring used to null its own subset of the presentation callbacks on a muted turn
(six of them plus ``thinking_progress``), four names behind the owner's list
(``agent/notification_presentation._PRESENTATION_CALLBACKS``): reasoning, reasoning-started,
tool-generating and reaction stayed live there. The wiring now installs the same sinks whether the
turn is muted or not, and ``notification_turn`` (entered around ``run_conversation``) silences
every one of them.
"""
from __future__ import annotations

from agent.notification_presentation import (
    _FREEFORM_EVENTS,
    _PRESENTATION_CALLBACKS,
    event_presentation_muted,
    notification_turn,
)
from tests.gateway.test_display_null_turn_wiring import _wire


def _sink(fired, name):
    return lambda *a, **k: fired.append(name)


def _wired(muted, fired):
    return _wire({}, ctx_attrs={"mute_notification_reply": muted,
                                "progress_callback": _sink(fired, "tool_progress_callback")},
                 stream_delta_cb=_sink(fired, "stream_delta_callback"),
                 interim_cb=_sink(fired, "interim_assistant_callback"))


def test_wiring_does_not_decide_the_mute():
    """Red before: the muted wiring nulled its own subset, a second mute owner."""
    loud, quiet = vars(_wired(False, [])), vars(_wired(True, []))
    assert {key: loud[key] is None for key in loud} == {key: quiet[key] is None for key in quiet}
    assert "thinking_progress" not in quiet  # written by the wiring, read by nothing


def test_a_muted_gateway_turn_fires_no_presentation_callback_and_restores_after():
    fired = []
    agent = _wired(True, fired)
    for name in _PRESENTATION_CALLBACKS:  # every sink a surface may install, incl. the four the subset missed
        if getattr(agent, name, None) is None:
            setattr(agent, name, _sink(fired, name))
    installed = {name: getattr(agent, name) for name in _PRESENTATION_CALLBACKS}
    with notification_turn(agent, muted=True, session_id="s"):
        for name in _PRESENTATION_CALLBACKS:
            callback = getattr(agent, name)
            if callback is not None:
                callback("x")
        assert all(event_presentation_muted(event, "s") for event in _FREEFORM_EVENTS)
    assert fired == []
    assert {name: getattr(agent, name) for name in _PRESENTATION_CALLBACKS} == installed
    assert not any(event_presentation_muted(event, "s") for event in _FREEFORM_EVENTS)


def test_an_unmuted_turn_keeps_its_sinks_live():
    fired = []
    agent = _wired(False, fired)
    with notification_turn(agent, muted=False, session_id="s"):
        agent.stream_delta_callback("hi")
        agent.tool_progress_callback("tool.started", "x")
    assert fired == ["stream_delta_callback", "tool_progress_callback"]
