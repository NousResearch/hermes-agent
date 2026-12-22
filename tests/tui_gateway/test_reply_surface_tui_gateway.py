"""The tui_gateway path stages the interface-switch note from the turn's client surface (#174473).

The canonical gateway projects the committed turn surface onto ``agent._reply_surface``
(``gateway.session_surface.arm_surface_turn``); the legacy handler path never set the attribute,
so a desktop-sourced session continued in the TUI kept the stored ``Platform: desktop`` prompt
with no correction and an inert-tools note that only fired after a same-process desktop rebuild.
"""

import types

from agent.surface_switch import _SURFACE_NAME_END, _SURFACE_SWITCH_NOTE_PREFIX, stage_turn_reply_surface
from tui_gateway import server

PROMPT = (
    "SYSTEM PROMPT BODY\n\nConversation started: Monday, December 22, 2026\n"
    "Model: test-model\nProvider: openrouter\nPlatform: desktop"
)


def _agent(platform):
    return types.SimpleNamespace(platform=platform, session_id="s1")


def test_a_desktop_sourced_session_continued_in_the_tui_gets_the_switch_note():
    agent = _agent("desktop")
    server._stage_reply_surface(agent, {"client_surface": "tui"})

    assert agent._reply_surface == "tui"
    stage_turn_reply_surface(agent, PROMPT, [])
    assert agent._surface_switch_note.startswith(f"{_SURFACE_SWITCH_NOTE_PREFIX}tui{_SURFACE_NAME_END}")
    assert agent._reply_surface is None


def test_a_tui_sourced_session_continued_in_desktop_gets_the_switch_note():
    agent = _agent("tui")
    server._stage_reply_surface(agent, {"client_surface": "desktop"})

    assert agent._reply_surface == "desktop"
    stage_turn_reply_surface(agent, PROMPT.replace("Platform: desktop", "Platform: tui"), [])
    assert agent._surface_switch_note.startswith(f"{_SURFACE_SWITCH_NOTE_PREFIX}desktop{_SURFACE_NAME_END}")
    assert agent._surface_switch_note != ""


def test_same_surface_or_unreported_surface_stages_nothing():
    for platform in ("desktop", "tui"):
        prompt = PROMPT if platform == "desktop" else PROMPT.replace("Platform: desktop", "Platform: tui")
        for surface in ("", platform):
            agent = _agent(platform)
            server._stage_reply_surface(agent, {"client_surface": surface})

            assert agent._reply_surface == platform
            stage_turn_reply_surface(agent, prompt, [])
            assert getattr(agent, "_surface_switch_note", "") == ""


def test_hud_and_voice_live_supply_their_own_note():
    for surface in ("hud", "voice-live"):
        agent = _agent("desktop")
        server._stage_reply_surface(agent, {"client_surface": surface})

        assert agent._reply_surface == ""


def test_a_non_reply_surface_platform_never_arms_the_note():
    agent = _agent("acp")
    server._stage_reply_surface(agent, {"client_surface": "tui"})

    assert agent._reply_surface is None
