"""A /plan, /implement, /learn, /init or /blueprint turn shows the command the user typed, never the prompt it sent (#175929)."""

from types import MethodType
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.implement_prompt import build_implement_prompt
from agent.learn_prompt import build_learn_prompt
from agent.plan_prompt import build_plan_prompt
from gateway.platforms.event import MessageEvent
from gateway.run_inbound import GatewayInboundMixin
from hermes_cli.blueprint_cmd import handle_blueprint_command
from hermes_cli.init_command import build_init_prompt
from tui_gateway import server

_ATTACHED = "\n\n--- Attached Context ---\n\nfile body"

# typed command -> the prompt stored for it, from the real builders
_TURNS = {
    "/plan add a cache\n\nto the image loader": build_plan_prompt("add a cache\n\nto the image loader"),
    "/plan": build_plan_prompt(""),
    "/implement oauth": build_implement_prompt("oauth"),
    "/implement": build_implement_prompt(""),
    "/learn how we deploy the docs": build_learn_prompt("how we deploy the docs") + _ATTACHED,
    "/learn": build_learn_prompt(""),
    "/init keep it short": build_init_prompt("/repo", existing_file="# Repo\nrules", extra="keep it short") + _ATTACHED,
    "/init": build_init_prompt("/repo"),
    "/blueprint morning-brief": handle_blueprint_command("morning-brief").agent_seed,
    "/plan match this\n@image:/m/mock.png": build_plan_prompt("match this").rstrip() + "\n@image:/m/mock.png",
    "/init short\n\n[Image attached at: /m/a.png]\n[screenshot]": build_init_prompt("/repo", extra="short")
    + "\n\n[Image attached at: /m/a.png]\n[screenshot]",
    "@file:notes.md\n\n/learn it\n@image:/m/a.png": "@file:notes.md\n\n" + build_learn_prompt("it") + _ATTACHED
    + "\n@image:/m/a.png",
    "@file:notes.md\n\n/plan from my notes": "@file:notes.md\n\n" + build_plan_prompt("from my notes"),
}


@pytest.mark.parametrize("typed", _TURNS)
def test_every_transcript_shows_the_typed_command(typed):
    from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
    from hermes_cli.web_routers.sessions import _project_for_display

    row = {"role": "user", "content": _TURNS[typed]}
    [page_row] = _project_for_display([row])
    assert page_row["content"] == _TURNS[typed]  # the stored prompt is what the model replays

    assert {
        "Desktop, Webapp": page_row.get("display_content"),
        "TUI": server._history_to_messages([row])[0]["text"],
        "classic shell": _collect_resume_entries([row], {}, str)[0][0][1],
    } == dict.fromkeys(("Desktop, Webapp", "TUI", "classic shell"), typed)


def test_regenerating_a_command_turn_sends_its_prompt_again():
    """A rewind hands back what the transcript shows; the model must still get the prompt."""
    for typed in ("/plan add a cache", "@file:notes.md\n\n/plan from my notes", "/learn how we deploy", "/implement oauth", "/init keep it short", "/blueprint morning-brief"):
        prompt = server._expand_skill_invocation_for_replay(typed, "")
        assert prompt != typed
        assert server._skill_scaffold_projection(prompt) == typed


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["plan", "implement", "learn", "init", "blueprint"])
async def test_a_command_behind_a_file_keeps_the_file(command):
    """Regenerate and Edit send ``@file:… /plan …``; the gateway's prompt must still carry the file."""
    runner = MagicMock(_send_command_ack=AsyncMock(), _handle_blueprint_command=AsyncMock(
        return_value=handle_blueprint_command("morning-brief")))
    runner._hm_quick_command = lambda name: (name, None)
    runner._hm_rewrite_turn_to_prompt = MethodType(GatewayInboundMixin._hm_rewrite_turn_to_prompt, runner)
    event = MessageEvent(text=f"@file:notes.md\n\n/{command} morning-brief")
    await getattr(GatewayInboundMixin, f"_hm_cmd_{command}")(runner, event, None, "key")
    assert event.text.startswith("@file:notes.md\n\n")
    assert server._skill_scaffold_projection(event.text) == f"@file:notes.md\n\n/{command} morning-brief"
