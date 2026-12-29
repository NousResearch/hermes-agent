"""Tests for the built-in /plan command (formerly the bundled `plan` skill).

Covers the shared prompt builder (agent.plan_prompt.build_plan_prompt) and the
registry wiring that makes /plan a first-class command on every surface —
CLI, gateway messengers, and TUI. The skill-to-builtin move exists precisely
so /plan survives the Telegram/Discord command-menu caps that trimmed it as
an alphabetical skill entry.
"""

import pytest

from agent.plan_prompt import build_plan_prompt

class TestBuildPlanPrompt:
    def test_task_is_included_verbatim(self):
        task = "migrate the auth provider to OIDC with zero downtime"
        prompt = build_plan_prompt(task)
        assert task in prompt

class TestPlanRegistryWiring:
    def test_plan_is_registered_and_resolves(self):
        from hermes_cli.commands import resolve_command

        cmd = resolve_command("plan")
        assert cmd is not None
        assert cmd.name == "plan"


@pytest.mark.asyncio
async def test_implement_leaves_the_plan_file_to_the_agent_on_every_surface(tmp_path, monkeypatch):
    """The process handling /implement may not be where the session works (CLI client, ssh backend, a `cd`
    since launch), so a plan it can see on its own disk must never become the plan that runs."""
    import queue
    from types import MethodType, SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from gateway.platforms.event import MessageEvent
    from gateway.run_inbound import GatewayInboundMixin
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    from tui_gateway import server

    plans = tmp_path / ".hermes" / "plans"
    plans.mkdir(parents=True)
    (plans / "2026-11-16_090000-billing.md").write_text("WRONG-DIRECTORY-PLAN", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    cli = SimpleNamespace(_pending_input=queue.Queue())
    cli._queue_prompt_turn = MethodType(CLICommandsMixin._queue_prompt_turn, cli)
    CLICommandsMixin._handle_implement_command(cli, "/implement billing")

    runner = MagicMock(_send_command_ack=AsyncMock())
    runner._hm_quick_command = lambda name: (name, None)
    runner._hm_rewrite_turn_to_prompt = MethodType(GatewayInboundMixin._hm_rewrite_turn_to_prompt, runner)
    event = MessageEvent(text="/implement billing")
    await GatewayInboundMixin._hm_cmd_implement(runner, event, None, "key")

    session = {"session_key": "tui:1", "cwd": str(tmp_path)}
    reply = server._SLASH_BUILTINS["implement"]("1", {}, session, "implement", "billing")

    for prompt in (str(cli._pending_input.get_nowait()), event.text, reply["result"]["message"]):
        assert "WRONG-DIRECTORY-PLAN" not in prompt
        assert "\nbilling\n" in prompt and "with your file tools" in prompt
        assert "NOT approved" in prompt  # a plan found by searching the shared folder needs a yes first


@pytest.mark.asyncio
async def test_a_quick_command_named_implement_runs_without_a_plan_ack():
    """Messaging runs the user's own quick command after the built-in, so the built-in must not announce a plan."""
    from unittest.mock import AsyncMock, MagicMock

    from gateway.platforms.event import MessageEvent
    from gateway.run_inbound import GatewayInboundMixin

    runner = MagicMock(_hm_rewrite_turn_to_prompt=AsyncMock(return_value=(False, None)))  # sends the ack
    runner._hm_quick_command = lambda name: (name, {"type": "exec", "command": "true"})
    event = MessageEvent(text="/implement oauth")
    assert await GatewayInboundMixin._hm_cmd_implement(runner, event, None, "key") == (False, None)
    runner._hm_rewrite_turn_to_prompt.assert_not_awaited()
