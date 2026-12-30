"""``command:<name>`` hooks and the slash access gate judge the command that will really run."""

from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_slash_access_dispatch import _make_event, _make_runner, _make_source


def _plugin(monkeypatch, name):
    from hermes_cli import plugins
    ran = []
    monkeypatch.setattr(plugins, "get_plugin_commands", lambda: {name: {"description": "probe"}})
    monkeypatch.setattr(plugins, "get_plugin_command_handler",
                        lambda n: (lambda raw: ran.append(raw) or "PLUGIN-RAN") if n == name else None)
    return ran


def _hook(runner, on, decision):
    async def emit_collect(event_type, _ctx):
        return [decision] if event_type == f"command:{on}" else []
    runner.hooks.emit_collect = AsyncMock(side_effect=emit_collect)


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", ["my-cmd", "my_cmd"])
@pytest.mark.parametrize("typed", ["/my-cmd now", "/my_cmd now"])
async def test_a_plugin_commands_deny_hook_fires_under_either_separator(monkeypatch, registered, typed):
    ran = _plugin(monkeypatch, registered)
    runner = _make_runner()
    _hook(runner, registered, {"decision": "deny", "message": "HOOK-DENIED"})

    assert await runner._handle_message(_make_event(typed, _make_source())) == "HOOK-DENIED"
    assert ran == []


@pytest.mark.asyncio
@pytest.mark.parametrize("quick, plugin", [("my_cmd", "my-cmd"), ("my-cmd", "my_cmd")])
@pytest.mark.parametrize("typed", ["/my_cmd", "/my-cmd", "/go"])
async def test_a_quick_command_is_judged_by_its_own_name_beside_a_plugin_command(monkeypatch, quick, plugin, typed):
    """The quick command runs for either spelling and through the alias ``/go``: the plugin's hook and grant stay out."""
    ran = _plugin(monkeypatch, plugin)
    runner = _make_runner(platform_extra={"allow_admin_from": ["111"], "user_allowed_commands": [quick]})
    runner.config.quick_commands = {quick: {"type": "exec", "command": "printf QUICK-RAN"},
                                    "go": {"type": "alias", "target": f"/{plugin}"}}
    _hook(runner, plugin, {"decision": "deny", "message": "HOOK-DENIED"})

    assert await runner._handle_message(_make_event(typed, _make_source(user_id="999"))) == "QUICK-RAN"
    assert ran == []


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed, reply", [(["compose"], "QUICK-RAN"), ([], "/compose is admin-only here")])
async def test_a_hook_rewrite_to_a_quick_command_is_judged_by_its_own_name(allowed, reply):
    """``compose`` is also an alias of the CLI-only ``/prompt``, which the gateway never runs."""
    runner = _make_runner(platform_extra={"allow_admin_from": ["111"], "user_allowed_commands": allowed})
    runner.config.quick_commands = {"compose": {"type": "exec", "command": "printf QUICK-RAN"}}
    _hook(runner, "help", {"decision": "rewrite", "command_name": "compose"})

    assert reply in await runner._handle_message(_make_event("/help", _make_source(user_id="999")))


@pytest.mark.asyncio
@pytest.mark.parametrize("extra, runs", [
    ({"allow_admin_from": ["111"]}, False),
    ({"allow_admin_from": ["111"], "user_allowed_commands": ["restart"]}, True),
    ({"allow_admin_from": ["999"]}, True),
    ({}, True),
], ids=["not-granted", "granted", "admin", "no-admin-list"])
async def test_a_hook_rewrite_runs_only_a_command_the_sender_may_run(extra, runs):
    runner = _make_runner(platform_extra=extra)
    runner._handle_restart_command = AsyncMock(return_value="RESTARTED")
    _hook(runner, "help", {"decision": "rewrite", "command_name": "restart"})

    reply = await runner._handle_message(_make_event("/help", _make_source(user_id="999")))

    if runs:
        assert reply == "RESTARTED"
    else:
        assert "/restart is admin-only here" in reply
        runner._handle_restart_command.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_hook_rewrite_is_judged_with_its_new_arguments():
    """``goal`` is allowed, ``goal-add`` is not: the rewritten arguments decide which one applies."""
    runner = _make_runner(platform_extra={"allow_admin_from": ["111"], "user_allowed_commands": ["goal"]})
    runner._handle_goal_command = AsyncMock(return_value="GOAL-RAN")
    _hook(runner, "help", {"decision": "rewrite", "command_name": "goal", "raw_args": "add tests pass"})

    assert "admin-only here" in await runner._handle_message(_make_event("/help", _make_source(user_id="999")))
    runner._handle_goal_command.assert_not_awaited()
