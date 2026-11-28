"""The folded command forms behave like the commands they fold in, on every surface that ran them.

``/statusbar battery|indicator`` = /battery, /indicator; ``/model --runtime`` = /codex-runtime;
``/pet hatch`` = /hatch; ``/goal add|remove|subgoals`` = /subgoal; ``/status`` carries /egress;
``/help <page>`` = /commands <page>.
"""
import asyncio
from types import SimpleNamespace

import pytest

from hermes_cli import goals
from hermes_cli.config import load_config, save_config
from tests.hermes_cli.test_goal_dispatch import _surface


def _config() -> dict:
    return load_config()


def _write_config(cfg: dict) -> None:
    save_config({**load_config(), **cfg})


@pytest.mark.parametrize("surface", ["cli", "gateway", "tui"])
def test_goal_add_remove_subgoals_do_what_subgoal_did(surface, monkeypatch):
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id="goal-add-" + surface)
    mgr.set("ship the feature")
    execute = _surface(surface, mgr, monkeypatch)
    for arg in ("add tests pass", "add docs updated", "add lint is clean", "remove 2"):
        execute(arg)
    state = goals.load_goal(mgr.session_id)
    assert state.goal == "ship the feature"  # `add` / `remove` never replace the goal text
    assert state.subgoals == ["tests pass", "lint is clean"]
    execute("remove all")
    assert goals.load_goal(mgr.session_id).subgoals == []


def test_goal_subgoal_verbs_dispatch_mid_run_and_list():
    from hermes_cli.goal_command import dispatch_goal_command, is_goal_control
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id="goal-subgoals-list")
    mgr.set("ship the feature")
    assert all(is_goal_control(arg) for arg in ("add tests pass", "remove 1", "remove all", "subgoals"))
    dispatch_goal_command(mgr, "add tests pass", authorize_gate=lambda: None)
    listing = dispatch_goal_command(mgr, "subgoals", authorize_gate=lambda: None).output
    assert "- 1. tests pass" in listing
    bad = dispatch_goal_command(mgr, "remove the cron", authorize_gate=lambda: None)
    assert bad.error and goals.load_goal(mgr.session_id).subgoals == ["tests pass"]


def _cli():
    from cli import HermesCLI
    cli = HermesCLI.__new__(HermesCLI)
    printed = []
    cli.config = {}
    cli._battery_visible = False
    cli._status_bar_visible = True
    cli._console_print = lambda text, **_kw: printed.append(str(text))
    return cli, printed


def test_statusbar_battery_and_indicator_set_what_battery_and_indicator_set(capsys):
    cli, _ = _cli()
    assert cli.process_command("/statusbar battery on") is not False
    assert cli._battery_visible is True and cli._status_bar_visible is True
    assert _config()["display"]["battery"] is True
    cli.process_command("/statusbar indicator emoji")
    assert _config()["display"]["tui_status_indicator"] == "emoji"
    cli.process_command("/statusbar")  # the bare toggle is unchanged
    assert cli._status_bar_visible is False


@pytest.mark.parametrize("value", ["", "bogus", "auto"])
def test_model_runtime_flag_is_codex_runtime_on_cli_and_gateway(value, monkeypatch):
    import cli as cli_module
    lines = []
    monkeypatch.setattr(cli_module, "_cprint", lambda text="", *a, **k: lines.append(str(text)))
    cli, _ = _cli()
    cli.model, cli.provider = "some-model", "openrouter"

    def typed(command):
        lines.clear()
        cli.process_command(command)
        return list(lines), load_config().get("model")
    old = typed(f"/codex-runtime {value}".strip())
    new = typed(f"/model --runtime {value}".strip())
    assert new == old and new[0] and cli.model == "some-model"

    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner._evict_cached_agent = lambda key: None
    runner._session_key_for_source = lambda source: "k"

    def event(args):
        return SimpleNamespace(get_command_args=lambda: args, source=None)
    via_flag = asyncio.run(runner._handle_model_command(event(f"--runtime {value}".strip())))
    assert via_flag == asyncio.run(runner._handle_codex_runtime_command(event(value)))


def test_pet_hatch_runs_the_hatch_generator_with_the_description():
    cli, _ = _cli()
    hatched = []
    cli._handle_hatch_command = hatched.append
    cli.process_command("/pet hatch a tiny dragon")
    assert hatched == ["/hatch a tiny dragon"]


def test_status_shows_egress_only_when_the_proxy_is_configured():
    cli, printed = _cli()
    cli.session_id, cli.model, cli.provider, cli.agent, cli._session_db = "s1", "m", "p", None, None
    from datetime import datetime
    cli.session_start = datetime(2026, 1, 1)
    cli._get_status_bar_snapshot = dict
    cli._show_session_status()
    assert "Egress proxy status" not in printed[-1]
    _write_config({"proxy": {"enabled": True}})
    cli._show_session_status()
    assert "Egress proxy status" in printed[-1] and "Enabled: yes" in printed[-1]


@pytest.mark.asyncio
async def test_help_page_is_the_commands_page(monkeypatch):
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    monkeypatch.setattr("agent.skill_commands.get_skill_commands",
                        lambda: {f"/skill-{i}": {"description": f"skill {i}"} for i in range(60)})
    runner = object.__new__(GatewayRunner)

    def event(text):
        return MessageEvent(text=text, source=SessionSource(
            platform=Platform.DISCORD, chat_id="c", user_id="u", user_name="t", chat_type="dm"))
    via_help = await runner._handle_help_command(event("/help 2"))
    via_commands = await runner._handle_commands_command(event("/commands 2"))
    assert "page 2/" in via_help
    assert via_help.replace("/help ", "/commands ") == via_commands
    assert "`/help 1`" in via_help and "`/help 3`" in via_help
