"""The folded command forms behave like the commands they fold in, on every surface that ran them.

``/statusbar battery|indicator`` = /battery, /indicator; ``/model --runtime ... --global`` = /codex-runtime;
``/pet hatch`` = /hatch; ``/goal add|remove|subgoals`` = /subgoal; ``/status`` carries /egress;
``/help <page>`` = /commands <page>.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hermes_cli.goals import manager as goals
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


def _reset_runtime():
    cfg = load_config()
    cfg["model"] = {**(cfg["model"] if isinstance(cfg.get("model"), dict) else {}), "openai_runtime": "auto"}
    save_config(cfg)


@pytest.mark.parametrize("value", ["", "bogus", "auto", "codex_app_server"])
def test_model_runtime_flag_is_codex_runtime_on_cli_and_gateway(value, monkeypatch):
    import cli as cli_module
    from hermes_cli import codex_runtime_switch as crs
    # The real parse + persist, never the developer's codex install or its ~/.codex/config.toml.
    monkeypatch.setattr(crs, "check_codex_binary_ok", lambda *a, **k: (True, "0.130.0"))
    report = MagicMock(migrated=[], migrated_plugins=[], plugin_query_error=None, wrote_permissions_default=None)
    monkeypatch.setattr("hermes_cli.codex_runtime_plugin_migration.migrate", lambda config: report)
    lines = []
    monkeypatch.setattr(cli_module, "_cprint", lambda text="", *a, **k: lines.append(str(text)))
    cli, _ = _cli()
    cli.model, cli.provider = "some-model", "openrouter"

    def typed(run, command):
        _reset_runtime()
        lines.clear()
        run(command)
        return list(lines), load_config().get("model")
    # The oracle is the handler /codex-runtime ran before it retired into /model --runtime ... --global (a profile
    # write is explicit; without --global the word picks this session's runtime).
    toggle = f"--runtime {value} --global" if value else "--runtime"
    old = typed(cli._handle_codex_runtime, f"/codex-runtime {value}".strip())
    new = typed(cli.process_command, f"/model {toggle}")
    assert new == old and new[0] and cli.model == "some-model"

    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner._evict_cached_agent = lambda key: None
    runner._session_key_for_source = lambda source: "k"

    def reply(handler, args):
        _reset_runtime()
        return asyncio.run(handler(SimpleNamespace(get_command_args=lambda: args, source=None))), load_config()["model"]
    via_flag = reply(runner._handle_model_command, toggle)
    assert via_flag == reply(runner._handle_codex_runtime_command, value)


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
    assert "page 2/" in via_help
    assert "/commands" not in via_help  # page navigation names the live command
    assert "`/help 1`" in via_help and "`/help 3`" in via_help


@pytest.mark.asyncio
async def test_folded_forms_keep_the_folded_commands_slash_access():
    """A non-admin allowed /model, /goal and /status but not /codex-runtime, /subgoal or /egress
    gets no more through the folded forms than through the old names."""
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="***", extra={
        "allow_admin_from": ["admin"], "user_allowed_commands": ["model", "goal", "status"]})})
    runner._primary_profile_name, runner._profile_configs = "primary", {}
    source = SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="u", user_name="u", chat_type="dm")
    _reset_runtime()
    denied = await runner._handle_model_command(MessageEvent(text="/model --runtime codex_app_server --global", source=source))
    assert "/model --runtime … --global is admin-only" in denied and load_config()["model"]["openai_runtime"] == "auto"
    assert "/goal add|remove|subgoals is admin-only" in await runner._handle_goal_command(MessageEvent(text="/goal add tests pass", source=source))
    assert runner._status_egress_lines(source) == []


def _gated_runner(allowed):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(enabled=True, token="***", extra={
        "allow_admin_from": ["admin"], "user_allowed_commands": allowed})})
    runner._primary_profile_name, runner._profile_configs = "primary", {}
    return runner, SessionSource(platform=Platform.DISCORD, chat_id="c", user_id="u", user_name="u", chat_type="dm")


@pytest.mark.parametrize("allowed, sees_egress", [
    (["status"], False),  # /status alone never opens the egress block
    (["status", "status-egress"], True),
    (["status", "egress"], True),  # a list written before the fold keeps what it granted
])
def test_status_egress_block_follows_its_own_permission(allowed, sees_egress, monkeypatch):
    monkeypatch.setattr("hermes_cli.status_report.egress_status_lines", lambda: ["", "Egress proxy status"])
    runner, source = _gated_runner(allowed)
    assert (runner._status_egress_lines(source) == ["", "Egress proxy status"]) is sees_egress


@pytest.mark.parametrize("old, new", [
    ("subgoal", "goal-add"), ("codex-runtime", "model-runtime"), ("commands", "help-pages"), ("topup", "billing")])
def test_an_old_name_in_user_allowed_commands_grants_what_replaced_it(old, new):
    runner, source = _gated_runner([old])
    assert runner._check_slash_access(source, new) is None
    denied_runner, _ = _gated_runner(["status"])
    assert denied_runner._check_slash_access(source, new) is not None
