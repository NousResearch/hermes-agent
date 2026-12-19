"""/restart in the classic CLI/TUI: the gateway's own restart orchestration, never a signal.

The handler routes through ``hermes_cli.gateway.gateway_command`` (``hermes gateway restart``):
service manager, external supervisor hand-back, or the manual stop-and-start fallback — never a
direct signal to one discovered PID (a manual/foreground gateway is not ours to signal)."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from cli import HermesCLI


def _make_cli() -> HermesCLI:
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.config = {}
    cli_obj.console = MagicMock()
    cli_obj.agent = None
    cli_obj.conversation_history = []
    cli_obj.session_id = "sess-restart-test"
    cli_obj._pending_input = MagicMock()
    cli_obj._app = None
    return cli_obj


def _run_restart(cli_obj, monkeypatch, pids=None, command_side_effect=None):
    """Dispatch /restart with ``find_gateway_pids``/``gateway_command`` stubbed; returns (result, printed, args)."""
    printed = []
    seen = {}

    def fake_gateway_command(args):
        seen["args"] = args
        if command_side_effect is not None:
            return command_side_effect(args)
        return None

    monkeypatch.setattr("hermes_cli.gateway.find_gateway_pids", lambda *a, **k: list(pids or []))
    monkeypatch.setattr("hermes_cli.gateway.gateway_command", fake_gateway_command)
    import cli as cli_mod
    with patch.object(cli_mod, "_cprint", side_effect=printed.append):
        result = cli_obj.process_command("/restart")
    return result, " ".join(printed), seen


def test_no_gateway_says_both_ways_to_start_it(monkeypatch):
    cli_obj = _make_cli()
    result, printed, seen = _run_restart(cli_obj, monkeypatch, pids=[])
    assert result is True
    assert "gateway_command" not in seen, "no restart is attempted without a running gateway"
    # Copilot review: the message must name BOTH the service and the foreground entry points.
    assert "hermes gateway start" in printed
    assert "hermes gateway run" in printed


def test_restart_goes_through_gateway_restart_orchestration(monkeypatch):
    """The handler calls ``gateway_command(gateway_command='restart', ...)`` — the same
    orchestration ``hermes gateway restart`` runs — with the flags the TUI needs: interrupt
    in-flight runs after draining, detach so the manual fallback spawns a background replacement
    instead of turning this CLI process into the gateway."""
    cli_obj = _make_cli()
    result, _printed, seen = _run_restart(cli_obj, monkeypatch, pids=[4321])
    assert result is True
    args = seen["args"]
    assert args.gateway_command == "restart"
    assert args.system is False and args.all is False and args.force is False
    assert args.interrupt is True
    assert args.detach is True
    # The busy contract: /restart shows its status line and the session stays usable afterwards.
    assert cli_obj._command_running is False


def test_no_signal_sent_to_a_discovered_pid(monkeypatch):
    """Copilot review: the old direct SIGUSR1/os.kill route is gone; a Windows host (no
    ``signal.SIGUSR1``) must not crash the command either."""
    import hermes_cli.cli_commands_mixin as mixin_mod
    source = open(mixin_mod.__file__, encoding="utf-8").read()
    handler_src = source[source.index("def _handle_restart_command"):source.index("def _handle_update_command")]
    assert "SIGUSR1" not in handler_src
    assert "os.kill" not in handler_src


def test_refused_restart_keeps_the_session_alive(monkeypatch):
    """``gateway_command`` turns a refusal into ``sys.exit``; the CLI must catch it and stay up."""
    cli_obj = _make_cli()
    result, _printed, _seen = _run_restart(
        cli_obj, monkeypatch, pids=[4321],
        command_side_effect=lambda args: sys.exit(1))
    assert result is True


def test_failed_restart_prints_the_reason(monkeypatch):
    cli_obj = _make_cli()

    def boom(args):
        raise RuntimeError("service exploded")

    result, printed, _seen = _run_restart(cli_obj, monkeypatch, pids=[4321], command_side_effect=boom)
    assert result is True
    assert "service exploded" in printed
    assert cli_obj._command_running is False


def test_restart_is_offered_in_the_tui_catalog_and_completion(monkeypatch):
    """Regression for the registry flip: /restart is no longer gateway_only, so the TUI catalog
    lists it and marks it slash_exec, and completion offers it to the shared gateway."""
    from importlib import import_module
    from types import SimpleNamespace
    from tui_gateway.command_discovery import command_catalog

    stubs = {"hermes_cli.plugins": SimpleNamespace(get_plugin_commands=dict),
             "agent.skill_commands": SimpleNamespace(get_interactive_skill_commands=dict)}
    result = command_catalog(load_cfg=dict,
                             module_loader=lambda name: stubs.get(name) or import_module(name))
    commands = result["commands"]
    assert "/restart" in commands
    assert commands["/restart"]["slash_exec"] is True
    names = {p[0] for cat in result["categories"] for p in cat["pairs"]}
    assert "/restart" in names

    from tui_gateway.command_discovery import slash_completions
    offered = {row["display"] for row in slash_completions("/re")["items"]}
    assert "/restart" in offered
