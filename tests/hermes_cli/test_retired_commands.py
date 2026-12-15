"""Retired slash names run nothing and answer one rename line; ``_`` and ``-`` are one character."""
from unittest.mock import MagicMock, patch

import pytest

import cli as cli_mod
from cli import HermesCLI
from hermes_cli.commands import (
    RETIRED_COMMANDS, resolve_command, retired_command_notice, should_bypass_active_session)


def _make_cli():
    cli_obj = HermesCLI.__new__(HermesCLI)
    cli_obj.config = {}
    cli_obj.console = MagicMock()
    cli_obj.agent = None
    cli_obj.conversation_history = []
    cli_obj.session_id = None
    cli_obj._pending_input = MagicMock()
    return cli_obj


def test_underscore_and_hyphen_name_the_same_command():
    assert resolve_command("/memory_graph").name == "journey"
    assert resolve_command("Memory_Graph").name == "journey"
    assert retired_command_notice("Codex_Runtime") == retired_command_notice("/codex-runtime")


@pytest.mark.parametrize("old, new", [
    ("focus", "verbose focus"), ("battery", "statusbar battery"), ("indicator", "statusbar indicator"),
    ("egress", "status"), ("codex-runtime", "model --runtime"), ("hatch", "companion hatch"),
    ("generate-companion", "companion hatch"), ("subgoal", "goal add"), ("commands", "help"), ("topup", "billing topup"),
    ("subscription", "billing upgrade"), ("upgrade", "billing upgrade")])
def test_folded_command_names_are_retired_into_their_parent(old, new):
    assert resolve_command(old) is None
    assert retired_command_notice(f"/{old}") == f"`/{old}` is now `/{new}`."


@pytest.mark.parametrize("typed", sorted(RETIRED_COMMANDS))
def test_retired_name_resolves_to_nothing_but_its_notice(typed):
    assert resolve_command(typed) is None
    notice = retired_command_notice(typed.replace("-", "_"))
    assert notice == f"`/{typed}` is now `/{RETIRED_COMMANDS[typed]}`."
    assert should_bypass_active_session(typed)  # answered mid-run, never queued as a turn


@pytest.mark.parametrize("typed", sorted(RETIRED_COMMANDS))
def test_cli_answers_a_retired_name_and_runs_nothing(typed):
    cli_obj = _make_cli()
    printed = []
    with patch.object(cli_mod, "_cprint", printed.append), \
            patch.object(HermesCLI, "_process_unregistered_slash", side_effect=AssertionError("ran")):
        assert cli_obj.process_command(f"/{typed} extra args") is True
    assert printed == [retired_command_notice(typed)]


@pytest.mark.parametrize("sub, method", [
    ("snapshot", "_handle_snapshot_command"), ("export", "_handle_export_command"),
    ("import", "_handle_import_command")])
def test_backup_subcommands_run_the_old_handlers(sub, method):
    cli_obj = _make_cli()
    with patch.object(HermesCLI, method) as handler:
        cli_obj.process_command(f"/backup {sub} a b")
    handler.assert_called_once_with(f"/{sub} a b")


def test_bare_backup_lists_its_three_subcommands(capsys):
    _make_cli().process_command("/backup")
    out = capsys.readouterr().out
    assert all(f"/backup {sub}" in out for sub in ("snapshot", "export", "import"))


def test_cli_platforms_pause_points_at_a_chat(capsys):
    with patch.object(HermesCLI, "_show_gateway_status", side_effect=AssertionError("status ran")):
        _make_cli().process_command("/platforms pause telegram")
    assert "/platforms pause" in capsys.readouterr().out


def test_retired_names_are_commands_on_input_but_never_on_a_menu():
    """Adapters keep a typed retired name a command (the gateway answers its notice); no menu
    lists it."""
    from hermes_cli.commands import is_command_on_input
    from hermes_cli.commands_platforms import slack_native_slashes, slack_subcommand_map, telegram_bot_commands
    for old in ("topup", "commands", "subgoal", "codex-runtime", "hatch"):
        assert is_command_on_input(old), old
        assert slack_subcommand_map()[old] == f"/{old}"
        assert old not in {name for name, _desc in telegram_bot_commands()}
    assert not is_command_on_input("wow")
    slack_names = {name.lstrip("/") for name, _desc, _hint in slack_native_slashes()}
    assert not slack_names & {"topup", "commands", "subgoal", "codex-runtime", "hatch"}
