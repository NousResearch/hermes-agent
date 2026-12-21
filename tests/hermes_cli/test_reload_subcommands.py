"""``/reload mcp`` and ``/reload skills`` run the old /reload-mcp and /reload-skills handlers;
``/reload env`` reloads ``.env``; bare ``/reload`` runs the unified chat reload (#159205)."""
from unittest.mock import patch

import pytest

from cli import HermesCLI
from tests.hermes_cli.test_retired_commands import _make_cli


@pytest.mark.parametrize("typed, method, passed", [
    ("/reload mcp", "_confirm_and_reload_mcp", "/reload mcp"),
    ("/reload MCP now", "_confirm_and_reload_mcp", "/reload mcp now"),
    ("/reload skills", "_cmd_reload_skills", "/reload skills"),
    ("/reload", "_confirm_and_reload_chat", "/reload"),
    ("/reload now", "_confirm_and_reload_chat", "/reload now")])
def test_reload_subcommand_runs_its_handler(typed, method, passed):
    with patch.object(HermesCLI, method) as handler, \
            patch("hermes_cli.config.reload_env", side_effect=AssertionError(".env reloaded")):
        _make_cli().process_command(typed)
    handler.assert_called_once_with(passed)


def test_reload_env_reloads_env_only(capsys):
    with patch("hermes_cli.config.reload_env", return_value=2) as reload_env, \
            patch.object(HermesCLI, "_confirm_and_reload_mcp", side_effect=AssertionError("mcp ran")), \
            patch.object(HermesCLI, "_confirm_and_reload_chat", side_effect=AssertionError("reload_all ran")):
        _make_cli().process_command("/reload env")
    reload_env.assert_called_once_with()
    assert "2" in capsys.readouterr().out


def test_reload_mcp_keeps_its_busy_status_line():
    assert HermesCLI._slow_command_status(_make_cli(), "/reload mcp") == "Reloading MCP servers..."


@pytest.mark.parametrize("typed, reloads", [
    ("/reload mcp now", True), ("/reload mcp approve", True), ("/reload mcp cancel", False)])
def test_a_word_typed_after_reload_mcp_is_its_answer(typed, reloads):
    """``/reload mcp now|cancel`` answers the confirm itself: no modal, and a cancel reloads nothing."""
    cli = _make_cli()
    with patch.object(HermesCLI, "_prompt_text_input_modal", side_effect=AssertionError("asked")), \
            patch.object(HermesCLI, "_reload_mcp") as reload_mcp:
        cli.process_command(typed)
    assert reload_mcp.call_count == int(reloads)


@pytest.mark.parametrize("typed, modal", [("/reload mcp always", None), ("/reload mcp", "always")])
def test_always_is_saved_once_the_reload_has_run(typed, modal):
    """Typed or picked in the modal, "always" turns the prompt off only after the reload ran."""
    from hermes_cli.config import load_config

    gate_at_reload = []
    prompt = (patch.object(HermesCLI, "_prompt_text_input_modal", return_value=modal) if modal
              else patch.object(HermesCLI, "_prompt_text_input_modal", side_effect=AssertionError("asked")))
    with prompt, patch.object(HermesCLI, "_reload_mcp",
                              side_effect=lambda: gate_at_reload.append(load_config()["approvals"]["mcp_reload_confirm"])):
        _make_cli().process_command(typed)
    assert gate_at_reload == [True]
    assert load_config()["approvals"]["mcp_reload_confirm"] is False
