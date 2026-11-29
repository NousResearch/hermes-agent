"""``/reload mcp`` and ``/reload skills`` run the old /reload-mcp and /reload-skills handlers; bare
``/reload`` still reloads ``.env``."""
from unittest.mock import patch

import pytest

from cli import HermesCLI
from tests.hermes_cli.test_retired_commands import _make_cli


@pytest.mark.parametrize("typed, method, passed", [
    ("/reload mcp", "_confirm_and_reload_mcp", "/reload mcp"),
    ("/reload MCP now", "_confirm_and_reload_mcp", "/reload mcp now"),
    ("/reload skills", "_cmd_reload_skills", "/reload skills")])
def test_reload_subcommand_runs_its_handler(typed, method, passed):
    with patch.object(HermesCLI, method) as handler, \
            patch("hermes_cli.config.reload_env", side_effect=AssertionError(".env reloaded")):
        _make_cli().process_command(typed)
    handler.assert_called_once_with(passed)


def test_bare_reload_still_reloads_env(capsys):
    with patch("hermes_cli.config.reload_env", return_value=2) as reload_env, \
            patch.object(HermesCLI, "_confirm_and_reload_mcp", side_effect=AssertionError("mcp ran")):
        _make_cli().process_command("/reload")
    reload_env.assert_called_once_with()
    assert "2" in capsys.readouterr().out


def test_reload_mcp_keeps_its_busy_status_line():
    assert HermesCLI._slow_command_status(_make_cli(), "/reload mcp") == "Reloading MCP servers..."
