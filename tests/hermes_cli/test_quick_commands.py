"""Tests for user-defined quick commands that bypass the agent loop."""
import os
import subprocess
from unittest.mock import MagicMock, patch
from rich.text import Text
import pytest

from tests.leftover_server import leftover_server


# ── CLI tests ──────────────────────────────────────────────────────────────

class TestCLIQuickCommands:
    """Test quick command dispatch in HermesCLI.process_command."""

    @staticmethod
    def _printed_plain(call_arg):
        if isinstance(call_arg, Text):
            return call_arg.plain
        return str(call_arg)

    def _make_cli(self, quick_commands):
        from cli import HermesCLI
        cli = HermesCLI.__new__(HermesCLI)
        cli.config = {"quick_commands": quick_commands}
        cli.console = MagicMock()
        cli.agent = None
        cli.conversation_history = []
        # session_id is accessed by the fallback skill/fuzzy-match path in
        # process_command; without it, tests that exercise `/alias args`
        # can trip an AttributeError when cross-test state leaks a skill
        # command matching the alias target.
        cli.session_id = "test-session"
        return cli

    def test_exec_command_uses_chat_console_when_tui_is_live(self):
        cli = self._make_cli({"dn": {"type": "exec", "command": "echo daily-note"}})
        cli._app = object()
        live_console = MagicMock()

        with patch("cli.ChatConsole", return_value=live_console):
            result = cli.process_command("/dn")

        assert result is True
        live_console.print.assert_called_once()
        printed = self._printed_plain(live_console.print.call_args[0][0])
        assert printed == "daily-note"
        cli.console.print.assert_not_called()

    @pytest.mark.parametrize("typed, expected", [
        ("/report_now", "underscore"), ("/report-now", "hyphen"), ("/deploy-app", "deploy"), ("/DEPLOY_APP", "deploy"),
    ])
    def test_typed_spelling_runs_its_own_quick_command_before_separator_folding(self, typed, expected):
        cli = self._make_cli({
            "report-now": {"type": "exec", "command": "echo hyphen"},
            "report_now": {"type": "exec", "command": "echo underscore"},
            "deploy_app": {"type": "exec", "command": "echo deploy"},
        })
        assert cli.process_command(typed) is True
        assert [self._printed_plain(c[0][0]) for c in cli.console.print.call_args_list] == [expected]








    def test_quick_command_takes_priority_over_skill_commands(self):
        """Quick commands must be checked before skill slash commands."""
        cli = self._make_cli({"mygif": {"type": "exec", "command": "echo overridden"}})
        with patch("cli._skill_commands", {"/mygif": {"name": "gif-search"}}):
            cli.process_command("/mygif")
        cli.console.print.assert_called_once()
        printed = self._printed_plain(cli.console.print.call_args[0][0])
        assert printed == "overridden"




def _classic_cli(command, folder):
    cli = TestCLIQuickCommands()._make_cli({"serve": {"type": "exec", "command": command}})
    cli.process_command("/serve")
    return TestCLIQuickCommands._printed_plain(cli.console.print.call_args[0][0])


def _tui_rpc(command, folder):
    from tui_gateway import server
    with patch.object(server, "_load_cfg", lambda: {"quick_commands": {"serve": {"type": "exec", "command": command}}}):
        return server.handle_request({"id": "1", "method": "command.dispatch", "params": {"name": "serve"}})["result"]["output"]


def _tui_bang(command, folder):
    from gateway.session_shell import _run
    return _run(command, str(folder))["stdout"].strip()


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass  # cleanup-kills a process reparented to init
@pytest.mark.parametrize("surface", [_classic_cli, _tui_rpc, _tui_bang])
def test_command_that_leaves_a_server_running_shows_its_output(surface, tmp_path):
    """Waiting for the server's pipes said "timed out" after 30 s although the command had finished."""
    with leftover_server(tmp_path) as (command, still_works):
        assert surface(command, tmp_path) == "last words"
        still_works()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("surface", [_classic_cli, _tui_rpc, _tui_bang])
def test_a_very_long_log_keeps_its_last_line(surface, tmp_path):
    """The cap meant for hook answers (16 MiB) cut the end, which is where a build prints its error."""
    command = r"head -c 18000000 /dev/zero | tr '\0' ' '; echo last words"
    assert surface(command, tmp_path) == "last words"


# ── Gateway tests ──────────────────────────────────────────────────────────

class TestGatewayQuickCommands:
    """Test quick command dispatch in GatewayRunner._handle_message."""

    def _make_event(self, command, args=""):
        event = MagicMock()
        event.get_command.return_value = command
        event.get_command_args.return_value = args
        event.text = f"/{command} {args}".strip()
        event.source = MagicMock()
        event.source.user_id = "test_user"
        event.source.user_name = "Test User"
        event.source.platform.value = "telegram"
        event.source.chat_type = "dm"
        event.source.chat_id = "123"
        return event

    @pytest.mark.asyncio
    async def test_exec_command_does_not_leak_credentials(self):
        """Quick command exec must sanitize env — API keys must not appear in output."""
        from gateway.run import GatewayRunner

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = {"quick_commands": {"leak": {"type": "exec", "command": "env"}}}
        runner._running_agents = {}
        runner._pending_messages = {}
        runner._is_user_authorized = MagicMock(return_value=True)

        event = self._make_event("leak")
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-secret-12345"}):
            result = await runner._handle_message(event)

        assert "sk-or-secret-12345" not in result, \
            "Quick command leaked OPENROUTER_API_KEY — exec runs without env sanitization"

    @pytest.mark.asyncio
    async def test_exec_command_output_is_redacted(self, monkeypatch):
        """Quick command output must redact sensitive patterns before returning."""
        from gateway.run import GatewayRunner

        # Ensure redaction is active regardless of host HERMES_REDACT_SECRETS state
        # or test ordering
        monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = {"quick_commands": {"token": {"type": "exec", "command": "echo sk-ant-api03-supersecretkey1234567890"}}}
        runner._running_agents = {}
        runner._pending_messages = {}
        runner._is_user_authorized = MagicMock(return_value=True)

        event = self._make_event("token")
        result = await runner._handle_message(event)

        assert "supersecretkey1234567890" not in result, \
            "Quick command output not redacted — raw API key returned to user"


    @pytest.mark.asyncio
    async def test_timeout_returns_error(self):
        from gateway.run import GatewayRunner
        import asyncio
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = {"quick_commands": {"slow": {"type": "exec", "command": "sleep 100"}}}
        runner._running_agents = {}
        runner._pending_messages = {}
        runner._is_user_authorized = MagicMock(return_value=True)

        event = self._make_event("slow")
        with patch("asyncio.wait_for", side_effect=asyncio.TimeoutError):
            result = await runner._handle_message(event)
        assert result is not None
        assert "timed out" in result.lower()

    @pytest.mark.asyncio
    async def test_gateway_config_object_supports_quick_commands(self):
        from gateway.config import GatewayConfig
        from gateway.run import GatewayRunner

        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = GatewayConfig(
            quick_commands={"limits": {"type": "exec", "command": "echo ok"}}
        )
        runner._running_agents = {}
        runner._pending_messages = {}
        runner._is_user_authorized = MagicMock(return_value=True)

        event = self._make_event("limits")
        result = await runner._handle_message(event)
        assert result == "ok"
