"""Tests for user-defined quick commands that bypass the agent loop."""
import os
import sys
from unittest.mock import MagicMock, patch
from rich.text import Text
import pytest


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

    def _run_script(self, tmp_path, code):
        script = tmp_path / "quick.py"
        script.write_text(code, encoding="utf-8")
        cli = self._make_cli({"probe": {"type": "exec", "command": f'"{sys.executable}" "{script}"'}})
        assert cli.process_command("/probe") is True
        cli.console.print.assert_called_once()
        return cli.console.print.call_args.args[0]

    @pytest.mark.parametrize("backend", ["local", "ssh"])
    def test_exec_only_uses_local_terminal_cwd(self, tmp_path, monkeypatch, backend):
        host = tmp_path / "host"
        host.mkdir()
        monkeypatch.chdir(host)
        terminal = tmp_path / "terminal"
        if backend == "local":
            terminal.mkdir()
        monkeypatch.setenv("TERMINAL_ENV", backend)
        monkeypatch.setenv("TERMINAL_CWD", str(terminal))

        output = self._run_script(tmp_path, "import os; print(os.path.basename(os.getcwd()))")
        assert self._printed_plain(output) == ("terminal" if backend == "local" else "host")

    def test_exec_displays_both_streams(self, tmp_path):
        output = self._run_script(tmp_path, "import sys; print('out'); print('err', file=sys.stderr)")
        assert self._printed_plain(output).splitlines() == ["out", "err"]

    def test_exec_failure_uses_translated_error_and_literal_markup(self, tmp_path, monkeypatch):
        from agent.i18n import t

        monkeypatch.setenv("HERMES_LANGUAGE", "de")
        output = self._run_script(tmp_path, "print('[bold]failed[/bold]'); raise SystemExit(7)")
        rendered = output if isinstance(output, Text) else Text.from_markup(output)
        assert rendered.plain == t("cli.quick.error", lang="de", error="[bold]failed[/bold]")

    def test_exec_reports_nonzero_status_without_output(self, tmp_path):
        output = self._run_script(tmp_path, "raise SystemExit(7)")
        assert "7" in self._printed_plain(output)

    def test_exec_timeout_uses_translated_message(self, tmp_path, monkeypatch):
        from functools import partial
        from agent.i18n import t
        from hermes_cli import quick_command_runner as runner

        monkeypatch.setenv("HERMES_LANGUAGE", "de")
        monkeypatch.setattr(runner, "run_quick_command", partial(runner.run_quick_command, timeout=0.1))
        output = self._run_script(tmp_path, "import threading; threading.Event().wait(30)")
        assert Text.from_markup(output).plain == t("cli.quick.timed_out", lang="de")

    def test_exec_preserves_operator_shell_syntax(self):
        cli = self._make_cli({"probe": {"type": "exec", "command": "echo first && echo second"}})
        assert cli.process_command("/probe") is True
        output = self._printed_plain(cli.console.print.call_args.args[0])
        assert [line.strip() for line in output.splitlines()] == ["first", "second"]

    def test_quick_command_takes_priority_over_skill_commands(self):
        """Quick commands must be checked before skill slash commands."""
        cli = self._make_cli({"mygif": {"type": "exec", "command": "echo overridden"}})
        with patch("cli._skill_commands", {"/mygif": {"name": "gif-search"}}):
            cli.process_command("/mygif")
        cli.console.print.assert_called_once()
        printed = self._printed_plain(cli.console.print.call_args[0][0])
        assert printed == "overridden"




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
