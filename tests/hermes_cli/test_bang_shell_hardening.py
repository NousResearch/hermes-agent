"""`!<command>` shell mode: the bounds and the Command registration #2637 asked for.

``tests/hermes_cli/test_bang_shell_mode.py`` covers detection, context gating, approvals and the
history invariant. This file covers what reviewers reproduced by hand: a bounded display, redacted
output, a timeout that fires while the pipe is still open and kills the whole process group,
stdin that cannot hang the composer, the ``\\!`` escape, and the COMMAND_REGISTRY entry that makes
``!`` discoverable in /help, completion and the docs.
"""
import os
import time
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.bang_shell import (
    MAX_OUTPUT_BYTES,
    USAGE_HINT,
    is_bang_command,
    is_escaped_bang,
    parse_bang_command,
    run_bang_command,
    unescape_bang,
)


def _make_cli():
    """A HermesCLI shell with only what the bang handlers touch."""
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    cli.config = {}
    cli.console = MagicMock()
    cli.agent = None
    cli.session_id = "test-session"
    cli.conversation_history = []
    cli._app = None
    return cli


def _printed(cli):
    """Every line the CLI printed, flattened to plain text."""
    out = []
    for call in cli.console.print.call_args_list:
        if not call.args:
            continue
        arg = call.args[0]
        out.append(getattr(arg, "plain", None) or str(arg))
    return out


def _alive(pid: int) -> bool:
    """True while *pid* still runs. A zombie counts as gone: its parent died with it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            state = fh.read().rsplit(b")", 1)[1].split()[0]
        return state not in (b"Z", b"X")
    except OSError:
        return True  # no /proc to consult: the signal probe above is all we have


class TestDisplayBounds:
    """Reviewer finding: `!cat big.log` / `!yes` must not flood memory or the scrollback."""

    def test_cap_is_a_sane_size(self):
        assert 0 < MAX_OUTPUT_BYTES <= 4 * 1024 * 1024

    @pytest.mark.platforms("linux")
    def test_output_past_the_cap_is_not_displayed(self):
        lines = []
        code = run_bang_command("yes flood | head -n 5000", timeout=30, writer=lines.append,
                                max_output_bytes=2048)
        assert code == 0
        assert any("truncated" in str(line) for line in lines)
        assert sum(len(str(line)) for line in lines) < 8 * 1024

    @pytest.mark.platforms("linux")
    def test_exit_code_survives_the_cap(self):
        """The cap bounds the display only: the command runs to the end and still reports."""
        lines = []
        code = run_bang_command("yes flood | head -n 5000; exit 7", timeout=30,
                                writer=lines.append, max_output_bytes=1024)
        assert code == 7

    @pytest.mark.platforms("linux")
    def test_one_endless_line_is_bounded_too(self):
        lines = []
        code = run_bang_command("head -c 200000 /dev/zero | tr \"\\0\" a", timeout=30,
                                writer=lines.append, max_output_bytes=4096)
        assert code == 0
        assert any("truncated" in str(line) for line in lines)
        assert sum(len(str(line)) for line in lines) < 16 * 1024


class TestRedaction:
    """Reviewer finding: output is redacted like quick-command output, not printed raw."""

    @pytest.mark.platforms("linux")
    def test_every_line_goes_through_forced_redaction(self):
        lines = []
        with patch("agent.redact.redact_sensitive_text",
                   side_effect=lambda text, **kw: f"R[{text}]") as redact:
            assert run_bang_command("echo hello", writer=lines.append) == 0
        assert lines == ["R[hello]"]
        assert redact.call_args.kwargs["force"] is True

    @pytest.mark.platforms("linux")
    def test_a_printed_token_is_not_shown_verbatim(self):
        token = "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
        lines = []
        assert run_bang_command(f"echo {token}", writer=lines.append) == 0
        assert lines and token not in lines[0]


class TestProcessBounds:
    """Reviewer findings: stdin must not fight the tty, and a timeout must not orphan children."""

    def test_stdin_is_not_inherited(self):
        """A command that reads stdin sees EOF instead of blocking the composer."""
        lines = []
        assert run_bang_command("cat", timeout=10, writer=lines.append) == 0
        assert lines == []

    @pytest.mark.platforms("posix")
    def test_timeout_fires_while_the_pipe_is_still_open(self):
        started = time.monotonic()
        lines = []
        code = run_bang_command("sleep 30 | cat", timeout=2, writer=lines.append)
        assert code == 124
        assert time.monotonic() - started < 20
        assert any("timed out" in str(line) for line in lines)

    @pytest.mark.platforms("posix")
    def test_timeout_kills_the_whole_process_group(self, tmp_path):
        pidfile = tmp_path / "child.pid"
        lines = []
        code = run_bang_command(f"sleep 30 & echo $! > {pidfile}; wait", timeout=2,
                                writer=lines.append)
        assert code == 124
        pid = int(pidfile.read_text().strip())
        deadline = time.monotonic() + 5
        while _alive(pid):
            if time.monotonic() > deadline:
                pytest.fail(f"child {pid} outlived the timeout")
            time.sleep(0.1)


class TestEscape:
    """Reviewer finding: a message that really starts with `!` needs an escape."""

    @pytest.mark.parametrize("text", [r"\!important", r"  \!important", r"\!"])
    def test_escaped_bang_is_not_a_bang_command(self, text):
        assert is_bang_command(text) is False
        assert is_escaped_bang(text) is True
        assert parse_bang_command(text) == ""

    @pytest.mark.parametrize("text,expected", [
        (r"\!important: ship it", "!important: ship it"),
        (r"  \!important", "  !important"),
        (r"\!", "!"),
        (r"\\!double", r"\\!double"),  # two backslashes: not an escape, left alone
        ("!ls", "!ls"),
        ("fix the bug!", "fix the bug!"),
        ("", ""),
    ])
    def test_unescape_removes_exactly_one_backslash(self, text, expected):
        assert unescape_bang(text) == expected

    def test_handler_leaves_escaped_text_for_the_agent(self):
        cli = _make_cli()
        with patch("hermes_cli.bang_shell.run_bang_command") as runner:
            assert cli.handle_bang_shell(r"\!important") is False
        runner.assert_not_called()


class TestRegistryEntry:
    """`!` is a Command like any other: /help, completion and the docs derive it."""

    def test_bang_is_registered_cli_only(self):
        from hermes_cli.commands import GATEWAY_KNOWN_COMMANDS, resolve_command

        cmd = resolve_command("!")
        assert cmd is not None
        assert cmd.cli_only is True
        assert cmd.args_hint == "<command>"
        assert "!" not in GATEWAY_KNOWN_COMMANDS

    def test_bang_is_absent_from_gateway_help(self):
        from hermes_cli.commands import gateway_help_lines

        assert not any("`/!" in line for line in gateway_help_lines())

    def test_slash_spelling_runs_through_the_same_handler(self):
        cli = _make_cli()
        assert cli._handle_bang_shell_command("/! echo registry-bang") is True
        assert any("registry-bang" in line for line in _printed(cli))

    def test_bare_slash_bang_prints_the_usage_hint(self):
        cli = _make_cli()
        with patch("hermes_cli.bang_shell.run_bang_command") as runner:
            assert cli._handle_bang_shell_command("/!") is True
        runner.assert_not_called()
        assert any(USAGE_HINT in line for line in _printed(cli))

    def test_slash_bang_never_exits_the_repl_when_shell_mode_is_off(self, monkeypatch):
        """process_command reads a False as "exit": the handler must always answer True."""
        cli = _make_cli()
        monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
        with patch("hermes_cli.bang_shell.run_bang_command") as runner:
            assert cli._handle_bang_shell_command("/! echo nope") is True
        runner.assert_not_called()


class TestLiteralOutput:
    """Reviewer finding: bracketed output must survive, not be parsed as Rich markup."""

    @pytest.mark.parametrize("payload", ["[/]", "[red]", "[bold]x[/bold]", "[INFO] ok"])
    def test_bracketed_output_is_shown_literally(self, payload):
        cli = _make_cli()
        assert cli.handle_bang_shell(f"!printf \"%s\\n\" {payload!r}") is True
        assert any(payload in line for line in _printed(cli))
