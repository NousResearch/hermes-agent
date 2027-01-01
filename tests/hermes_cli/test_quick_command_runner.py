"""Direct subprocess-boundary tests for bounded quick-command execution."""

from __future__ import annotations

import shlex
import subprocess
import sys
import threading

import pytest


def _python_command(code: str) -> str:
    args = [sys.executable, "-c", code]
    return subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)


def test_runner_returns_typed_success_and_preserves_both_streams():
    from hermes_cli.quick_command_runner import QuickCommandResult, run_quick_command

    result = run_quick_command(
        _python_command("import sys; print('stdout-marker'); print('stderr-marker', file=sys.stderr)"))

    assert isinstance(result, QuickCommandResult)
    assert result.returncode == 0
    assert result.error == ""
    assert not result.timed_out
    assert result.output.splitlines() == ["stdout-marker", "stderr-marker"]


@pytest.mark.parametrize(("command", "message"), [
    (None, "quick command must be a string"),
    ("", "empty command"),
    ("   ", "empty command"),
])
def test_runner_rejects_malformed_commands(command, message):
    from hermes_cli.quick_command_runner import run_quick_command

    result = run_quick_command(command)

    assert result.error == message
    assert result.returncode is None
    assert not result.timed_out


def test_runner_reports_nonzero_exit_and_redacts_both_streams(monkeypatch):
    from agent import redact
    from hermes_cli.quick_command_runner import run_quick_command

    secret = "sk-proj-abc123def456ghi789jkl012mno345"
    monkeypatch.setattr(redact, "_REDACT_ENABLED", True)
    result = run_quick_command(_python_command(
        f"import sys; print('OPENAI_API_KEY={secret}'); "
        f"print('stderr OPENAI_API_KEY={secret}', file=sys.stderr); raise SystemExit(7)"))

    assert result.returncode == 7
    assert result.error
    assert secret not in result.error
    assert result.output == ""


def test_runner_sanitizes_environment_but_keeps_nonsecret_values(monkeypatch):
    from hermes_cli.quick_command_runner import run_quick_command

    secret = "sk-proj-abc123def456ghi789jkl012mno345"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("HERMES_QUICK_COMMAND_TEST_MARKER", "visible-marker")
    result = run_quick_command(_python_command(
        "import os; print(os.environ.get('OPENAI_API_KEY', 'absent-key')); "
        "print(os.environ['HERMES_QUICK_COMMAND_TEST_MARKER'])"))

    assert result.returncode == 0
    assert "absent-key" in result.output
    assert "visible-marker" in result.output
    assert secret not in result.output


def test_runner_uses_explicit_cwd_and_inherits_when_none(tmp_path, monkeypatch):
    from hermes_cli.quick_command_runner import run_quick_command

    host = tmp_path / "host"
    target = tmp_path / "target"
    host.mkdir()
    target.mkdir()
    monkeypatch.chdir(host)
    command = _python_command("import os; print(os.getcwd())")

    explicit = run_quick_command(command, cwd=str(target))
    inherited = run_quick_command(command)

    assert explicit.output == str(target)
    assert inherited.output == str(host)


def test_runner_keeps_a_redaction_aware_lookahead_at_a_stream_boundary(monkeypatch):
    from agent import redact
    import hermes_cli.quick_command_runner as runner

    monkeypatch.setattr(redact, "_REDACT_ENABLED", True)
    marker = "sk-proj-abc123def456ghi789jkl012mno345"
    # Generate the padding in the child so the command line itself stays short on Windows.
    prefix_len = runner._OUTPUT_LIMIT - len("\nOPENAI_API_KEY=") - 12
    command = _python_command(
        "import sys; "
        f"sys.stdout.write('x' * {prefix_len} + '\\nOPENAI_API_KEY={marker}\\n')"
    )
    result = runner.run_quick_command(command)

    assert result.returncode == 0
    assert marker not in result.output
    assert "sk-proj-" not in result.output
    assert "OPENAI_API_KEY" not in result.output
    assert "x" * 10 in result.output


def test_runner_enforces_per_stream_utf8_byte_cap(monkeypatch):
    import hermes_cli.quick_command_runner as runner

    monkeypatch.setattr(runner, "_OUTPUT_LIMIT", 257)  # split a four-byte character
    monkeypatch.setattr(runner, "_REDACTION_LOOKAHEAD", 64)
    result = runner.run_quick_command(
        _python_command("import sys; sys.stdout.buffer.write(chr(0x1f642).encode('utf-8') * 1000)"))

    assert result.returncode == 0
    assert "truncated" in result.output
    body = result.output.split("\n[output truncated", 1)[0]
    assert body == "🙂" * (runner._OUTPUT_LIMIT // 4)


def test_runner_applies_display_cap_after_joining_and_redacting(monkeypatch):
    import hermes_cli.quick_command_runner as runner

    monkeypatch.setattr(runner, "_OUTPUT_LIMIT", 4096)
    result = runner.run_quick_command(
        _python_command("import sys; print('x' * 10000); print('y' * 10000, file=sys.stderr)"),
        output_limit=4000,
    )

    assert result.returncode == 0
    assert len(result.output) == 4000
    assert set(result.output) == {"x"}


@pytest.mark.platforms("posix")
def test_runner_owns_a_process_group_unless_inside_slash_worker(monkeypatch):
    import hermes_cli.quick_command_runner as runner

    original = subprocess.Popen
    calls = []

    def spawn(*args, **kwargs):
        calls.append(kwargs.copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    command = _python_command("print('group-check')")
    assert runner.run_quick_command(command).output == "group-check"
    assert calls[-1]["stdin"] == subprocess.DEVNULL
    assert calls[-1]["process_group"] == 0
    assert runner.run_quick_command(command, in_slash_worker=True).output == "group-check"
    assert "process_group" not in calls[-1]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("launcher_exits", [False, True])
def test_runner_timeout_kills_descendants_and_drains_output(tmp_path, launcher_exits):
    from tests.waiting import pid_gone, wait_until
    from hermes_cli.quick_command_runner import run_quick_command

    # Even after the launcher exits, its child holds both output pipes open.
    pid_path = tmp_path / "child.pid"
    code = (
        "import subprocess,sys,threading; from pathlib import Path; "
        "child=subprocess.Popen([sys.executable,'-c','import threading; threading.Event().wait(30)']); "
        f"Path({str(pid_path)!r}).write_text(str(child.pid))"
    )
    if not launcher_exits:
        code += "; threading.Event().wait(30)"
    result = run_quick_command(_python_command(code), timeout=2.0)

    assert result.timed_out
    assert result.returncode is None
    child_pid = int(pid_path.read_text())

    wait_until(lambda: pid_gone(child_pid), timeout=10, what="timed-out quick-command child to stop")
    assert not any(t.name == "quick-command-output" and t.is_alive() for t in threading.enumerate())


@pytest.mark.platforms("posix")
def test_runner_cancellation_cleans_up_before_propagating(monkeypatch):
    import hermes_cli.quick_command_runner as runner

    original_join = threading.Thread.join
    original_spawn = subprocess.Popen
    spawned = []
    interrupted = False

    def spawn(*args, **kwargs):
        proc = original_spawn(*args, **kwargs)
        spawned.append(proc)
        return proc

    def join(thread, *args, **kwargs):
        nonlocal interrupted
        if thread.name == "quick-command-output" and not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        return original_join(thread, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setattr(threading.Thread, "join", join)
    with pytest.raises(KeyboardInterrupt):
        runner.run_quick_command(_python_command("import signal; signal.pause()"))

    assert spawned[0].poll() is not None
    assert not any(t.name == "quick-command-output" and t.is_alive() for t in threading.enumerate())


@pytest.mark.platforms("posix")
def test_runner_reader_start_failure_closes_process_and_pipes(monkeypatch):
    import hermes_cli.quick_command_runner as runner

    original = threading.Thread.start
    count = 0

    def start(thread):
        nonlocal count
        if thread.name == "quick-command-output":
            count += 1
            if count == 2:
                raise RuntimeError("reader could not start")
        return original(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    result = runner.run_quick_command(_python_command("import signal; signal.pause()"))

    assert result == runner.QuickCommandResult(error="reader could not start")
    assert not any(t.name == "quick-command-output" and t.is_alive() for t in threading.enumerate())


@pytest.mark.platforms("windows")
def test_runner_executes_through_native_windows_process_path(monkeypatch):
    from hermes_cli.quick_command_runner import run_quick_command

    command = _python_command("print('windows-marker')")
    original = subprocess.Popen
    calls = []

    def spawn(cmd, *args, **kwargs):
        if cmd == command:
            calls.append(kwargs)
        return original(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    result = run_quick_command(command)

    assert result.returncode == 0
    assert result.output == "windows-marker"
    assert calls[0]["creationflags"] & subprocess.CREATE_NO_WINDOW
    assert calls[0]["stdin"] == subprocess.DEVNULL
    assert "process_group" not in calls[0]
