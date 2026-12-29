"""Real child output must drain even when no interactive console is consuming it."""

import contextlib
import logging
import os
import signal
import subprocess
import sys

import pytest

from hermes_cli.desktop_console import desktop_console_output, desktop_launch_notice
from tests.waiting import wait_until


@pytest.mark.platforms("windows")
def test_packaged_console_output_drains_both_streams(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="hermes_cli.desktop")

    def blocked_console(*args, **kwargs):
        raise AssertionError("packaged startup attempted a synchronous console write")

    monkeypatch.setattr("builtins.print", blocked_console)
    desktop_launch_notice("Starting Hermes")
    with desktop_console_output(source_mode=False) as streams:
        result = subprocess.run(
            [sys.executable, "-c", "import sys; sys.stdout.write('x'*131072); "
             "sys.stdout.flush(); sys.stderr.write('diagnostic\\n'); sys.exit(7)"],
            timeout=15, check=False, **streams,
        )
    assert result.returncode == 7
    messages = [record.getMessage() for record in caplog.records]
    assert sum(message.count("x") for message in messages) == 131072
    assert any("diagnostic" in message for message in messages)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("level", [logging.WARNING, logging.ERROR])
def test_stderr_survives_logging_threshold(caplog, level):
    caplog.set_level(level, logger="hermes_cli.desktop")
    with desktop_console_output(source_mode=False) as streams:
        result = subprocess.run(
            [sys.executable, "-c", "import sys; print('ordinary-output'); "
             "sys.stderr.write('fatal-diagnostic\\n'); sys.exit(7)"],
            timeout=15, check=False, **streams,
        )
    assert result.returncode == 7
    messages = [record.getMessage() for record in caplog.records]
    assert any("fatal-diagnostic" in message for message in messages)
    assert not any("ordinary-output" in message for message in messages)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_complete_records_reach_redacted_logs(tmp_path, monkeypatch, caplog, stream):
    import hermes_logging

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    hermes_logging._reset_queued_handlers()
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.INFO, logger="hermes_cli.desktop")
    secret = "synthetic-boundary-credential"
    payload = (
        b" " * (8192 - len(b"API_KEY=")) + b"API_KEY=" + secret.encode() + b"\n"
        + b"u" * 8191 + "\u20ac\n".encode()
        + b"oversized-start API_KEY=" + secret.encode() + b"z" * 262144
        + b"oversized-end\nrecovered\ntail " + "\u20ac".encode()
    )
    payload_path = tmp_path / "child-output.bin"
    payload_path.write_bytes(payload)
    try:
        log_dir = hermes_logging.setup_logging(hermes_home=tmp_path, log_level="INFO", mode="gui")
        with desktop_console_output(source_mode=False) as streams:
            result = subprocess.run(
                [sys.executable, "-c", "import pathlib, sys; "
                 "data = pathlib.Path(sys.argv[1]).read_bytes(); "
                 "out = getattr(sys, sys.argv[2]).buffer; "
                 "[(out.write(data[i:i+997]), out.flush()) for i in range(0, len(data), 997)]",
                 str(payload_path), stream],
                timeout=15, check=False, **streams,
            )
        assert result.returncode == 0
        hermes_logging.flush_log_queue()
        text = (log_dir / "agent.log").read_text(encoding="utf-8")
        assert secret not in text
        assert "u" * 8191 + "\u20ac" in text
        assert "\ufffd" not in text
        assert "oversized-start" not in text and "oversized-end" not in text
        assert "recovered" in text and "tail \u20ac" in text
        assert "omitted" in text.lower()
        gui_text = (log_dir / "gui.log").read_text(encoding="utf-8")
        assert "recovered" in gui_text and secret not in gui_text
    finally:
        hermes_logging._reset_queued_handlers()


def test_source_launch_keeps_interactive_streams():
    with desktop_console_output(source_mode=True) as streams:
        assert streams == {}


# Stands in for Electron with a chat running: Ctrl-C opens a question instead of closing the app.
_APP = """#!{python}
import os
import signal

def tell(line):
    with open({log!r}, "a", encoding="utf-8") as log:
        log.write(line + "\\n")

# Read signals in order from a pipe. Handlers can interrupt each other, signal.pause() can sleep through a signal, and
# macOS sigwait() returns garbage when two arrive together.
received, wakeup = os.pipe()
os.set_blocking(wakeup, False)
signal.set_wakeup_fd(wakeup)
for number in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
    signal.signal(number, lambda *_: None)
tell(str(os.getpid()))
while (number := os.read(received, 1)[0]) == signal.SIGINT:
    tell("asked")
tell("answered" if number == signal.SIGUSR1 else "closed without an answer")
"""

# `hermes desktop --source --skip-build` on a prepared tree, minus the host probes before the launch.
_HERMES_DESKTOP = """
import argparse
import signal
import sys
from pathlib import Path
from hermes_cli import main, main_desktop

signal.signal(signal.SIGINT, signal.default_int_handler)  # A test run in a script's background ignores it.
main.PROJECT_ROOT = Path(sys.argv[1])
main_desktop._desktop_launch_env = lambda args: ({}, [])
main_desktop._register_linux_desktop_entry = lambda **kw: None
main_desktop.cmd_gui(argparse.Namespace(source=True, skip_build=True))
"""


@pytest.fixture
def hermes_desktop(tmp_path, request):
    """`hermes desktop` running in its own process group, as in a terminal; its app's pid and log; its output."""
    log, output = tmp_path / "app.log", tmp_path / "output.log"
    log.touch()
    desktop = tmp_path / "hermes-agent" / "apps" / "desktop"
    electron = desktop / "node_modules" / "electron"
    (electron / "dist").mkdir(parents=True)
    (electron / "package.json").write_text("{}", encoding="utf-8")
    (electron / "path.txt").write_text("electron", encoding="utf-8")
    (desktop / "dist").mkdir()
    (desktop / "dist" / "index.html").touch()
    (desktop / "package.json").write_text("{}", encoding="utf-8")
    app = electron / "dist" / "electron"
    app.write_text(_APP.format(python=sys.executable, log=str(log)), encoding="utf-8")
    app.chmod(0o755)
    pipe_reader, pipe = os.pipe()
    without_stdout = ["sh", "-c", 'exec "$@" >&-', "sh"] if getattr(request, "param", "") == "closed" else []
    with output.open("wb") as stream:
        process = subprocess.Popen(
            [*without_stdout, sys.executable, "-X", "utf8", "-c", _HERMES_DESKTOP, str(tmp_path / "hermes-agent")],
            stdout=pipe if getattr(request, "param", "") == "piped" else stream, stderr=stream, start_new_session=True,
        )
    os.close(pipe)
    try:
        app_pid = int(wait_until(lambda: log.read_text(encoding="utf-8"), timeout=30, what="the app opened"))
        os.close(pipe_reader)  # Ctrl-C ends `| tee log` before the launcher.
        yield (process, app_pid, lambda: log.read_text(encoding="utf-8").splitlines()[1:],
               lambda: output.read_text(encoding="utf-8"))
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):  # macOS: EPERM once the whole group has exited.
            os.killpg(process.pid, signal.SIGKILL)  # windows-footgun: ok (POSIX-only fixture)
        process.wait(timeout=30)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("sender", ["terminal", "launcher only"])
def test_ctrl_c_leaves_the_app_open_until_its_question_is_answered(hermes_desktop, sender):
    """The launcher SIGKILLed the app 250 ms after Ctrl-C, under its "still working" question."""
    process, app_pid, app_log, output = hermes_desktop

    interrupt = os.killpg if sender == "terminal" else os.kill  # windows-footgun: ok (POSIX-only test)
    interrupt(process.pid, signal.SIGINT)
    wait_until(lambda: "Waiting for Hermes Desktop" in output(), what="the launcher waited for the app")
    wait_until(lambda: "asked" in app_log(), what="the app asked")
    assert process.poll() is None
    os.kill(app_pid, signal.SIGUSR1)  # windows-footgun: ok (POSIX-only test)

    assert process.wait(timeout=30) == 0
    assert app_log()[-1] == "answered"
    assert "closed" in output().lower()
    assert "Traceback" not in output()  # #59848


@pytest.mark.platforms("posix")
def test_a_second_ctrl_c_closes_the_app_without_an_answer(hermes_desktop):
    process, _app_pid, app_log, output = hermes_desktop

    os.killpg(process.pid, signal.SIGINT)  # windows-footgun: ok (POSIX-only test)
    wait_until(lambda: "Waiting for Hermes Desktop" in output(), what="the launcher waited for the app")
    os.killpg(process.pid, signal.SIGINT)  # windows-footgun: ok (POSIX-only test)

    assert process.wait(timeout=30) == 0
    assert app_log()[-1] == "closed without an answer"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("hermes_desktop", ["piped", "closed"], indirect=True)
def test_the_launcher_keeps_waiting_when_nobody_can_read_its_output(hermes_desktop):
    process, _app_pid, app_log, output = hermes_desktop

    os.kill(process.pid, signal.SIGINT)
    wait_until(lambda: app_log() == ["asked"], what="the launcher passed Ctrl-C on")
    os.killpg(process.pid, signal.SIGINT)  # windows-footgun: ok (POSIX-only test)

    assert process.wait(timeout=30) == 0
    assert app_log()[-1] == "closed without an answer"
    assert output() == ""  # No traceback or shutdown error for the lines nobody can read.
