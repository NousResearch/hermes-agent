"""``hermes dashboard`` / ``hermes serve`` say they are deprecated: one line on a terminal's stderr when the server
starts, and an epilog in ``--help``. Print-only: piped output (whose first line is the sentinel Desktop, remote
launchers and supervisors read) is unchanged, and Desktop's own backend gets no line."""
import io
import os
import pty
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from hermes_cli import main_dashboard
from hermes_cli.subcommands.dashboard import DASHBOARD_DEPRECATION, SERVE_DEPRECATION, build_serve_parser

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("headless, text", [(True, SERVE_DEPRECATION), (False, DASHBOARD_DEPRECATION)])
def test_one_line_on_a_terminals_stderr_before_the_server_starts(monkeypatch, capsys, headless, text):
    monkeypatch.setattr(main_dashboard, "_is_desktop_owned_backend", lambda: False)
    monkeypatch.setattr(sys, "stderr", _Tty())
    seen = []
    main_dashboard._start_dashboard_server(lambda **kw: seen.append(kw), headless=headless, port=1)
    assert seen == [{"headless": headless, "port": 1}]
    assert capsys.readouterr().out == "" and sys.stderr.getvalue() == f"⚠ {text}\n"


@pytest.mark.parametrize("tty, desktop", [(False, False), (True, True)])
def test_piped_output_and_desktops_own_backend_get_no_line(monkeypatch, capsys, tty, desktop):
    monkeypatch.setattr(main_dashboard, "_is_desktop_owned_backend", lambda: desktop)
    if tty:
        monkeypatch.setattr(sys, "stderr", _Tty())
    main_dashboard._start_dashboard_server(lambda **kw: None, headless=True)
    assert capsys.readouterr() == ("", "")
    if tty:
        assert sys.stderr.getvalue() == ""


def test_a_failing_notice_never_stops_the_server(monkeypatch, capsys):
    def broken():
        raise RuntimeError("boom")
    monkeypatch.setattr(main_dashboard, "_is_desktop_owned_backend", broken)
    monkeypatch.setattr(sys, "stderr", _Tty())
    started = []
    main_dashboard._start_dashboard_server(lambda **kw: started.append(1), headless=False)
    assert started == [1] and sys.stderr.getvalue() == ""


def test_the_wording_says_what_replaces_each():
    assert "deprecated" in DASHBOARD_DEPRECATION and "Webapp and Hermes Desktop" in DASHBOARD_DEPRECATION
    assert "`hermes update` moves a running dashboard to the gateway" in DASHBOARD_DEPRECATION
    assert "removed in a later release" in DASHBOARD_DEPRECATION
    assert "deprecated as a way to host chats" in SERVE_DEPRECATION
    assert "Desktop, the Webapp and the mobile apps" in SERVE_DEPRECATION


def _help(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    return subprocess.run([sys.executable, "-m", "hermes_cli.main", *args, "--help"], cwd=str(REPO_ROOT), env=env,
                          capture_output=True, text=True, timeout=120, check=False)


@pytest.mark.parametrize("command, text", [("serve", SERVE_DEPRECATION), ("dashboard", DASHBOARD_DEPRECATION)])
def test_help_carries_the_notice_and_the_desktop_capability_probe_still_matches(tmp_path, command, text):
    res = _help(command)
    assert res.returncode == 0
    flat = " ".join(res.stdout.split())
    assert " ".join(text.split()) in flat
    if command == "serve":  # what Desktop's SSH probe greps for in `serve --help`
        assert "--ssh-session-token-file" in res.stdout and "--ssh-owner-nonce" in res.stdout
        lean = " ".join(build_serve_parser(cmd_dashboard=lambda a: None).format_help().split())
        assert " ".join(text.split()) in lean


def _start(tmp_path: Path, argv: list[str], *, tty: bool, **extra):
    """Start ``hermes ARGV``; stdout is a pipe, stderr a terminal when *tty*."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("HERMES_DESKTOP", "HERMES_DASHBOARD_SESSION_TOKEN", "HERMES_DESKTOP_READY_FILE")}
    env.update(HERMES_HOME=str(home), HOME=str(tmp_path), PYTHONPATH=str(REPO_ROOT), PYTHONUNBUFFERED="1", **extra)
    master, slave = pty.openpty() if tty else (None, None)
    proc = subprocess.Popen([sys.executable, "-m", "hermes_cli.main", *argv], cwd=str(REPO_ROOT), env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=slave if tty else subprocess.PIPE, text=True)
    if tty:
        os.close(slave)
    err_stream = open(master, encoding="utf-8", errors="replace") if tty else proc.stderr
    out: list[str] = []
    err: list[str] = []
    ready = threading.Event()

    def pump(stream, sink, mark=None):
        try:
            for line in stream:
                sink.append(line)
                if mark and mark in line:
                    ready.set()
        except OSError:  # the terminal closes with the child
            pass
    threading.Thread(target=pump, args=(proc.stdout, out, "_READY port="), daemon=True).start()
    threading.Thread(target=pump, args=(err_stream, err), daemon=True).start()
    hit = ready.wait(180)
    return proc, out, err, hit


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("tty, desktop, says", [(True, False, True), (True, True, False), (False, False, False)])
def test_a_real_serve_keeps_stdout_and_says_it_once_on_a_terminal(tmp_path, tty, desktop, says):
    extra = {"HERMES_DESKTOP": "1", "HERMES_DASHBOARD_SESSION_TOKEN": "t" * 32} if desktop else {}
    proc, out, err, ready = _start(tmp_path, ["serve", "--port", "0"], tty=tty, **extra)
    try:
        assert ready, "".join(err)[-3000:]
    finally:
        proc.terminate()
        proc.wait(30)
    sentinels = [line for line in out if "_READY port=" in line]
    assert [line.split()[0] for line in sentinels] == ["HERMES_BACKEND_READY", "HERMES_DASHBOARD_READY"]
    assert not any("deprecated" in line for line in out)
    notices = [line for line in err if "deprecated as a way to host chats" in line]
    assert len(notices) == (1 if says else 0)
