"""``hermes dashboard`` / ``hermes serve`` say they are deprecated: one line on a terminal's stderr once the server is
ready, and an epilog in ``--help``. Print-only: the first line a program reads (the ready or port-in-use sentinel)
stays first, piped or on one terminal with stderr; a refusal prints what it always did; a backend an app starts for
itself (``--isolated``, ``HERMES_DESKTOP``) gets no line."""
import io
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from hermes_cli import main_dashboard
from hermes_cli.subcommands import dashboard as dashboard_cmd
from hermes_cli.subcommands.dashboard import DASHBOARD_DEPRECATION, SERVE_DEPRECATION, build_serve_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
_DRY_RUN = "`hermes gateway migrate --backends --apply --dry-run`"


class _Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize("headless, text", [(True, SERVE_DEPRECATION), (False, DASHBOARD_DEPRECATION)])
def test_one_line_on_a_terminals_stderr(monkeypatch, capsys, headless, text):
    monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    monkeypatch.setattr(sys, "stderr", _Tty())
    dashboard_cmd.print_deprecation_notice(headless=headless, isolated=False)
    assert capsys.readouterr().out == "" and sys.stderr.getvalue() == f"⚠ {text}\n"


@pytest.mark.parametrize("tty, isolated, desktop", [(False, False, None), (True, True, None), (True, False, "1"),
                                                    (True, False, "0")])
def test_piped_output_and_a_backend_an_app_starts_get_no_line(monkeypatch, capsys, tty, isolated, desktop):
    if desktop is None:
        monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    else:
        monkeypatch.setenv("HERMES_DESKTOP", desktop)
    if tty:
        monkeypatch.setattr(sys, "stderr", _Tty())
    dashboard_cmd.print_deprecation_notice(headless=True, isolated=isolated)
    assert capsys.readouterr() == ("", "")
    if tty:
        assert sys.stderr.getvalue() == ""


def test_a_failing_notice_never_raises(monkeypatch):
    class _Broken(_Tty):
        def write(self, s):
            raise OSError("closed")
    monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    monkeypatch.setattr(sys, "stderr", _Broken())
    dashboard_cmd.print_deprecation_notice(headless=False, isolated=False)


def test_nothing_is_printed_before_the_server_starts(monkeypatch, capsys):
    monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    monkeypatch.setattr(sys, "stderr", _Tty())
    seen = []
    main_dashboard._start_dashboard_server(lambda **kw: seen.append(kw), headless=True, port=1)
    assert seen == [{"headless": True, "port": 1}]
    assert capsys.readouterr().out == "" and sys.stderr.getvalue() == ""


def test_the_wording_says_what_replaces_each_and_promises_no_move():
    assert "deprecated" in DASHBOARD_DEPRECATION
    assert "the gateway's Webapp (`hermes webapp`) and Hermes Desktop replace it" in DASHBOARD_DEPRECATION
    assert _DRY_RUN in DASHBOARD_DEPRECATION
    for text in (DASHBOARD_DEPRECATION, SERVE_DEPRECATION):
        assert "hermes update" not in text and "moves" not in text
    assert "deprecated as a way to host chats" in SERVE_DEPRECATION
    assert "Desktop, the Webapp and the mobile apps" in SERVE_DEPRECATION


def test_no_docs_copy_of_the_dashboard_wording_promises_a_move():
    # The web banner's copy is checked by web/src/components/DashboardDeprecatedBanner.test.tsx.
    copies = ["website/docs/reference/cli-commands.md", "website/docs/user-guide/features/web-dashboard.md"]
    for rel in copies:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "`hermes update` moves" not in text, rel
        assert _DRY_RUN in text, rel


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


def _env(tmp_path: Path, **extra) -> dict:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("HERMES_DESKTOP", "HERMES_DASHBOARD_SESSION_TOKEN", "HERMES_DESKTOP_READY_FILE")}
    env.update(HERMES_HOME=str(home), HOME=str(tmp_path), PYTHONPATH=str(REPO_ROOT), PYTHONUNBUFFERED="1", **extra)
    return env


def _settle(lines: list[str]) -> None:
    """Give the line that follows the ready sentinel up to 3s to arrive (bounded poll; absent when no notice)."""
    for _ in range(30):
        if any("deprecated" in line for line in lines):
            return
        threading.Event().wait(0.1)


def _pump(stream, sink, ready, mark):
    try:
        for line in stream:
            sink.append(line)
            if mark in line:
                ready.set()
    except OSError:  # the terminal closes with the child
        pass


def _start(tmp_path: Path, argv: list[str], *, tty: bool, **extra):
    """Start ``hermes ARGV``; stdout is a pipe, stderr a terminal when *tty*."""
    import pty  # POSIX only: imported here so the module still collects (and skips) elsewhere

    master, slave = pty.openpty() if tty else (None, None)
    proc = subprocess.Popen([sys.executable, "-m", "hermes_cli.main", *argv], cwd=str(REPO_ROOT),
                            env=_env(tmp_path, **extra), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=slave if tty else subprocess.PIPE, text=True)
    if tty:
        os.close(slave)
    err_stream = open(master, encoding="utf-8", errors="replace") if tty else proc.stderr
    out: list[str] = []
    err: list[str] = []
    ready = threading.Event()
    threading.Thread(target=_pump, args=(proc.stdout, out, ready, "_READY port="), daemon=True).start()
    threading.Thread(target=_pump, args=(err_stream, err, threading.Event(), "\0"), daemon=True).start()
    hit = ready.wait(180)
    return proc, out, err, hit


def _start_merged(tmp_path: Path, argv: list[str], **extra):
    """Run ``hermes ARGV`` with stdout and stderr on one terminal until it exits, or until shortly after its ready
    line (then stop it); returns the exit code and the non-blank lines it printed."""
    import pty  # POSIX only

    master, slave = pty.openpty()
    proc = subprocess.Popen([sys.executable, "-m", "hermes_cli.main", *argv], cwd=str(REPO_ROOT),
                            env=_env(tmp_path, **extra), stdin=subprocess.DEVNULL, stdout=slave, stderr=slave)
    os.close(slave)
    lines: list[str] = []
    ready = threading.Event()
    reader = threading.Thread(target=_pump, args=(open(master, encoding="utf-8", errors="replace"), lines, ready,
                                                  "_READY port="), daemon=True)
    reader.start()
    try:
        deadline = 180.0
        while deadline > 0 and proc.poll() is None and not ready.is_set():
            ready.wait(0.2)
            deadline -= 0.2
        if ready.is_set():
            _settle(lines)
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(30)
        reader.join(10)
    return proc.returncode, [line.rstrip("\r\n") for line in lines if line.strip()]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("argv, tty, extra, says", [
    (["serve", "--port", "0"], True, {}, True),
    (["serve", "--port", "0"], True, {"HERMES_DESKTOP": "1", "HERMES_DASHBOARD_SESSION_TOKEN": "t" * 32}, False),
    (["serve", "--port", "0"], True, {"HERMES_DESKTOP": "1"}, False),
    (["serve", "--isolated", "--port", "0"], True, {}, False),
    (["serve", "--port", "0"], False, {}, False),
])
def test_a_real_serve_keeps_stdout_and_says_it_once_on_a_terminal(tmp_path, argv, tty, extra, says):
    proc, out, err, ready = _start(tmp_path, argv, tty=tty, **extra)
    try:
        assert ready, "".join(err)[-3000:]
        _settle(err)
    finally:
        proc.terminate()
        proc.wait(30)
    sentinels = [line for line in out if "_READY port=" in line]
    assert [line.split()[0] for line in sentinels] == ["HERMES_BACKEND_READY", "HERMES_DASHBOARD_READY"]
    assert not any("deprecated" in line for line in out)
    notices = [line for line in err if "deprecated as a way to host chats" in line]
    assert len(notices) == (1 if says else 0)


@pytest.mark.platforms("posix")
def test_on_one_terminal_the_ready_line_comes_first_and_the_notice_after_it(tmp_path):
    _, lines = _start_merged(tmp_path, ["serve", "--port", "0"])
    assert lines and lines[0].startswith("HERMES_BACKEND_READY port="), lines[:5]
    notices = [i for i, line in enumerate(lines) if "deprecated as a way to host chats" in line]
    assert len(notices) == 1 and notices[0] > 1, lines[:8]


@pytest.mark.platforms("posix")
def test_on_one_terminal_a_port_in_use_refusal_prints_no_notice_and_its_sentinel_first(tmp_path):
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        code, lines = _start_merged(tmp_path, ["serve", "--port", str(occupied.getsockname()[1])])
    assert code == 75, lines
    assert lines and lines[0].startswith("BACKEND_PORT_IN_USE port="), lines[:5]
    assert not any("deprecated" in line for line in lines), lines
