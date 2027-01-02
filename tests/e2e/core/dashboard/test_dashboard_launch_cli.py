"""``hermes dashboard`` hands the browser its session token through a one-use launch link, and only
on a terminal: output that goes to a pipe or a service manager's log never carries a live link.

Real CLI processes over real loopback sockets: the first ``hermes dashboard`` writes to a pipe (as under
a service manager); a second one, run from a terminal (a pty), reattaches to it and prints a link minted
with the token the first wrote user-only beside its host record. Spending that link over a real socket
runs the Linux owner check on the connection.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

import pytest

from . import _helpers as H

pytestmark = pytest.mark.platforms("linux")

_INSTRUCTION = "Run `hermes dashboard` in a terminal"


@pytest.fixture(scope="module")
def dash(tmp_path_factory: pytest.TempPathFactory):
    sb = H.make_sandbox(tmp_path_factory.mktemp("dash-launch"))
    d = H.Dashboard(sb, sb.root / "dashboard.log")
    try:
        yield d
    finally:
        d.close()
        sb.finish()


def _second_dashboard(dash: H.Dashboard, *, terminal: bool) -> str:
    argv = [sys.executable, "-m", "hermes_cli.main", "dashboard", "--no-open", "--skip-build"]
    env = dash.sb.env({"HERMES_WEB_DIST": str(dash.sb.root / "web_dist")})
    if not terminal:
        done = subprocess.run(argv, cwd=str(dash.sb.home), env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=120, check=False)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout
    import pty  # POSIX-only (termios): imported where the Linux-only suite needs it

    leader, follower = pty.openpty()
    try:
        proc = subprocess.Popen(argv, cwd=str(dash.sb.home), env=env, stdin=subprocess.DEVNULL,
                                stdout=follower, stderr=subprocess.STDOUT)
        os.close(follower)
        chunks = []
        while True:
            try:
                chunk = os.read(leader, 4096)
            except OSError:  # EIO: the child closed the terminal
                break
            if not chunk:
                break
            chunks.append(chunk)
        assert proc.wait(timeout=120) == 0, b"".join(chunks).decode(errors="replace")
    finally:
        os.close(leader)
    return b"".join(chunks).decode(errors="replace")


def test_a_dashboard_writing_to_a_pipe_logs_no_live_link(dash: H.Dashboard):
    log = dash.log_tail(100_000)
    assert "/webapp/launch" not in log
    assert _INSTRUCTION in log


def test_a_second_dashboard_without_a_terminal_prints_no_live_link(dash: H.Dashboard):
    printed = _second_dashboard(dash, terminal=False)
    assert "already running" in printed and "/webapp/launch" not in printed
    assert _INSTRUCTION in printed


def test_a_second_dashboard_in_a_terminal_prints_a_link_that_signs_a_tab_in(dash: H.Dashboard):
    printed = _second_dashboard(dash, terminal=True)
    links = H._LAUNCH_RE.findall(printed)
    assert len(links) == 1, printed
    link = links[0]
    assert link.startswith(dash.base + "/webapp/launch#")
    assert "valid for 30 seconds" in printed

    page = dash.http.get("/webapp/launch")
    assert page.status_code == 200 and dash.token not in page.text
    ticket = parse_qs(urlsplit(link).fragment)["ticket"][0]
    spent = dash.http.post("/webapp/window-session", headers={"Origin": dash.base, "X-Hermes-Window-Ticket": ticket})
    assert spent.status_code == 200, spent.text
    assert spent.json()["token"] == dash.token
    assert dash.http.get("/api/config", headers={H.TOKEN_HEADER: spent.json()["token"]}).status_code == 200
    again = dash.http.post("/webapp/window-session", headers={"Origin": dash.base, "X-Hermes-Window-Ticket": ticket})
    assert again.status_code == 403
    assert re.search(r"Managing profile 'default'", printed)
