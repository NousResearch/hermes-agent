"""``hermes swarm race`` when its terminal is closed: the same clean end as Ctrl-C."""

from __future__ import annotations

import os
import signal
import subprocess
import sys

import pytest

from agent.swarm.race_board import Board
from hermes_constants import get_hermes_home
from tests.waiting import wait_until

pytestmark = pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX terminals only")

# The real command; only the agent is scripted.
_CLI = """
import argparse, pathlib, sys
from agent.swarm import runtime
from hermes_cli.swarm_verbs import race
def agent(prompt, *, cwd=None, **_):
    pathlib.Path(cwd, "value.txt").write_text("20\\n", encoding="utf-8")
    return runtime.AgentRun("TRIED: it", None, "completed", [], "c1")
runtime.run_agent = agent
parser = argparse.ArgumentParser()
race.register(parser.add_subparsers())
args = parser.parse_args(["race", *sys.argv[1:]])
sys.exit(args.func(args))
"""


@pytest.mark.parametrize("nohup", [False, True])
def test_a_closed_terminal_ends_the_race_cleanly(tmp_path, nohup):
    repo, started, go = tmp_path / "repo", tmp_path / "started", tmp_path / "go"
    repo.mkdir()
    (repo / "value.txt").write_text("10\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".worktrees/\n", encoding="utf-8")
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s"]):
        subprocess.run(["git", *args], cwd=repo, check=True, stdin=subprocess.DEVNULL)
    score = (f'if [ "$(cat value.txt)" = 20 ]; then touch {started}; while [ ! -e {go} ]; do sleep 0.1; done; fi; '
             "cat value.txt")
    command = [sys.executable, "-c", _CLI, "raise it", "--score", score, "--higher", "--rounds", "1",
               "--editable", "value.txt"]
    terminal, side = os.openpty()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    race = subprocess.Popen((["nohup"] if nohup else []) + command, cwd=repo, env=env, stdin=subprocess.DEVNULL,
                            stdout=side, stderr=side)
    os.close(side)
    try:
        wait_until(started.exists, timeout=60)
        os.close(terminal)  # every later print fails
        race.send_signal(signal.SIGHUP)  # windows-footgun: ok -- POSIX-only test
        race.send_signal(signal.SIGHUP)  # windows-footgun: ok -- the shell passes on a second one
        if nohup:
            go.touch()
        race.wait(60)
    finally:
        race.kill()
        race.wait()
    board = Board.load()
    assert board.stopped == ("all attempts are used" if nohup else "you stopped it")
    assert board.attempts[0].status == ("new_best" if nohup else "cut_off")
    assert list((repo / ".worktrees").iterdir()) == []
    assert get_hermes_home()
