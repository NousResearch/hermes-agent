"""Score race: code scores every attempt, and only a better result that repeats is kept.

Real git repositories, real score commands; only the agent is scripted.
"""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.swarm import race_board as rb
from agent.swarm.race import Race, RaceSpec
from agent.swarm.race_board import Board
from agent.swarm.race_score import read_number
from agent.swarm.race_tree import RaceError

SCORE = "cat value.txt"


def sh(cwd, *args) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          encoding="utf-8", stdin=subprocess.DEVNULL).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "value.txt").write_text("10\n")
    (root / "score.sh").write_text("cat value.txt\n")
    (root / ".gitignore").write_text(".worktrees/\n")
    sh(root, "init", "-q", "-b", "main")
    sh(root, "add", ".")
    sh(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "start")
    return root


def scripted(*steps):
    """An agent per step: a dict of files to write, or an exception to raise. Keeps the prompts."""
    todo, lock, prompts = list(steps), threading.Lock(), []

    def run_agent(prompt, *, label=None, cwd=None, **_):
        with lock:
            step = todo.pop(0)
            prompts.append(prompt)
        if isinstance(step, Exception):
            raise step
        for name, text in step.items():
            (Path(cwd) / name).write_text(text)
        return SimpleNamespace(text=f"done\nTRIED: wrote {sorted(step)}", data=None, status="completed",
                               checks=[], child_id="c1")

    run_agent.prompts = prompts
    return run_agent


def race(repo, agent, command=SCORE, direction="higher", **kw) -> Board:
    return Race(RaceSpec("raise it", command, direction, **{"rounds": 9, "editable": ["value.txt"], **kw}), str(repo), run_agent=agent).run()


def test_only_a_better_verified_result_moves_the_best_branch(repo):
    agent = scripted({"value.txt": "20\n"}, {"value.txt": "5\n"}, RuntimeError("boom"),
                     {"score.sh": "echo 999\n"}, {"value.txt": "30\n"})
    board = race(repo, agent, command="sh score.sh", rounds=5, patience=5)

    assert [a.status for a in board.attempts] == [rb.NEW_BEST, rb.NOT_BETTER, rb.CRASHED, rb.REJECTED, rb.NEW_BEST]
    assert [a.readings for a in board.attempts] == [[20, 20], [5], [], [], [30, 30]]
    assert [a.base for a in board.attempts] == [0, 1, 1, 1, 1]
    assert "score.sh" in board.attempts[3].reason
    assert sh(repo, "show", f"{board.best_branch}:value.txt") == "30"
    assert sh(repo, "show", f"{board.attempts[1].branch}:value.txt") == "5"
    # The user's own checkout is where they left it.
    assert sh(repo, "branch", "--show-current") == "main"
    assert sh(repo, "status", "--porcelain") == ""
    assert sh(repo, "rev-parse", "main") == board.start_commit
    assert len(sh(repo, "worktree", "list").splitlines()) == 1


def test_a_fresh_agent_gets_the_record_and_the_best_files(repo):
    agent = scripted({"value.txt": "20\n"}, {"value.txt": "5\n"}, {"value.txt": "21\n"})
    board = race(repo, agent, rounds=3)
    assert "Already tried" not in agent.prompts[0]
    assert "#1 (new best, score 20 then 20): wrote ['value.txt']" in agent.prompts[2]
    assert "#2 (not better, score 5)" in agent.prompts[2]
    assert "It holds attempt #1" in agent.prompts[2]
    assert Board.load(board.id).render() == Board.load().render() == board.render()


def test_a_lucky_reading_is_not_a_new_best(repo, tmp_path):
    """The second reading of the changed file falls back into the old range."""
    count = tmp_path / "count"
    command = f'echo x >> {count}; if [ "$(cat value.txt)" = 20 ] && [ $(wc -l < {count}) -ge 4 ]; then echo 9; else cat value.txt; fi'
    board = race(repo, scripted({"value.txt": "20\n"}), command=command, rounds=1)
    assert (board.attempts[0].status, board.attempts[0].readings) == (rb.NOT_CONFIRMED, [20, 9])
    assert board.best == 0
    assert "20 then 9" in board.render()


@pytest.mark.parametrize(("kw", "steps", "reason", "count"), [
    ({"target": 15}, [{"value.txt": "16\n"}], "target", 1),
    ({"patience": 2}, [{"value.txt": "11\n"}, {"value.txt": "1\n"}, {}], "2 rounds in a row", 3),
    ({"rounds": 1}, [{"value.txt": "11\n"}], "all 1 attempts", 1),
])
def test_it_stops_with_the_reason_and_the_best(repo, kw, steps, reason, count):
    board = race(repo, scripted(*steps), **kw)
    assert reason in board.stopped
    assert (len(board.attempts), board.best) == (count, 1)


def test_pass_or_fail_stops_at_the_first_pass(repo):
    agent = scripted({"value.txt": "11\n"}, {"value.txt": "42\n"})
    board = race(repo, agent, command="grep -q 42 value.txt", direction="pass")
    assert [a.status for a in board.attempts] == [rb.NOT_BETTER, rb.NEW_BEST]
    assert board.stopped == "the check passes"


def test_a_lane_does_not_wait_for_a_slower_one(repo):
    """Lane 2 finishes its rounds, and its result is kept, while lane 1 is still on its first."""
    fast_done = threading.Event()

    def run_agent(prompt, *, label=None, cwd=None, **_):
        n = int(label.rsplit("#", 1)[1])
        if n == 1:
            assert fast_done.wait(60)
        (Path(cwd) / "value.txt").write_text(f"{10 + n}\n")
        return SimpleNamespace(text="", data=None, status="completed", checks=[], child_id="")

    live = Race(RaceSpec("raise it", SCORE, "higher", lanes=2, rounds=2, editable=["value.txt"]), str(repo), run_agent=run_agent,
                report=lambda line: fast_done.set() if line.startswith("#3") else None)
    board = live.run()
    assert [a.status for a in board.attempts[:3]] == [rb.NOT_BETTER, rb.NEW_BEST, rb.NEW_BEST]
    assert len(board.attempts) == 4


def test_a_race_that_cannot_be_scored_starts_no_agent(repo):
    for command in ("echo no number here", "exit 3", "no-such-command-xyz"):
        with pytest.raises(RaceError, match="no score for your starting point"):
            race(repo, scripted(), command=command)
    (repo / "new.sh").write_text("echo 1\n")
    with pytest.raises(RaceError, match="not committed"):
        race(repo, scripted(), command="sh new.sh")


@pytest.mark.parametrize(("line", "value"), [
    ("score: 12.5ms", 12.5), ("-3e-2", -0.03), ("97%", 97), ("p99 41.2", 41.2),
    ("3 of 50", None), ("1,234", None), ("nan", None), ("", None),
])
def test_only_an_unmistakable_number_is_a_score(line, value):
    assert read_number(f"100\n{line}\n\n" if line else "") == value
