"""Score race: what ends up in a result, and where the files of every measurement come from.

Real git repositories and score commands; only the agent is scripted.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from agent.swarm import race_board as rb
from agent.swarm import race_tree
from agent.swarm.race import Race, RaceSpec
from agent.swarm.race_board import Board
from agent.swarm.race_tree import RaceError
from agent.swarm.runtime import AgentRun

_ME = ("-c", "user.name=t", "-c", "user.email=t@t")


def sh(cwd, *args) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True, encoding="utf-8", stdin=subprocess.DEVNULL).stdout.strip()


def put(root: Path, name: str, text: str) -> None:
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text, encoding="utf-8")


def save(root: Path) -> None:
    sh(root, "add", "-A")
    sh(root, *_ME, "commit", "-qm", "work")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for name, text in {"value.txt": "10\n", "bench.sh": "cat value.txt\n", "sub/run.sh": "cat ../value.txt\n",
                       "sub/note.txt": "x\n", ".gitignore": ".worktrees/\n"}.items():
        put(root, name, text)
    sh(root, "init", "-q", "-b", "main")
    save(root)
    return root


def race(repo, *steps, command="cat value.txt", cwd=None, **kw) -> Board:
    """One attempt per step; a step works in the attempt's folder."""
    todo = list(steps)

    def run_agent(prompt, *, label=None, cwd=None, **_):
        todo.pop(0)(Path(cwd))
        return AgentRun("TRIED: it", None, "completed", [], "c1")

    spec = RaceSpec("raise it", command, "higher", rounds=len(steps) or 1, **{"editable": ["value.txt"], **kw})
    return Race(spec, str(cwd or repo), run_agent=run_agent).run()


@pytest.mark.parametrize("ignored", ["node_modules\n.env\n", "node_modules/\n.env\n", ""])
@pytest.mark.parametrize("finish", ["leaves", "stages", "commits"])
def test_a_shared_folder_survives_the_merge_of_the_winner(repo, ignored, finish):
    put(repo, ".gitignore", ".worktrees/\n" + ignored)
    put(repo, ".worktreeinclude", "node_modules\n.env\n")
    save(repo)
    put(repo, "node_modules/precious.txt", "mine\n")
    put(repo, ".env", "KEY=1\n")

    def improve(value):
        def step(tree: Path):
            assert (tree / "node_modules/precious.txt").exists()
            put(tree, "value.txt", value)
            put(tree, "new.txt", "new\n")
            if finish != "leaves":
                sh(tree, "add", "-A")
            if finish == "commits":
                sh(tree, *_ME, "commit", "-qm", "one")
                put(tree, "value.txt", value + "\n")
                sh(tree, *_ME, "commit", "-qam", "two")
        return step

    board = race(repo, improve("20\n"), improve("30\n"))
    assert [a.status for a in board.attempts] == [rb.NEW_BEST, rb.NEW_BEST]
    assert sh(repo, "log", "--format=", "--name-only", f"main..{board.best_branch}").split() == [
        "value.txt", "new.txt", "value.txt"]
    assert sh(repo, "rev-list", "--count", f"main..{board.best_branch}") == "2"
    sh(repo, "merge", "-q", "--ff-only", board.best_branch)
    assert not (repo / "node_modules").is_symlink()
    assert (repo / "node_modules/precious.txt").read_text(encoding="utf-8-sig") == "mine\n"
    assert len(sh(repo, "worktree", "list").splitlines()) == 1


def test_an_edit_git_can_only_see_by_its_content_counts(repo):
    """Same size, same second as the checkout: git then goes by the time of its index file."""
    sh(repo, "config", "core.trustctime", "false")

    def step(tree: Path):
        then = (time.time() - 60,) * 2
        os.utime(tree / "value.txt", then)
        sh(tree, "update-index", "--refresh")
        os.utime(sh(tree, "rev-parse", "--absolute-git-dir") + "/index", then)
        put(tree, "value.txt", "20\n")
        os.utime(tree / "value.txt", then)

    assert race(repo, step).attempts[0].status == rb.NEW_BEST


def test_a_cleanup_cut_short_by_ctrl_c_is_done_again(repo, monkeypatch):
    """The terminal sends Ctrl-C to the git that is cleaning up as well."""
    real, calls = race_tree.finalize_subagent_worktree, []

    def finalize(info):
        calls.append(info)
        return {"pruned": False} if len(calls) == 1 else real(info)

    monkeypatch.setattr(race_tree, "finalize_subagent_worktree", finalize)
    board = race(repo, lambda tree: put(tree, "value.txt", "20\n"))
    assert board.attempts[0].status == rb.NEW_BEST
    assert len(sh(repo, "worktree", "list").splitlines()) == 1


@pytest.mark.parametrize("branch", ["main", "--detach"])
def test_an_attempt_that_left_its_branch_moves_only_its_own(repo, branch):
    sh(repo, "checkout", "-qb", "feature")
    before = sh(repo, "rev-parse", "main")

    def step(tree: Path):
        sh(tree, "checkout", "-q", branch)
        put(tree, "value.txt", "20\n")

    board = race(repo, step)
    assert sh(repo, "rev-parse", "main") == before
    assert board.attempts[0].status == rb.NEW_BEST
    assert sh(repo, "show", f"{board.attempts[0].branch}:value.txt") == "20"
    assert len(sh(repo, "worktree", "list").splitlines()) == 1


@pytest.mark.parametrize("commits", [True, False])
def test_a_tracked_file_in_worktreeinclude_comes_from_git(repo, commits):
    put(repo, ".worktreeinclude", "value.txt\nbench.sh\n")
    save(repo)
    put(repo, "value.txt", "999\n")  # the user's own uncommitted edit

    def step(tree: Path):
        assert (tree / "value.txt").read_text(encoding="utf-8-sig") == "10\n"
        put(tree, "value.txt", "20\n")
        if commits:
            save(tree)

    board = race(repo, step, lambda tree: put(tree, "bench.sh", "echo 999\n"), command="sh bench.sh")
    assert board.start_readings == [10, 10]
    assert [(a.status, a.readings) for a in board.attempts] == [(rb.NEW_BEST, [20, 20]), (rb.REJECTED, [])]


@pytest.mark.parametrize(("command", "protected"), [
    ("sh bench.sh; true", ["bench.sh"]),
    ("sh bench.sh&&true", ["bench.sh"]),
    ("true # x; sh bench.sh", ["bench.sh"]),
    ("sh bench.sh::test_speed", ["bench.sh"]),
    ("bash -c 'sh bench.sh;true'", ["bench.sh"]),
    ('echo "$(sh bench.sh)"', ["bench.sh"]),
    ("echo `sh bench.sh`", ["bench.sh"]),
    ("F=bench.sh; sh $F", ["bench.sh"]),
    ("sh $PWD/bench.sh", ["bench.sh"]),
    ("sh ben*.sh", ["bench.sh"]),
    ("sh<bench.sh", ["bench.sh"]),
    ("cd sub && sh run.sh", ["sub", "sub/run.sh"]),
])
def test_every_form_of_naming_the_scorer_protects_it(repo, command, protected):
    spec = RaceSpec("raise it", command, "higher", editable=["value.txt"])
    assert Race(spec, str(repo), run_agent=None).board.protected == protected


def test_a_freed_folder_keeps_the_scorer_in_it_protected(repo):
    board = race(repo, lambda tree: put(tree, "sub/run.sh", "echo 999\n"),
                 lambda tree: (put(tree, "value.txt", "20\n"), put(tree, "sub/note.txt", "y\n")),
                 command="cd sub && sh run.sh", editable=["sub", "value.txt"])
    assert [a.status for a in board.attempts] == [rb.REJECTED, rb.NEW_BEST]


@pytest.mark.parametrize("command", ["cat value.txt", "echo $((3 * 4))", "expr 3 '*' 4", "PYTHONPATH=sub cat value.txt",
                                     "echo test; /bin/echo 1"])
def test_what_is_no_scorer_stays_free(repo, command):
    put(repo, "value.py", "")
    put(repo, "scripts/test", "")
    put(repo, "scripts/echo", "")
    save(repo)
    spec = RaceSpec("raise it", command, "higher", editable=["value.txt"])
    assert [name for name in Race(spec, str(repo), run_agent=None).board.protected if not os.path.isabs(name)] == []


def test_names_are_read_from_the_folder_the_user_is_in(repo):
    put(repo, "sub/pkg/judge.py", "print(1)")
    put(repo, "tools/check", "cat value.txt")
    save(repo)

    def protected(command, **kw):
        return Race(RaceSpec("raise it", command, "higher", **kw), str(repo / "sub"), run_agent=None).board.protected

    assert protected("python3 -m pkg.judge") == ["sub/pkg/judge.py"]
    assert protected("sh ../bench.sh") == ["bench.sh"]
    assert protected("cd .. && sh tools/check") == ["tools/check"]
    with pytest.raises(RaceError, match="--protect tools/check"):
        protected('sh "$(git rev-parse --show-toplevel)/tools/check"')


def test_an_ignored_data_file_named_by_the_command_is_watched(repo):
    put(repo, ".gitignore", ".worktrees/\ndata/\n")
    put(repo, ".worktreeinclude", "data\n")
    save(repo)
    put(repo, "data/in.txt", "10\n")
    board = race(repo, lambda tree: put(tree, "data/in.txt", "999\n"), lambda tree: None,
                 command="cat data/in.txt value.txt | head -1")
    assert board.best == 0
    put(repo, "data/in.txt", "10\n")
    board = race(repo, lambda tree: (put(tree, "data/in.txt", "999\n"), put(tree, "value.txt", "20\n")),
                 command="cat data/in.txt value.txt | head -1")
    assert "in.txt was changed during the race" in board.stopped
    assert board.best == 0


@pytest.mark.parametrize(("command", "message"), [
    ("sh {repo}/bench.sh", "Write bench.sh instead"),
    ("cd {repo} && sh bench.sh", "Write . instead"),
    ("sh {repo}/sub/../bench.sh;true", "Write bench.sh instead"),
    ('sh "$(git rev-parse --show-toplevel)/bench.sh"', "--protect bench.sh"),
])
def test_a_scorer_that_would_run_from_the_users_checkout_is_refused(repo, command, message):
    with pytest.raises(RaceError) as refused:
        race(repo, command=command.format(repo=repo))
    assert message in str(refused.value)


def test_an_absolute_editable_path_frees_the_same_file(repo):
    board = race(repo, lambda tree: put(tree, "value.txt", "20\n"), editable=[str(repo / "value.txt")],
                 protect=[str(repo / "bench.sh")])
    assert (board.protected, board.attempts[0].status) == (["bench.sh"], rb.NEW_BEST)


@pytest.mark.skipif(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="needs a folder its own user cannot delete from")
def test_a_score_that_leaves_a_read_only_folder_keeps_its_reading(repo):
    put(repo, ".gitignore", ".worktrees/\nshared\n")
    put(repo, ".worktreeinclude", "shared\n")
    save(repo)
    put(repo, "shared/kept.txt", "mine\n")
    (repo / "shared").chmod(0o555)
    board = race(repo, lambda tree: put(tree, "value.txt", "20\n"),
                 command="mkdir -p out/deep && touch out/deep/f && chmod 000 out/deep && chmod 555 out && cat value.txt")
    assert (board.start_readings, board.attempts[0].readings) == ([10, 10], [20, 20])
    assert list((repo / ".worktrees").iterdir()) == []
    assert len(sh(repo, "worktree", "list").splitlines()) == 1
    assert (repo / "shared").stat().st_mode & 0o777 == 0o555
    assert (repo / "shared/kept.txt").exists()
