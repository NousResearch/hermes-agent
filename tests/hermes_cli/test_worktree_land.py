"""``hermes worktree land``: finished branches go one at a time onto a tested integration branch.

Real git repositories through the real parser and command; the check is a real shell command.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli.subcommands.worktree import build_worktree_parser

# Green while no number appears in two files of parts/ and none of them is 13.
CHECK_SCRIPT = """import pathlib, sys
log = pathlib.Path(sys.argv[1])
parts = [p.read_text().strip() for p in sorted(pathlib.Path("parts").glob("*"))]
with log.open("a") as f:
    f.write(",".join(parts) + chr(10))
if len(parts) != len(set(parts)):
    sys.exit("number used twice: " + ",".join(parts))
if "13" in parts:
    sys.exit("13 is not allowed")
"""


def git(cwd, *args) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout.strip()


class Project:
    def __init__(self, root: Path):
        self.root, self.log = root / "repo", root / "checks.log"
        self.root.mkdir()
        git(self.root, "init", "-q", "-b", "main")
        git(self.root, "config", "user.name", "T")
        git(self.root, "config", "user.email", "t@example.com")
        script = root / "check.py"
        script.write_text(CHECK_SCRIPT, encoding="utf-8")
        self.check = f'"{sys.executable}" "{script}" "{self.log}"'
        self.commit("main", {"parts/zero": "0", "shared": "base"})

    def commit(self, branch: str, files: dict[str, str], start: str = "main") -> str:
        """One commit on *branch* (made from *start* when new); the checkout is back on main afterwards."""
        if branch != "main":
            known = git(self.root, "branch", "--list", branch)
            git(self.root, "switch", "-q", *([branch] if known else ["-c", branch, start]))
        for name, text in files.items():
            (self.root / name).parent.mkdir(exist_ok=True)
            (self.root / name).write_text(text + "\n", encoding="utf-8")
        git(self.root, "add", ".")
        git(self.root, "commit", "-q", "-m", branch)
        git(self.root, "switch", "-q", "main")
        return git(self.root, "rev-parse", branch)

    def argv(self, *args: str) -> list[str]:
        return ["worktree", "land", *args, "--repo", str(self.root), "--check", self.check]

    def text(self, capsys, *args: str) -> tuple[int, str]:
        parser = argparse.ArgumentParser()
        build_worktree_parser(parser.add_subparsers())
        parsed = parser.parse_args(self.argv(*args))
        capsys.readouterr()
        code = parsed.func(parsed)
        return code, capsys.readouterr().out

    def land(self, capsys, *args: str) -> tuple[int, dict]:
        code, out = self.text(capsys, *args, "--json")
        return code, json.loads(out)

    def checking(self, tmp_path: Path, code: str) -> None:
        """Make the check this Python code."""
        script = tmp_path / "other_check.py"
        script.write_text(code, encoding="utf-8")
        self.check = f'"{sys.executable}" "{script}"'

    def checks_run(self) -> list[str]:
        return self.log.read_text(encoding="utf-8-sig").splitlines() if self.log.exists() else []


@pytest.fixture
def project(tmp_path) -> Project:
    return Project(tmp_path)


def test_each_branch_lands_or_is_left_out_with_its_own_reason(project, capsys):
    git(project.root, "branch", "before")
    project.commit("main", {"parts/zero": "7"})
    project.commit("one", {"parts/one": "1", "shared": "one"})
    project.commit("two", {"parts/two": "2"})
    project.commit("clash", {"shared": "clash"})
    project.commit("again-2", {"parts/again": "2"})
    project.commit("bad", {"parts/bad": "13"})
    project.commit("old", {"parts/old": "7"}, start="before")
    project.commit("three", {"parts/three": "3"})
    (project.root / "shared").write_text("the user is editing this\n", encoding="utf-8")
    before = (git(project.root, "rev-parse", "main"), git(project.root, "status", "--porcelain"))

    code, report = project.land(capsys, "one", "two", "clash", "again-2", "bad", "old", "three")

    assert code == 1 and report["status"] == "partly_landed"
    assert [row["branch"] for row in report["landed"]] == ["one", "two", "three"]
    left = {row["branch"]: row for row in report["left_out"]}
    assert {name: (row["kind"], row["files"], row["clashes_with"]) for name, row in left.items()} == {
        "clash": ("conflict", ["shared"], ["one"]), "again-2": ("together", [], ["two"]),
        "bad": ("red", [], []), "old": ("stale_base", [], [])}
    assert "number used twice" in left["again-2"]["output"] and "13 is not allowed" in left["bad"]["output"]
    # The result is exactly the landed branches, and every step of it passes the check.
    assert sorted(git(project.root, "ls-tree", "--name-only", report["branch"], "parts/").split()) == [
        "parts/one", "parts/three", "parts/two", "parts/zero"]
    assert git(project.root, "rev-parse", report["branch"]) == report["head"]
    # The user's branch, edits and folder are as they were, and no branch is gone.
    assert (git(project.root, "rev-parse", "main"), git(project.root, "status", "--porcelain")) == before
    assert len(git(project.root, "worktree", "list").splitlines()) == 1
    assert all(git(project.root, "branch", "--list", name) for name in left)


def test_a_red_base_is_reported_first_and_blames_no_branch(project, capsys):
    project.commit("fine", {"parts/fine": "1"})
    project.commit("main", {"parts/broken": "13"})
    code, report = project.land(capsys, "fine")
    assert (code, report["status"], report["left_out"], report["not_tried"]) == (1, "base_red", [], ["fine"])
    assert "13 is not allowed" in report["base_output"]
    assert not git(project.root, "branch", "--list", "hermes-land/*")


def test_a_killed_run_leaves_nothing_and_the_next_one_goes_on(project, capsys, tmp_path):
    for number in ("1", "2", "3"):
        project.commit(f"b{number}", {f"parts/{number}": number})
    hold = tmp_path / "hold"
    hold.touch()
    # The third landing's check waits for as long as the file is there.
    waits = f'; import os, time\nwhile "3" in parts and os.path.exists({str(hold)!r}): time.sleep(0.05)\n'
    script = tmp_path / "check.py"
    script.write_text(CHECK_SCRIPT + "pass" + waits, encoding="utf-8")
    code = ("import argparse, sys; from hermes_cli.subcommands.worktree import build_worktree_parser as b; "
            "p = argparse.ArgumentParser(); b(p.add_subparsers()); a = p.parse_args(sys.argv[1:]); sys.exit(a.func(a))")
    running = subprocess.Popen([sys.executable, "-c", code, *project.argv("b1", "b2", "b3")],
                               cwd=Path(__file__).parents[2], stdout=subprocess.DEVNULL)
    deadline = time.monotonic() + 60
    while len(project.checks_run()) < 4 and running.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(project.checks_run()) == 4  # base, b1, b2, and b3 in progress
    running.send_signal(getattr(signal, "SIGKILL", signal.SIGTERM))
    running.wait(timeout=30)
    assert not git(project.root, "branch", "--list", "hermes-land/*")
    assert not git(project.root, "status", "--porcelain")

    hold.unlink()
    exit_code, report = project.land(capsys, "b1", "b2", "b3")
    assert exit_code == 0 and [row["branch"] for row in report["landed"]] == ["b1", "b2", "b3"]
    # The base is always checked; b1 and b2 passed in the run that was cut off, and the report says so.
    assert project.checks_run()[4:] == ["0", "1,2,3,0"]
    assert (report["checks_run"], report["checks_reused"]) == (2, 2)
    assert [row["reused"] for row in report["landed"]] == [True, True, False]
    assert len(git(project.root, "worktree", "list").splitlines()) == 1  # the killed run's tree is gone too
    # That run ended, so nothing is taken over from it. The result is the same commit: no second branch.
    again = project.land(capsys, "b1", "b2", "b3")[1]
    assert (again["checks_run"], again["checks_reused"], again["branch"]) == (4, 0, report["branch"])


def test_the_check_runs_outside_the_repository_and_never_reaches_the_users_folders(project, capsys, tmp_path):
    (project.root / ".git" / "info" / "exclude").write_text("deps/\n.worktrees/\n", encoding="utf-8")
    project.commit("main", {".worktreeinclude": "deps"})
    project.commit("one", {"parts/one": "1"})
    (project.root / "deps").mkdir()
    (project.root / "deps" / "local").write_text("only here", encoding="utf-8")
    theirs = project.root / ".worktrees" / "hermes-land"  # somebody's own worktree, whatever its name
    git(project.root, "worktree", "add", "-q", "-b", "theirs", str(theirs))
    (theirs / "draft").write_text("not committed", encoding="utf-8")
    git(project.root, "worktree", "lock", str(theirs))
    # What an installer does: empty the dependency folder and fill it again.
    project.checking(tmp_path, f"""import pathlib, shutil
shutil.rmtree(pathlib.Path("deps").resolve(), ignore_errors=True)
pathlib.Path("deps").mkdir(exist_ok=True)
assert pathlib.Path({str(project.root)!r}).resolve() not in pathlib.Path.cwd().resolve().parents, "inside the repository"
""")
    assert project.land(capsys, "one")[0] == 0
    assert (project.root / "deps" / "local").read_text(encoding="utf-8-sig") == "only here"
    assert (theirs / "draft").read_text(encoding="utf-8-sig") == "not committed"

    # A check that counts on the folder being there is told which one is missing and what to do.
    project.checking(tmp_path, "import os; assert os.path.exists('deps')")
    code, text = project.text(capsys, "one")
    assert code == 1 and "deps. If the check needs them, put the install step into it" in text


def test_a_finished_run_is_not_remembered(project, capsys, tmp_path):
    (project.root / ".git" / "info" / "exclude").write_text(".env\n", encoding="utf-8")
    project.commit("main", {".worktreeinclude": ".env"})
    project.commit("one", {"parts/one": "1"})
    project.commit("two", {"parts/two": "2"})
    (project.root / ".env").write_text("ok", encoding="utf-8")
    project.checking(tmp_path, "assert open('.env', encoding='utf-8-sig').read() == 'ok'")
    assert project.land(capsys, "one")[0] == 0
    (project.root / ".env").write_text("bad", encoding="utf-8")
    report = project.land(capsys, "one", "two")[1]
    assert (report["status"], report["left_out"]) == ("base_red", [])


def test_a_listed_local_file_never_replaces_the_branchs_own(project, capsys, tmp_path):
    project.commit("main", {".worktreeinclude": "settings"})
    project.commit("plain", {"parts/plain": "1"})
    project.commit("ships-it", {"settings": "bad"})
    (project.root / "settings").write_text("ok\n", encoding="utf-8")
    project.checking(tmp_path, "assert open('settings', encoding='utf-8-sig').read().strip() == 'ok'")
    report = project.land(capsys, "plain", "ships-it")[1]
    assert [row["branch"] for row in report["landed"]] == ["plain"]  # the base and this one get the local file
    assert [(row["branch"], row["kind"]) for row in report["left_out"]] == [("ships-it", "red")]


def test_a_file_a_branch_deleted_stays_deleted_for_its_check(project, capsys, tmp_path):
    (project.root / ".git" / "info" / "exclude").write_text("local\n", encoding="utf-8")
    project.commit("main", {".worktreeinclude": "settings\nlocal", "settings": "shared"})
    (project.root / "local").write_text("mine", encoding="utf-8")
    git(project.root, "switch", "-q", "-c", "drops-it")
    git(project.root, "rm", "-q", "settings")
    git(project.root, "commit", "-q", "-m", "drops it")
    git(project.root, "switch", "-q", "main")
    project.checking(tmp_path, "import os; assert os.path.exists('settings') and os.path.exists('local')")
    report = project.land(capsys, "drops-it")[1]
    assert [(row["branch"], row["kind"]) for row in report["left_out"]] == [("drops-it", "red")]


def test_an_inherited_git_location_does_not_move_the_merge(project, capsys, tmp_path, monkeypatch):
    project.commit("one", {"parts/one": "1"})
    other = tmp_path / "other"
    git(tmp_path, "init", "-q", str(other))
    monkeypatch.setenv("GIT_AUTHOR_NAME", "The User")
    for name, value in (("GIT_DIR", ".git"), ("GIT_WORK_TREE", ""), ("GIT_INDEX_FILE", ".git/index"),
                        ("GIT_OBJECT_DIRECTORY", ".git/objects")):
        monkeypatch.setenv(name, str(other / value))
    code, report = project.land(capsys, "one")
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
        monkeypatch.delenv(name)
    assert code == 0
    assert git(project.root, "show", "-s", "--format=%an <%ae>", report["branch"]) == "The User <t@example.com>"


@pytest.mark.platforms("posix")  # shell scripts as the tools
def test_the_check_finds_tools_in_the_order_of_the_users_shell(project, capsys, tmp_path, monkeypatch):
    from hermes_constants import get_default_hermes_root
    from pm import environments
    from pm.environments import venv_bin_dir

    # As an agent's terminal hands it on: Hermes's own environment first, then the user's shell.
    hermes = venv_bin_dir(get_default_hermes_root() / "installs" / "x" / "environments" / "1" / "venv")
    venv, node = tmp_path / "venv", tmp_path / "node" / "bin"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    for folder, name in ((hermes, "hermes's"), (node, "the user's")):
        folder.mkdir(parents=True)
        (folder / "node").write_text(f'#!/bin/sh\necho "{name}"\n', encoding="utf-8")
        (folder / "node").chmod(0o755)
    shell = os.pathsep.join([str(hermes), str(venv_bin_dir(venv)), str(node), os.environ["PATH"]])
    monkeypatch.setattr(environments, "_inherited_path", shell)
    monkeypatch.setenv("PATH", os.pathsep.join([str(hermes), shell]))
    project.commit("one", {"parts/one": "1"})
    project.checking(tmp_path, f"""import os, subprocess, sys
assert os.path.samefile(sys.prefix, {str(venv)!r}) and os.path.samefile(os.environ["VIRTUAL_ENV"], sys.prefix), sys.prefix
assert subprocess.check_output("node", shell=True, text=True).strip() == "the user's"
""")
    project.check = project.check.replace(f'"{sys.executable}"', "python", 1)
    code, report = project.land(capsys, "one")
    assert code == 0, report["base_output"]


@pytest.mark.platforms("posix", "windows")  # a process group here, a job object there
def test_a_server_a_check_leaves_is_gone_before_the_next(project, capsys, tmp_path):
    project.commit("one", {"parts/one": "1"})
    pid = tmp_path / "pid"
    project.checking(tmp_path, f"""import pathlib, subprocess, sys, psutil
pid = pathlib.Path({str(pid)!r})
assert not (pid.exists() and psutil.pid_exists(int(pid.read_text()))), "the last check's server is still there"
quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
pid.write_text(str(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **quiet).pid))
""")
    assert project.land(capsys, "one")[1]["status"] == "landed"


def test_a_pair_is_named_only_when_it_fails_by_itself(project, capsys, tmp_path):
    for name in ("a", "b", "c", "d"):
        project.commit(name, {f"parts/{name}": name})
    project.checking(tmp_path, """import os
have = {name for name in "abcd" if os.path.exists("parts/" + name)}
assert not have >= {"a", "b", "c"} and not have >= {"a", "d"}
""")
    report = project.land(capsys, "a", "b", "c", "d")[1]
    assert [(row["branch"], row["clashes_with"]) for row in report["left_out"]] == [("c", ["a", "b"]), ("d", ["a"])]
    # base, a, b; c together, alone, with a, with b; d together, alone, with a
    assert report["checks_run"] == 10
    text = project.text(capsys, "a", "b", "c")[1]
    assert "c: passes alone, but not together with these branches landed before it: a, b" in text
    assert "Checks run: 7" in text


def test_uncommitted_work_is_named_and_a_fix_on_top_brings_its_base_branch_in(project, capsys, tmp_path):
    project.commit("bad", {"parts/bad": "13"})
    project.commit("fixed", {"parts/bad": "14"}, start="bad")
    tree = tmp_path / "fixed-tree"
    git(project.root, "worktree", "add", "-q", str(tree), "fixed")
    (tree / "draft").write_text("not committed", encoding="utf-8")
    code, report = project.land(capsys, "bad", "fixed")
    assert (code, report["left_out"], report["already_in"]) == (0, [], ["bad"])
    assert os.path.samefile(report["landed"][0]["uncommitted"], tree)
    assert (tree / "draft").exists()


def test_subagents_lands_this_conversations_finished_children(project, capsys, monkeypatch):
    from agent.completion_notices.rendering import format_process_notification
    from agent.subagents.resumable import _subagent_write, _write
    from agent.subagents.worktree import create_subagent_worktree, finalize_subagent_worktree
    from persistence_assembly import profile_scope

    results = []
    rows = ((2, "c", "chat", "completed", False), (1, "b", "chat", "timeout", True), (0, "a", "chat", "completed", True),
            (0, "d", "other-chat", "completed", True), (0, "e", "session-a", "completed", True))
    for index, sid, owner, outcome, commits in rows:  # recorded in the order they started, not the order of the tasks
        info = create_subagent_worktree(str(project.root), sid)
        tree = Path(info["path"])
        (tree / "parts" / sid).write_text(str(ord(sid)), encoding="utf-8")
        if commits:
            git(tree, "add", "parts")
            git(tree, "commit", "-q", "-m", sid)
        worktree = {**info, **finalize_subagent_worktree(info)}
        owners = [owner, "chat"] if sid == "e" else [owner]  # a child of child a
        write = _subagent_write({"owners": owners, "session_id": f"session-{sid}", "worktree": worktree,
                                 "subagent_id": sid, "task_index": index, "outcome": outcome}, state="completed", pinned=False,
                                expires_at=None)
        assert _write(profile_scope(), lambda ledger, sid=sid, write=write: ledger.put_subagent(
            subagent_id=sid, write=write, expected=None))
        results.append({"task_index": len(results), "status": outcome, "summary": "done", "worktree": worktree})
    monkeypatch.setenv("HERMES_SESSION_ID", "chat")

    _code, report = project.land(capsys, "--subagents")
    assert [(row["branch"], row["subagent_id"]) for row in report["landed"]] == [
        ("hermes-subagent/subagent-a", "a")]
    assert [(row["subagent_id"], row["kind"]) for row in report["left_out"]] == [
        ("b", "unfinished"), ("c", "uncommitted")]
    assert "hermes worktree restore" in report["left_out"][1]["uncommitted"]

    notice = format_process_notification({"type": "async_delegation", "delegation_id": "d1", "is_batch": True,
                                          "goals": ["x"] * len(results), "results": results})
    line = next(line for line in notice.splitlines() if "hermes worktree land --subagents" in line)
    assert "hermes-subagent/subagent-a" in line and "hermes-subagent/subagent-c" not in line
