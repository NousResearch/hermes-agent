"""Regression for #180139: a vanishing ``claude-directsdk-*`` folder must not cost a checkpoint.

The Claude subscription DirectSDK provider creates ``claude-directsdk-*`` request folders in
the system temp directory and deletes them while the request ends. When the agent worked in
the temp directory, a checkpoint's ``git add -A`` met one mid-deletion and aborted with
``fatal: unable to stat 'claude-directsdk-.../inert_mcp.py': No such file or directory``
(rc=128), losing the whole snapshot. Such folders are now a default exclude, and a path that
still vanishes during staging gets one retry.
"""

import subprocess

import pytest

import agent.checkpoints.manager as cm
from agent.checkpoints.manager import (
    DEFAULT_EXCLUDES,
    CheckpointManager,
    _dir_file_count,
    _project_hash,
    _ref_name,
    _store_path,
)
from hermes_constants import get_hermes_home


@pytest.fixture()
def work_dir(tmp_path):
    d = tmp_path / "project"
    d.mkdir()
    (d / "main.py").write_text("print('hello')\n")
    return d


@pytest.fixture()
def mgr(work_dir, checkpoint_base):
    return CheckpointManager(enabled=True, max_snapshots=50)


@pytest.fixture()
def checkpoint_base():
    """The active profile's checkpoint base (conftest isolates HERMES_HOME per test)."""
    return get_hermes_home() / "checkpoints"


def _tree(work_dir) -> set[str]:
    return set(
        subprocess.run(
            [
                "git",
                f"--git-dir={_store_path()}",
                "ls-tree",
                "-r",
                "--name-only",
                _ref_name(_project_hash(str(work_dir))),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    )


# Git wordings for a path removed between the directory walk and open/stat of the file.
VANISHED_STDERR = [
    # Current Git (2.4x, including Git for Windows): "error: open(...)" + "unable to index".
    'error: open("claude-directsdk-roldywqs/inert_mcp.py"): No such file or directory\n'
    "error: unable to index file 'claude-directsdk-roldywqs/inert_mcp.py'\n"
    "fatal: adding files failed",
    # Older Git, as reported in #180139.
    "fatal: unable to stat 'claude-directsdk-roldywqs/inert_mcp.py': No such file or directory",
]


class TestDirectSdkFoldersAreExcluded:
    def test_default_excludes_skip_claude_directsdk_request_folders(
        self, mgr, work_dir
    ):
        assert "claude-directsdk-*/" in DEFAULT_EXCLUDES
        folder = work_dir / "claude-directsdk-roldywqs"
        folder.mkdir()
        (folder / "inert_mcp.py").write_text("pass\n")

        assert mgr.ensure_checkpoint(str(work_dir), "temp workdir") is True
        assert _tree(work_dir) == {"main.py"}
        assert _dir_file_count(str(work_dir)) == 1
        exclude = _store_path() / "info" / "exclude"
        assert "claude-directsdk-*/" in exclude.read_text(encoding="utf-8").splitlines()

    def test_existing_store_drops_a_folder_it_already_captured(
        self, mgr, work_dir, monkeypatch
    ):
        folder = work_dir / "claude-directsdk-roldywqs"
        folder.mkdir()
        (folder / "inert_mcp.py").write_text("pass\n")
        with monkeypatch.context() as old_build:
            old_build.setattr(
                cm,
                "DEFAULT_EXCLUDES",
                [p for p in cm.DEFAULT_EXCLUDES if "claude-directsdk" not in p],
            )
            assert mgr.ensure_checkpoint(str(work_dir), "old build") is True
        assert any(p.startswith("claude-directsdk-roldywqs/") for p in _tree(work_dir))

        mgr.new_turn()
        (work_dir / "main.py").write_text("print('changed')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "new build") is True
        assert _tree(work_dir) == {"main.py"}


class TestVanishedPathRetry:
    def _vanishing_first_add(self, monkeypatch, stderr: str):
        real = cm._run_git
        add_calls: list[list[str]] = []

        def spy(args, *a, **kw):
            if args and args[0] == "add":
                add_calls.append(list(args))
                if len(add_calls) == 1:
                    return False, "", stderr
            return real(args, *a, **kw)

        monkeypatch.setattr(cm, "_run_git", spy)
        return add_calls

    @pytest.mark.parametrize("stderr", VANISHED_STDERR)
    def test_take_retries_add_once_when_a_path_vanishes(
        self, mgr, work_dir, monkeypatch, stderr
    ):
        transient = work_dir / "runtime-scratch"
        transient.mkdir()
        (transient / "payload.bin").write_text("soon gone\n")
        real = cm._run_git
        add_calls: list[list[str]] = []

        def spy(args, *a, **kw):
            if args and args[0] == "add":
                add_calls.append(list(args))
                if len(add_calls) == 1:
                    # Deleted between Git listing the directory and opening the file.
                    (transient / "payload.bin").unlink()
                    transient.rmdir()
                    return False, "", stderr
            return real(args, *a, **kw)

        monkeypatch.setattr(cm, "_run_git", spy)
        assert mgr.ensure_checkpoint(str(work_dir), "temp workdir") is True
        assert len(add_calls) == 2
        assert _tree(work_dir) == {"main.py"}

    def test_take_that_recovers_logs_no_error(self, mgr, work_dir, monkeypatch, caplog):
        # The reporter's log line ("Git command failed: ... rc=128") must not appear when
        # the retry saves the snapshot. The first add fails at the subprocess layer, so the
        # real _run_git (and its quiet_if handling) is the code under test.
        real_run = cm.subprocess.run
        calls = []

        def fake_run(cmd, *a, **kw):
            if list(cmd[1:2]) == ["add"] and not calls:
                calls.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 128, "", VANISHED_STDERR[0])
            return real_run(cmd, *a, **kw)

        monkeypatch.setattr(cm.subprocess, "run", fake_run)
        with caplog.at_level("ERROR"):
            assert mgr.ensure_checkpoint(str(work_dir), "temp workdir") is True
        assert len(calls) == 1
        assert _tree(work_dir) == {"main.py"}
        assert not [r for r in caplog.records if "Git command failed" in r.getMessage()]

    def test_run_git_quiet_if_suppresses_only_matching_errors(
        self, mgr, work_dir, caplog
    ):
        store = _store_path()
        rev = ["rev-parse", "--verify", "refs/hermes/no-such-ref-180139"]
        with caplog.at_level("ERROR"):
            ok, _, _ = cm._run_git(rev, store, str(work_dir), quiet_if=lambda _s: True)
        assert ok is False
        assert not [r for r in caplog.records if "Git command failed" in r.getMessage()]
        caplog.clear()
        with caplog.at_level("ERROR"):
            ok, _, _ = cm._run_git(rev, store, str(work_dir))
        assert ok is False
        assert (
            len([r for r in caplog.records if "Git command failed" in r.getMessage()])
            == 1
        )

    def test_take_does_not_retry_other_add_failures(self, mgr, work_dir, monkeypatch):
        real = cm._run_git
        add_calls: list[list[str]] = []

        def spy(args, *a, **kw):
            if args and args[0] == "add":
                add_calls.append(list(args))
                return (
                    False,
                    "",
                    "fatal: Unable to create '.git/index.lock': File exists.",
                )
            return real(args, *a, **kw)

        monkeypatch.setattr(cm, "_run_git", spy)
        assert mgr.ensure_checkpoint(str(work_dir), "locked index") is False
        assert len(add_calls) == 1

    def test_diff_staging_retries_a_vanished_path(self, mgr, work_dir, monkeypatch):
        assert mgr.ensure_checkpoint(str(work_dir), "first") is True
        commit = mgr.list_checkpoints(str(work_dir))[0]["hash"]
        (work_dir / "main.py").write_text("print('two')\n")
        add_calls = self._vanishing_first_add(monkeypatch, VANISHED_STDERR[0])

        diff = mgr.diff(str(work_dir), commit)
        assert diff["success"], diff
        assert "+print('two')" in diff["diff"]
        assert len(add_calls) == 2

    def test_safe_restore_plan_staging_retries_a_vanished_path(
        self, mgr, work_dir, monkeypatch
    ):
        assert mgr.ensure_checkpoint(str(work_dir), "first") is True
        commit = mgr.list_checkpoints(str(work_dir))[0]["hash"]
        (work_dir / "main.py").write_text("print('two')\n")
        mgr.record_agent_write(str(work_dir / "main.py"))
        add_calls = self._vanishing_first_add(monkeypatch, VANISHED_STDERR[1])

        plan = mgr._safe_restore_plan(str(work_dir), commit)
        assert plan["success"], plan
        assert "main.py" in plan["restore"]
        assert len(add_calls) == 2
