"""Tests for agent/checkpoints/manager.py — CheckpointManager (v2 single-store)."""

import argparse
import json
import os
import shutil
import subprocess
import time
import pytest
from pathlib import Path

from agent.checkpoints.manager import (
    CheckpointManager,
    _init_store,
    _run_git,
    _git_env,
    _project_hash,
    _store_path,
    _ref_name,
    _project_meta_path,
    _touch_project,
    _dir_file_count,
)
from agent.checkpoints.maintenance import (
    clear_all, clear_legacy, maybe_auto_prune_checkpoints, prune_checkpoints, store_status,
)
from hermes_constants import get_hermes_home
from tests.waiting import wait_until


# =========================================================================
# Fixtures
# =========================================================================


@pytest.fixture()
def work_dir(tmp_path):
    d = tmp_path / "project"
    d.mkdir()
    (d / "main.py").write_text("print('hello')\n")
    (d / "README.md").write_text("# Project\n")
    return d


@pytest.fixture()
def checkpoint_base():
    """The active profile's checkpoint base (conftest isolates HERMES_HOME per test)."""
    return get_hermes_home() / "checkpoints"


@pytest.fixture()
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("HOMEDRIVE", raising=False)
    monkeypatch.delenv("HOMEPATH", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


@pytest.fixture()
def mgr(work_dir, checkpoint_base, monkeypatch):
    return CheckpointManager(enabled=True, max_snapshots=50)


@pytest.fixture()
def disabled_mgr(checkpoint_base, monkeypatch):
    return CheckpointManager(enabled=False)


# =========================================================================
# Store path + project hash
# =========================================================================

class TestStorePath:

    def test_project_hash_identifies_dir_and_expands_tilde(self, fake_home):
        project = fake_home / "project"
        project.mkdir()
        assert _project_hash(str(project)) == _project_hash(str(project))
        assert _project_hash(str(project)) != _project_hash(str(fake_home / "other"))
        # ~/project and its expanded form are the same project.
        assert _project_hash(f"~/{project.name}") == _project_hash(str(project))


# =========================================================================
# Store init + legacy migration
# =========================================================================

class TestStoreInit:
    def test_creates_git_store(self, work_dir, checkpoint_base, monkeypatch):
        store = _store_path(checkpoint_base)
        err = _init_store(store, str(work_dir))
        assert err is None
        assert (store / "HEAD").exists()
        assert (store / "objects").exists()
        assert (store / "info" / "exclude").exists()
        assert "node_modules/" in (store / "info" / "exclude").read_text()
        # The project dir itself never becomes a git repo.
        assert not (work_dir / ".git").exists()
        # Idempotent.
        assert _init_store(store, str(work_dir)) is None

    def test_legacy_migration_archives_prev2_repos(
        self, checkpoint_base, work_dir,
    ):
        """Pre-v2 per-project shadow repos get moved into legacy-<ts>/."""
        base = checkpoint_base
        base.mkdir(parents=True)
        # Simulate a pre-v2 repo directly under base
        fake_repo = base / "deadbeefcafebabe"
        fake_repo.mkdir()
        (fake_repo / "HEAD").write_text("ref: refs/heads/main\n")
        (fake_repo / "HERMES_WORKDIR").write_text(str(work_dir) + "\n")
        (fake_repo / "objects").mkdir()

        # Init store — should migrate the fake pre-v2 repo
        store = _store_path(base)
        err = _init_store(store, str(work_dir))
        assert err is None

        assert not fake_repo.exists()
        legacies = [p for p in base.iterdir() if p.name.startswith("legacy-")]
        assert len(legacies) == 1
        assert (legacies[0] / fake_repo.name).exists()
        assert (legacies[0] / fake_repo.name / "HEAD").exists()


# =========================================================================
# CheckpointManager — disabled
# =========================================================================

class TestDisabledManager:
    def test_disabled_manager_is_inert(self, disabled_mgr, work_dir):
        disabled_mgr.new_turn()
        assert disabled_mgr.ensure_checkpoint(str(work_dir)) is False


# =========================================================================
# CheckpointManager — taking checkpoints
# =========================================================================

class TestTakeCheckpoint:
    def test_first_checkpoint_dedups_and_skips_unsafe_dirs(self, mgr, work_dir):
        assert mgr.ensure_checkpoint(str(work_dir), "first") is True
        assert mgr.ensure_checkpoint(str(work_dir), "second") is False  # dedup'd
        # Never snapshot the filesystem root or the user's home.
        assert mgr.ensure_checkpoint("/", "root") is False
        assert mgr.ensure_checkpoint(str(Path.home()), "home") is False

    def test_new_turn_resets_dedup_but_needs_changes(self, mgr, work_dir):
        assert mgr.ensure_checkpoint(str(work_dir), "turn 1") is True
        mgr.new_turn()
        # Nothing changed on disk → no commit.
        assert mgr.ensure_checkpoint(str(work_dir), "no changes") is False
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('modified')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "turn 2") is True


# =========================================================================
# CheckpointManager — listing
# =========================================================================

class TestListCheckpoints:
    def test_list_reports_newest_first(self, mgr, work_dir):
        assert mgr.list_checkpoints(str(work_dir)) == []

        mgr.ensure_checkpoint(str(work_dir), "first")
        result = mgr.list_checkpoints(str(work_dir))
        assert len(result) == 1
        assert result[0]["reason"] == "first"
        assert "hash" in result[0]
        assert "short_hash" in result[0]
        assert "timestamp" in result[0]

        mgr.new_turn()
        (work_dir / "main.py").write_text("v2\n")
        mgr.ensure_checkpoint(str(work_dir), "second")
        mgr.new_turn()
        (work_dir / "main.py").write_text("v3\n")
        mgr.ensure_checkpoint(str(work_dir), "third")

        result = mgr.list_checkpoints(str(work_dir))
        assert len(result) == 3
        assert result[0]["reason"] == "third"
        assert result[2]["reason"] == "first"

    def test_projects_share_one_store_but_list_separately(
        self, mgr, checkpoint_base, tmp_path,
    ):
        """Two projects commit to the SAME shared store, isolated per project."""
        a = tmp_path / "proj-a"
        a.mkdir()
        (a / "f.py").write_text("a\n")
        b = tmp_path / "proj-b"
        b.mkdir()
        (b / "g.py").write_text("b\n")

        assert mgr.ensure_checkpoint(str(a), "A-1") is True
        mgr.new_turn()
        assert mgr.ensure_checkpoint(str(b), "B-1") is True

        # Exactly one store dir + two project metas.
        assert (checkpoint_base / "store" / "HEAD").exists()
        projects = checkpoint_base / "store" / "projects"
        assert (projects / f"{_project_hash(str(a))}.json").exists()
        assert (projects / f"{_project_hash(str(b))}.json").exists()

        # Listing one project doesn't leak the other's checkpoints.
        assert [c["reason"] for c in mgr.list_checkpoints(str(a))] == ["A-1"]
        assert [c["reason"] for c in mgr.list_checkpoints(str(b))] == ["B-1"]


# =========================================================================
# Pruning: max_snapshots actually enforced (v2 fix)
# =========================================================================

class TestRealPruning:
    def test_max_snapshots_trims_history(self, work_dir, checkpoint_base, monkeypatch):
        # Tiny cap to test enforcement.
        m = CheckpointManager(enabled=True, max_snapshots=3)

        for i in range(6):
            (work_dir / "main.py").write_text(f"v{i}\n")
            m.new_turn()
            m.ensure_checkpoint(str(work_dir), f"step-{i}")

        cps = m.list_checkpoints(str(work_dir))
        assert len(cps) == 3
        reasons = [c["reason"] for c in cps]
        # Newest first — step-5, step-4, step-3
        assert reasons[0] == "step-5"
        assert reasons[-1] == "step-3"

    def test_max_file_size_mb_skips_large_files(
        self, tmp_path, checkpoint_base, monkeypatch,
    ):
        """An over-cap file is excluded before Git invokes its clean filter."""
        wd = tmp_path / "proj"
        wd.mkdir()
        (wd / "small.py").write_text("tiny\n")
        big = wd / "weights.bin"
        big.write_bytes(b"\0" * (2 * 1024 * 1024))  # 2 MB
        (wd / ".gitattributes").write_text("weights.bin filter=must-not-run\n")

        store = _store_path(checkpoint_base)
        assert _init_store(store, str(wd)) is None
        assert _run_git(
            ["config", "filter.must-not-run.clean", "hermes-filter-must-not-run"],
            store, str(wd),
        )[0]
        assert _run_git(
            ["config", "filter.must-not-run.required", "true"],
            store, str(wd),
        )[0]

        m = CheckpointManager(enabled=True, max_snapshots=5, max_file_size_mb=1)
        assert m.ensure_checkpoint(str(wd), "initial") is True

        ok, files, _ = _run_git(
            ["ls-tree", "-r", "--name-only", _ref_name(_project_hash(str(wd)))],
            store, str(wd),
        )
        assert ok
        names = set(files.splitlines())
        assert "small.py" in names
        assert "weights.bin" not in names  # filtered by size cap

    def test_max_file_size_mb_drops_a_tracked_file_that_grows(
        self, tmp_path, checkpoint_base, monkeypatch,
    ):
        """A prior small blob must not survive after its worktree file grows."""
        wd = tmp_path / "proj"
        wd.mkdir()
        weights = wd / "weights.bin"
        weights.write_bytes(b"small\n")

        m = CheckpointManager(enabled=True, max_snapshots=5, max_file_size_mb=1)
        assert m.ensure_checkpoint(str(wd), "small baseline") is True

        weights.write_bytes(b"\0" * (2 * 1024 * 1024))
        (wd / ".gitattributes").write_text("weights.bin filter=must-not-run\n")
        store = _store_path(checkpoint_base)
        assert _run_git(
            ["config", "filter.must-not-run.clean", "hermes-filter-must-not-run"],
            store, str(wd),
        )[0]
        assert _run_git(
            ["config", "filter.must-not-run.required", "true"],
            store, str(wd),
        )[0]

        m.new_turn()
        assert m.ensure_checkpoint(str(wd), "file grew past cap") is True

        ok, files, _ = _run_git(
            ["ls-tree", "-r", "--name-only", _ref_name(_project_hash(str(wd)))],
            store, str(wd),
        )
        assert ok
        assert "weights.bin" not in set(files.splitlines())


# =========================================================================
# CheckpointManager — restoring
# =========================================================================

class TestRestore:
    def test_restore_unknown_hash_fails(self, mgr, work_dir):
        assert mgr.restore(str(work_dir), "abc123")["success"] is False  # no checkpoints
        mgr.ensure_checkpoint(str(work_dir), "initial")
        assert mgr.restore(str(work_dir), "deadbeef1234")["success"] is False

    def test_tilde_path_supports_diff_and_restore_flow(
        self, checkpoint_base, fake_home, monkeypatch,
    ):
        m = CheckpointManager(enabled=True, max_snapshots=50)
        project = fake_home / "project"
        project.mkdir()
        file_path = project / "main.py"
        file_path.write_text("original\n")

        tilde = f"~/{project.name}"
        assert m.ensure_checkpoint(tilde, "initial") is True
        m.new_turn()

        file_path.write_text("changed\n")
        cps = m.list_checkpoints(str(project))
        assert len(cps) == 1
        diff_result = m.diff(tilde, cps[0]["hash"])
        assert diff_result["success"] is True
        assert "main.py" in diff_result["diff"]

        restore_result = m.restore(tilde, cps[0]["hash"])
        assert restore_result["success"] is True
        assert file_path.read_text() == "original\n"


class TestSafeRestore:
    """Safe restore: preserve user hand-edits, revert only Hermes-authored changes.

    Inspired by Copilot CLI's /rewind, which "restores only the files Copilot
    changed, skipping any file whose contents no longer match what Copilot
    last wrote".
    """

    def _checkpoint(self, mgr, work_dir):
        assert mgr.ensure_checkpoint(str(work_dir), "initial") is True
        mgr.new_turn()
        cps = mgr.list_checkpoints(str(work_dir))
        assert cps
        return cps[0]["hash"]

    def test_safe_restore_skips_user_edited_file(self, mgr, work_dir):
        base = self._checkpoint(mgr, work_dir)

        # Hermes writes main.py and records it in the ledger.
        (work_dir / "main.py").write_text("agent version\n")
        mgr.record_agent_write(str(work_dir / "main.py"))

        # The user then hand-edits README.md (Hermes never wrote it).
        (work_dir / "README.md").write_text("user hand edit\n")

        result = mgr.restore(str(work_dir), base, safe=True)
        assert result["success"] is True
        # Hermes-authored change reverted...
        assert (work_dir / "main.py").read_text() == "print('hello')\n"
        # ...user's hand edit preserved.
        assert (work_dir / "README.md").read_text() == "user hand edit\n"
        assert "README.md" in result["skipped_user_edits"]
        assert "main.py" in result["restored_files"]

    def test_safe_restore_finds_ledger_under_walked_key(self, mgr, work_dir, tmp_path):
        base = self._checkpoint(mgr, work_dir)

        # A generic project marker in an ancestor dir (e.g. a stray
        # package.json in /tmp) makes record_agent_write's marker walk key
        # the ledger to the ancestor, while restore reads the exact dir's
        # hash.  Safe restore must still find the ledger, or it silently
        # degrades to a full restore and overwrites user edits.
        (tmp_path / "package.json").write_text("{}\n")

        (work_dir / "main.py").write_text("agent version\n")
        (work_dir / "README.md").write_text("user hand edit\n")
        mgr.record_agent_write(str(work_dir / "main.py"))

        result = mgr.restore(str(work_dir), base, safe=True)
        assert result["success"] is True
        assert (work_dir / "main.py").read_text() == "print('hello')\n"
        assert (work_dir / "README.md").read_text() == "user hand edit\n"
        assert result["restored_files"] == ["main.py"]
        assert "README.md" in result["skipped_user_edits"]

    def test_safe_restore_skips_file_user_edited_after_agent(self, mgr, work_dir):
        base = self._checkpoint(mgr, work_dir)

        # Hermes writes the file, then the user modifies it afterwards.
        (work_dir / "main.py").write_text("agent version\n")
        mgr.record_agent_write(str(work_dir / "main.py"))
        (work_dir / "main.py").write_text("user tweaked the agent's file\n")

        result = mgr.restore(str(work_dir), base, safe=True)
        assert result["success"] is True
        # Content no longer matches what Hermes last wrote → preserved.
        assert (work_dir / "main.py").read_text() == "user tweaked the agent's file\n"
        assert "main.py" in result["skipped_user_edits"]

    def test_safe_restore_restores_agent_deleted_file(self, mgr, work_dir):
        base = self._checkpoint(mgr, work_dir)

        (work_dir / "main.py").write_text("agent version\n")
        mgr.record_agent_write(str(work_dir / "main.py"))
        (work_dir / "main.py").unlink()

        result = mgr.restore(str(work_dir), base, safe=True)
        assert result["success"] is True
        assert (work_dir / "main.py").read_text() == "print('hello')\n"

    def test_safe_restore_falls_back_to_full_when_no_ledger(self, mgr, work_dir):
        """Empty ledger (pre-existing stores) → classic full restore."""
        base = self._checkpoint(mgr, work_dir)
        (work_dir / "main.py").write_text("changed without ledger\n")

        result = mgr.restore(str(work_dir), base, safe=True)
        assert result["success"] is True
        assert (work_dir / "main.py").read_text() == "print('hello')\n"
        # Fallback path: no per-file classification in the result.
        assert "skipped_user_edits" not in result

    def test_safe_restore_removes_agent_created_file_keeps_user_edit(self, mgr, work_dir):
        base = self._checkpoint(mgr, work_dir)

        # Hermes creates a brand-new file after the checkpoint...
        (work_dir / "agent.txt").write_text("agent file\n")
        mgr.record_agent_write(str(work_dir / "agent.txt"))
        # ...and the user hand-edits an existing one.
        (work_dir / "README.md").write_text("user edit\n")

        result = mgr.restore(str(work_dir), base, safe=True)
        assert result["success"] is True
        # User edit preserved; Hermes-created file removed (not in checkpoint).
        assert (work_dir / "README.md").read_text() == "user edit\n"
        assert not (work_dir / "agent.txt").exists()
        assert "README.md" in result["skipped_user_edits"]
        assert "agent.txt" in result["restored_files"]

    # -- size-capped files -------------------------------------------------
    #
    # ``max_file_size_mb`` keeps generated assets out of a checkpoint
    # (test_max_file_size_mb_skips_large_files). Safe restore then sees such a
    # file as "changed since the checkpoint and absent from it" — the same
    # shape as a file Hermes created — and the delete branch treats absence as
    # proof of authorship. For a capped file that is wrong: no checkpoint holds
    # a copy, so deleting it destroys the only one.

    @staticmethod
    def _capped_mgr(checkpoint_base, monkeypatch, cap_mb=1):
        return CheckpointManager(enabled=True, max_snapshots=50, max_file_size_mb=cap_mb)

    def test_safe_restore_keeps_an_oversize_file_the_cap_excluded(
        self, work_dir, checkpoint_base, monkeypatch,
    ):
        """The file is in no checkpoint, so deleting it is unrecoverable."""
        m = self._capped_mgr(checkpoint_base, monkeypatch)
        corpus = work_dir / "corpus.jsonl"
        corpus.write_bytes(b"original\n" + b"x" * (2 * 1024 * 1024))
        base = self._checkpoint(m, work_dir)

        corpus.write_bytes(b"agent appended\n" + b"y" * (2 * 1024 * 1024))
        m.record_agent_write(str(corpus))

        result = m.restore(str(work_dir), base, safe=True)

        assert result["success"] is True
        assert corpus.exists(), "safe restore deleted a file no checkpoint holds"
        assert corpus.read_bytes().startswith(b"agent appended")
        assert "corpus.jsonl" in result.get("skipped_oversize", [])

    def test_safe_restore_still_reverts_a_file_that_grew_past_the_cap(
        self, work_dir, checkpoint_base, monkeypatch,
    ):
        """Regression guard for the tempting wrong fix.

        Dropping every oversize path from the restore plan would also strand
        this one — small enough to be checkpointed, then bloated by the agent.
        It IS in the checkpoint, so a prior version exists and reverting to it
        is exactly what the user asked for. The rule has to key on "absent from
        the checkpoint", not on "large now".
        """
        m = self._capped_mgr(checkpoint_base, monkeypatch)
        grew = work_dir / "grew.txt"
        grew.write_text("precious original\n")
        base = self._checkpoint(m, work_dir)

        grew.write_bytes(b"agent bloated it\n" + b"b" * (2 * 1024 * 1024))
        m.record_agent_write(str(grew))

        result = m.restore(str(work_dir), base, safe=True)

        assert result["success"] is True
        assert grew.read_text() == "precious original\n"
        assert "grew.txt" in result["restored_files"]
        assert "grew.txt" not in result.get("skipped_oversize", [])

    def test_the_cap_boundary_is_the_same_on_both_sides_of_the_round_trip(
        self, work_dir, checkpoint_base, monkeypatch,
    ):
        """One threshold, checked from both ends.

        The checkpoint decides what to store and safe restore decides what may
        be deleted, and the safety of the pair rests on the two agreeing. A file
        at exactly the cap is stored (the test is strictly greater-than), so it
        must revert; one byte more is excluded, so it must be kept. Were the
        checkpoint side to drift to ``>=`` while restore kept ``>``, the at-cap
        file would be stored nowhere and recognised as capped nowhere — the
        exact gap that deletes it — and this fails.
        """
        cap = 1024 * 1024
        m = self._capped_mgr(checkpoint_base, monkeypatch, cap_mb=1)

        at_cap = work_dir / "at_cap.bin"
        over_cap = work_dir / "over_cap.bin"
        at_cap.write_bytes(b"o" * cap)
        over_cap.write_bytes(b"o" * (cap + 1))
        base = self._checkpoint(m, work_dir)

        at_cap.write_bytes(b"a" * cap)
        over_cap.write_bytes(b"a" * (cap + 1))
        m.record_agent_write(str(at_cap))
        m.record_agent_write(str(over_cap))

        result = m.restore(str(work_dir), base, safe=True)

        assert result["success"] is True
        # Stored, therefore recoverable, therefore reverted.
        assert at_cap.read_bytes() == b"o" * cap
        assert "at_cap.bin" in result["restored_files"]
        assert "at_cap.bin" not in result.get("skipped_oversize", [])
        # Never stored, therefore unrecoverable, therefore left alone.
        assert over_cap.read_bytes() == b"a" * (cap + 1)
        assert "over_cap.bin" in result.get("skipped_oversize", [])
        assert "over_cap.bin" not in result["restored_files"]

    def test_safe_restore_does_not_report_a_failed_delete_as_restored(
        self, mgr, work_dir, monkeypatch,
    ):
        """A delete_target whose unlink fails stays on disk — reporting it in
        restored_files is the same silent misreport the oversize fix closed."""
        base = self._checkpoint(mgr, work_dir)

        stubborn = work_dir / "stubborn.txt"
        stubborn.write_text("agent scratch\n")
        mgr.record_agent_write(str(stubborn))

        import pathlib

        real_unlink = pathlib.Path.unlink

        def failing_unlink(self, *args, **kwargs):
            if self.name == "stubborn.txt":
                raise OSError(13, "Permission denied")
            return real_unlink(self, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "unlink", failing_unlink)
        result = mgr.restore(str(work_dir), base, safe=True)

        assert result["success"] is True
        assert stubborn.exists()
        assert "stubborn.txt" not in result["restored_files"]
        assert result["failed_deletes"] == ["stubborn.txt"]

    def test_unsafe_restore_overwrites_everything(self, mgr, work_dir):
        base = self._checkpoint(mgr, work_dir)
        (work_dir / "main.py").write_text("agent version\n")
        mgr.record_agent_write(str(work_dir / "main.py"))
        (work_dir / "README.md").write_text("user hand edit\n")

        result = mgr.restore(str(work_dir), base, safe=False)
        assert result["success"] is True
        assert (work_dir / "main.py").read_text() == "print('hello')\n"
        assert (work_dir / "README.md").read_text() == "# Project\n"

    def test_record_agent_write_disabled_manager_noop(self, checkpoint_base, work_dir, monkeypatch):
        m = CheckpointManager(enabled=False)
        m.record_agent_write(str(work_dir / "main.py"))  # must not raise
        assert not (checkpoint_base / "store").exists()


# =========================================================================
# CheckpointManager — working dir resolution
# =========================================================================

class TestWorkingDirResolution:
    def test_registered_project_owns_writes_even_below_an_ancestor_marker(self, mgr, work_dir):
        (work_dir.parent / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        assert mgr.ensure_checkpoint(str(work_dir), "original")
        checkpoint = mgr.list_checkpoints(str(work_dir))[0]["hash"]
        target = work_dir / "main.py"
        target.write_text("agent\n", encoding="utf-8")
        mgr.record_agent_write(str(target))
        target.write_text("user\n", encoding="utf-8")
        result = mgr.restore(str(work_dir), checkpoint, safe=True)
        assert result["success"]
        assert target.read_text(encoding="utf-8") == "user\n"
        assert mgr.get_working_dir_for_path(str(target)) == str(work_dir)

    def test_resolves_project_root_markers(self, tmp_path, fake_home):
        m = CheckpointManager(enabled=True)

        git_proj = tmp_path / "myproject"
        (git_proj / "src").mkdir(parents=True)
        (git_proj / ".git").mkdir()
        (git_proj / "src" / "main.py").write_text("x\n")
        assert m.get_working_dir_for_path(
            str(git_proj / "src" / "main.py")
        ) == str(git_proj)

        # pyproject.toml marker, reached through a ~ path.
        py_proj = fake_home / "pyproj"
        (py_proj / "src").mkdir(parents=True)
        (py_proj / "pyproject.toml").write_text("[project]\n")
        (py_proj / "src" / "file.py").write_text("x\n")
        assert m.get_working_dir_for_path(
            f"~/{py_proj.name}/src/file.py"
        ) == str(py_proj)

    def test_falls_back_to_parent(self, fake_home):
        m = CheckpointManager(enabled=True)
        filepath = fake_home / "random" / "file.py"
        filepath.parent.mkdir(parents=True)
        filepath.write_text("x\n", encoding="utf-8")
        (fake_home / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        assert m.get_working_dir_for_path(str(filepath)) == str(filepath.parent)


# =========================================================================
# Git env isolation
# =========================================================================

class TestGitEnvIsolation:
    def test_env_pins_store_worktree_and_ignores_ambient_git_state(
        self, fake_home, tmp_path, monkeypatch,
    ):
        store = tmp_path / "store"
        work = tmp_path / "work"

        monkeypatch.setenv("GIT_INDEX_FILE", "/some/index")
        env = _git_env(store, str(work))
        assert env["GIT_DIR"] == str(store)
        assert env["GIT_WORK_TREE"] == str(work.resolve())
        # An ambient index must never leak in.
        assert "GIT_INDEX_FILE" not in env
        # Global/system git config is neutralised (no user hooks, no gpgsign).
        assert env["GIT_CONFIG_GLOBAL"] == os.devnull
        assert env["GIT_CONFIG_SYSTEM"] == os.devnull
        assert env["GIT_CONFIG_NOSYSTEM"] == "1"

        env = _git_env(
            store, str(work), index_file=store / "indexes" / "abc",
        )
        assert env["GIT_INDEX_FILE"].endswith(os.path.join("indexes", "abc"))

        # ~ in the work tree is expanded.
        tilde_work = fake_home / "work"
        tilde_work.mkdir()
        env = _git_env(store, f"~/{tilde_work.name}")
        assert env["GIT_WORK_TREE"] == str(tilde_work.resolve())


# =========================================================================
# Error resilience
# =========================================================================

class TestErrorResilience:


    def test_checkpoint_failures_never_raise(self, mgr, work_dir, monkeypatch):
        def broken_run_git(*args, **kwargs):
            raise OSError("git exploded")
        monkeypatch.setattr("agent.checkpoints.manager._run_git", broken_run_git)
        assert mgr.ensure_checkpoint(str(work_dir), "test") is False

        # ...and when git isn't installed at all.
        monkeypatch.setattr("shutil.which", lambda *args, **kwargs: None)
        mgr.new_turn()
        assert mgr.ensure_checkpoint(str(work_dir), "test") is False


class TestDirFileCount:
    """The 50k-file breadth guard counts only what a snapshot would stage."""

    def test_unchanged_directories_are_not_listed_again_and_a_shrunken_tree_gets_its_snapshot(
        self, mgr, work_dir, monkeypatch
    ):
        for name in ("a", "b", "c"):
            (work_dir / name).mkdir()
            (work_dir / name / "one.py").write_text("1\n")
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 4)  # the tree holds 5
        clock, monotonic, scandir, listed = time.time_ns(), time.monotonic, os.scandir, []
        monkeypatch.setattr(time, "time_ns", lambda: clock)

        def recorded(path):
            listed.append(Path(path))
            return scandir(path)

        def take():
            listed.clear()
            mgr.new_turn()
            with monkeypatch.context() as patch:
                patch.setattr(os, "scandir", recorded)
                taken = mgr.ensure_checkpoint(str(work_dir), "edit")
            return taken, {path for path in listed if path.is_relative_to(work_dir)}

        assert take()[0] is False
        assert work_dir in take()[1]  # just changed: it may change again within one timestamp tick
        clock += 10**10
        take()
        assert take() == (False, set())
        monkeypatch.setattr(time, "monotonic", lambda: monotonic() + 1000)
        assert work_dir in take()[1]  # periodic full read, for filesystems without folder timestamps
        (work_dir / "b" / "one.py").unlink()
        os.utime(work_dir / "b", ns=(1, 1))  # a distinct timestamp however coarse the clock is
        taken, relisted = take()
        assert taken and work_dir / "b" in relisted and work_dir not in relisted

    def test_a_listing_cut_at_the_limit_is_read_again_once_there_is_more_room(self, tmp_path, monkeypatch):
        work_dir = tmp_path / "tree"
        work_dir.mkdir()
        (work_dir / "r.py").write_text("1\n")
        (work_dir / "b").mkdir()
        for name in ("one.py", "two.py", "three.py"):
            (work_dir / "b" / name).write_text("1\n")
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 2)
        clock = time.time_ns() + 10**10  # every folder counts as settled
        monkeypatch.setattr(time, "time_ns", lambda: clock)
        assert _dir_file_count(str(work_dir)) == 3  # b was read only up to the limit
        (work_dir / "r.py").unlink()
        os.utime(work_dir, ns=(1, 1))
        assert _dir_file_count(str(work_dir)) == 3  # b's remembered 2 is a minimum, not its count

    def test_a_listing_with_an_unclassifiable_entry_is_never_reused(self, tmp_path, monkeypatch):
        work_dir = tmp_path / "tree"
        work_dir.mkdir()
        from types import SimpleNamespace
        from agent.checkpoints import candidates

        (work_dir / "sub").mkdir()
        for name in ("one.py", "two.py", "three.py"):
            (work_dir / "sub" / name).write_text("1\n")
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 2)
        clock = time.time_ns() + 10**10
        monkeypatch.setattr(time, "time_ns", lambda: clock)
        scandir, failing = os.scandir, [True]

        class Entry:
            def __init__(self, entry):
                self.name, self.path, self._entry = entry.name, entry.path, entry

            def is_dir(self, follow_symlinks=True):
                if failing[0] and self.name == "sub":
                    raise PermissionError(13, "transient", self.path)
                return self._entry.is_dir(follow_symlinks=follow_symlinks)

        class Listing:
            def __init__(self, path):
                self._entries = scandir(path)

            def __enter__(self):
                return (Entry(entry) for entry in self._entries)

            def __exit__(self, *exc):
                self._entries.close()

        monkeypatch.setattr(candidates, "os", SimpleNamespace(**{**vars(os), "scandir": Listing}))
        assert _dir_file_count(str(work_dir)) == 1  # counted as a file, as os.walk does
        failing[0] = False  # the error passes; no timestamp moves
        assert _dir_file_count(str(work_dir)) == 3

    @pytest.mark.platforms("linux")  # on Windows st_ctime_ns is the creation time
    def test_a_deletion_behind_a_restored_modification_time_is_seen(self, tmp_path, monkeypatch):
        work_dir = tmp_path / "tree"
        work_dir.mkdir()
        for name in ("one.py", "two.py"):
            (work_dir / name).write_text("1\n")
        clock = time.time_ns() + 10**10
        monkeypatch.setattr(time, "time_ns", lambda: clock)
        assert _dir_file_count(str(work_dir)) == 2
        before = os.stat(work_dir)
        probe = tmp_path / "tick"

        def ticked():  # the next change time must differ however coarse the kernel clock is
            probe.write_text("")
            return os.stat(probe).st_ctime_ns > before.st_ctime_ns

        wait_until(ticked, what="the file-system clock to advance")
        (work_dir / "two.py").unlink()
        os.utime(work_dir, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert _dir_file_count(str(work_dir)) == 1  # the change time still moved

    def test_rollback_counts_afresh_so_a_stale_refusal_never_loses_the_users_edits(
        self, mgr, work_dir, monkeypatch
    ):
        from types import SimpleNamespace
        from agent.checkpoints import candidates

        (work_dir / "main.py").write_text("v1\n")
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 2)
        clock = time.time_ns() + 10**10
        monkeypatch.setattr(time, "time_ns", lambda: clock)
        assert mgr.ensure_checkpoint(str(work_dir), "edit") is True
        first = mgr.list_checkpoints(str(work_dir))[0]["hash"]
        (work_dir / "x1.py").write_text("x")
        (work_dir / "x2.py").write_text("x")
        os.utime(work_dir, ns=(1, 1))  # a distinct timestamp however coarse the clock is

        # A filesystem whose folder timestamps do not move: the root keeps its first stamp.
        stamps, stat = {}, os.stat
        monkeypatch.setattr(candidates, "os", SimpleNamespace(**{**vars(os), "stat": lambda path, *a, **k: (
            stamps.setdefault(str(path), stat(path)) if str(path) == str(work_dir) else stat(path, *a, **k))}))
        mgr.new_turn()
        assert mgr.ensure_checkpoint(str(work_dir), "edit") is False  # 3 files: refused
        (work_dir / "x1.py").unlink()
        (work_dir / "x2.py").unlink()
        (work_dir / "main.py").write_text("user edit\n")

        assert mgr.restore(str(work_dir), first)["success"]
        assert (work_dir / "main.py").read_text() == "v1\n"
        undo = mgr.list_checkpoints(str(work_dir))[0]
        assert undo["hash"] != first and "pre-rollback" in undo["reason"]
        assert mgr.restore(str(work_dir), undo["hash"])["success"]
        assert (work_dir / "main.py").read_text() == "user edit\n"

    def test_checkpoint_guard_ignores_default_excluded_trees(
        self, mgr, work_dir, monkeypatch
    ):
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 5)
        build_dir = Path(work_dir) / "build"
        build_dir.mkdir()
        for idx in range(10):
            (build_dir / f"generated-{idx}.o").write_text("generated")
        # git applies a slash-less pattern (``*.log``) to a directory too.
        log_dir = Path(work_dir) / "run.log"
        log_dir.mkdir()
        for idx in range(10):
            (log_dir / f"part-{idx}.txt").write_text("log")

        assert mgr.ensure_checkpoint(work_dir, "before_edit") is True

    def test_checkpoint_guard_counts_retained_files_and_stops_at_limit(
        self, mgr, work_dir, monkeypatch
    ):
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 5)
        source_dir = Path(work_dir) / "src"
        source_dir.mkdir()
        for idx in range(10):
            (source_dir / f"module-{idx}.py").write_text("pass\n")

        assert _dir_file_count(work_dir) == 6
        assert mgr.ensure_checkpoint(work_dir, "before_edit") is False

    def test_refused_root_never_registers_or_owns_nested_writes(self, mgr, work_dir, monkeypatch):
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 1)
        project = work_dir / "nested"
        target = project / "src" / "main.py"
        target.parent.mkdir(parents=True)
        target.touch()
        (project / "pyproject.toml").touch()

        _touch_project(_store_path(), str(work_dir))  # registered by a build that did so before the check
        assert mgr.ensure_checkpoint(str(work_dir)) is False
        assert mgr.get_working_dir_for_path(str(target)) == str(project)

        # A root that outgrew the limit is still in use: retention must keep the snapshots it has.
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 50)
        mgr.new_turn()
        assert mgr.ensure_checkpoint(str(work_dir)) is True
        meta_path = _project_meta_path(_store_path(), _project_hash(str(work_dir)))
        meta_path.write_text(json.dumps({"workdir": str(work_dir), "last_touch": 1}))
        monkeypatch.setattr("agent.checkpoints.manager._MAX_FILES", 1)
        mgr.new_turn()
        assert mgr.ensure_checkpoint(str(work_dir)) is False
        assert json.loads(meta_path.read_text())["last_touch"] > 1


class TestSnapshotScopeGuards:
    def test_home_ancestors_are_never_snapshotted(self, mgr, fake_home, monkeypatch):
        nested_home = fake_home / "users" / "me"
        nested_home.mkdir(parents=True)
        (nested_home / "notes.md").write_text("mine\n")
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: nested_home))
        for broad in (nested_home.parent, nested_home.parent.parent):
            assert mgr.ensure_checkpoint(str(broad), "broad") is False

    def test_existing_store_drops_a_browser_profile_it_already_captured(
        self, mgr, work_dir, monkeypatch,
    ):
        import agent.checkpoints.manager as cm

        profile = work_dir / "chrome_cdp_profile" / "Default"
        profile.mkdir(parents=True)
        (profile / "Cookies").write_text("locked sqlite")
        # A build that predates the browser-profile exclude captures the profile...
        with monkeypatch.context() as old_build:
            old_build.setattr(cm, "DEFAULT_EXCLUDES",
                              [p for p in cm.DEFAULT_EXCLUDES if "chrome" not in p])
            assert mgr.ensure_checkpoint(str(work_dir), "old build") is True
        # ...Chromium then rewrites and locks it (unreadable here), and the next snapshot on this
        # build drops it from the same store without ever reading it.
        (profile / "Cookies").write_text("rewritten while locked")
        (profile / "Cookies").chmod(0)
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('again')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "new build") is True

        tree = subprocess.run(
            ["git", f"--git-dir={_store_path()}", "ls-tree", "-r", "--name-only",
             _ref_name(_project_hash(str(work_dir)))],
            capture_output=True, text=True, check=True,
        ).stdout.split()
        assert "main.py" in tree
        assert not any(p.startswith("chrome_cdp_profile/") for p in tree)


def _tree(work_dir: Path) -> set[str]:
    return set(subprocess.run(
        ["git", f"--git-dir={_store_path()}", "ls-tree", "-r", "--name-only",
         _ref_name(_project_hash(str(work_dir)))],
        capture_output=True, text=True, check=True,
    ).stdout.split())


class TestWarmTakeReusesProvenFacts:
    """A warm take skips rescans only when their answer is already known for this exact tree."""

    def _git_calls(self, monkeypatch) -> list[list[str]]:
        import agent.checkpoints.manager as cm
        calls: list[list[str]] = []
        real = cm._run_git

        def spy(args, *a, **kw):
            calls.append(list(args))
            return real(args, *a, **kw)

        monkeypatch.setattr(cm, "_run_git", spy)
        return calls

    def test_a_warm_edit_does_not_rescan_excludes_or_reread_the_ref(self, mgr, work_dir, monkeypatch):
        assert mgr.ensure_checkpoint(str(work_dir), "first") is True
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('two')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "second") is True  # proves the tree clean

        calls = self._git_calls(monkeypatch)
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('three')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "third") is True

        assert sum(c[0] in {"rev-parse", "for-each-ref"} for c in calls) == 1
        assert not any(c[:3] == ["ls-files", "--cached", "--ignored"] for c in calls)
        assert not any(c == ["ls-files", "--cached", "-z"] for c in calls)
        assert _tree(work_dir) == {"main.py", "README.md"}

    def test_dropping_a_gitignore_negation_still_drops_the_excluded_path(self, mgr, work_dir):
        # .gitignore beats info/exclude for ``add -A``, so the build/ tree is captured...
        (work_dir / "build").mkdir()
        (work_dir / "build" / "out.js").write_text("x\n")
        (work_dir / ".gitignore").write_text("!build/\n")
        assert mgr.ensure_checkpoint(str(work_dir), "negated") is True
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('two')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "still negated") is True
        assert "build/out.js" in _tree(work_dir)
        # ...and once the negation goes, info/exclude must apply again to the tracked copy.
        mgr.new_turn()
        (work_dir / ".gitignore").write_text("# no negation\n")
        assert mgr.ensure_checkpoint(str(work_dir), "negation removed") is True
        assert "build/out.js" not in _tree(work_dir)

    def test_a_ref_moved_back_to_an_unclean_commit_is_rescanned(self, mgr, work_dir, monkeypatch):
        import agent.checkpoints.manager as cm

        profile = work_dir / "chrome_cdp_profile" / "Default"
        profile.mkdir(parents=True)
        (profile / "Cookies").write_text("cookie")
        with monkeypatch.context() as old_build:
            old_build.setattr(cm, "DEFAULT_EXCLUDES",
                              [p for p in cm.DEFAULT_EXCLUDES if "chrome" not in p])
            assert mgr.ensure_checkpoint(str(work_dir), "old build") is True
        old = _run_git(["rev-parse", _ref_name(_project_hash(str(work_dir)))],
                       _store_path(), str(work_dir))[1]
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('two')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "new build") is True  # drops it, recorded clean
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('three')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "clean") is True
        assert not any(p.startswith("chrome_cdp_profile/") for p in _tree(work_dir))

        # Another ref writer (a pruner trim, a manual reset) moves the ref back.
        assert _run_git(["update-ref", _ref_name(_project_hash(str(work_dir))), old],
                        _store_path(), str(work_dir))[0]
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('four')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "after reset") is True
        assert not any(p.startswith("chrome_cdp_profile/") for p in _tree(work_dir))

    def test_a_lowered_cap_drops_a_file_an_earlier_checkpoint_kept(self, work_dir, checkpoint_base):
        (work_dir / "weights.bin").write_bytes(b"\0" * (2 * 1024 * 1024))
        roomy = CheckpointManager(enabled=True, max_snapshots=5, max_file_size_mb=10)
        assert roomy.ensure_checkpoint(str(work_dir), "roomy") is True
        assert "weights.bin" in _tree(work_dir)

        tight = CheckpointManager(enabled=True, max_snapshots=5, max_file_size_mb=1)
        (work_dir / "main.py").write_text("print('two')\n")
        assert tight.ensure_checkpoint(str(work_dir), "tight") is True
        assert "weights.bin" not in _tree(work_dir)
        assert "main.py" in _tree(work_dir)

    def test_failed_ref_lookup_aborts_without_wiping_history(self, mgr, work_dir, monkeypatch):
        import agent.checkpoints.manager as cm

        assert mgr.ensure_checkpoint(str(work_dir), "first") is True
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('two')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "second") is True
        before = mgr.list_checkpoints(str(work_dir))
        assert len(before) == 2

        real = cm._run_git

        def fail_ref_lookup(args, *a, **kw):
            if args and args[0] == "for-each-ref":
                return False, "", "timed out"
            return real(args, *a, **kw)

        with monkeypatch.context() as m:
            m.setattr(cm, "_run_git", fail_ref_lookup)
            mgr.new_turn()
            (work_dir / "main.py").write_text("print('three')\n")
            assert mgr.ensure_checkpoint(str(work_dir), "failed lookup") is False
        assert mgr.list_checkpoints(str(work_dir)) == before

    def test_trimming_at_max_snapshots_keeps_exclude_cache_warm(self, work_dir, checkpoint_base, monkeypatch):
        mgr = CheckpointManager(enabled=True, max_snapshots=2)
        for i in range(4):
            mgr.new_turn()
            (work_dir / "main.py").write_text(f"print({i})\n")
            assert mgr.ensure_checkpoint(str(work_dir), f"edit-{i}") is True
        assert len(mgr.list_checkpoints(str(work_dir))) == 2  # Pruner.trim rewrote commits

        calls = self._git_calls(monkeypatch)
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('after-trim')\n")
        assert mgr.ensure_checkpoint(str(work_dir), "after-trim") is True
        assert not any(c[:3] == ["ls-files", "--cached", "--ignored"] for c in calls)

    def test_file_growing_past_cap_during_add_is_still_dropped(self, work_dir, checkpoint_base, monkeypatch):
        import agent.checkpoints.manager as cm

        mgr = CheckpointManager(enabled=True, max_snapshots=5, max_file_size_mb=1)
        assert mgr.ensure_checkpoint(str(work_dir), "baseline") is True
        growing = work_dir / "growing.bin"
        growing.write_bytes(b"\0" * 1024)  # small during preflight
        (work_dir / "main.py").write_text("print('edit')\n")

        real = cm._run_git
        grew = [False]

        def grow_before_add(args, *a, **kw):
            if args and args[0] == "add" and not grew[0]:
                grew[0] = True
                growing.write_bytes(b"\0" * (2 * 1024 * 1024))
            return real(args, *a, **kw)

        monkeypatch.setattr(cm, "_run_git", grow_before_add)
        mgr.new_turn()
        assert mgr.ensure_checkpoint(str(work_dir), "grew during add") is True
        assert grew[0]
        assert "growing.bin" not in _tree(work_dir)
        assert "main.py" in _tree(work_dir)

    def test_first_checkpoint_in_sha256_store(self, mgr, work_dir, monkeypatch):
        monkeypatch.setenv("GIT_DEFAULT_HASH", "sha256")
        wd = str(work_dir)
        assert mgr.ensure_checkpoint(wd)
        tip = mgr.list_checkpoints(wd)[0]["hash"]
        if len(tip) != 64:
            pytest.skip("Git did not initialize a SHA-256 store")
        (work_dir / "main.py").write_text("changed")
        assert mgr.restore(wd, tip[:12])["success"]
        assert (work_dir / "main.py").read_text() == "print('hello')\n"


VANISHED_DURING_ADD = (
    "fatal: unable to stat 'claude-directsdk-roldywqs/inert_mcp.py':"
    " No such file or directory")


def _scripted_adds(monkeypatch, failures, before_first=None):
    """Fail the take's first ``len(failures)`` ``git add`` calls; later ones run real git."""
    import agent.checkpoints.manager as cm

    real = cm._run_git
    calls: list[list[str]] = []

    def spy(args, *a, **kw):
        if args and args[0] == "add":
            calls.append(list(args))
            if len(calls) == 1 and before_first is not None:
                before_first()
            if len(calls) <= len(failures):
                return False, "", failures[len(calls) - 1]
        return real(args, *a, **kw)

    monkeypatch.setattr(cm, "_run_git", spy)
    return calls


class TestProviderScratchDirAndVanishingFiles:
    """The provider's own temp dirs are never snapshotted, and losing one mid-``add`` is retried."""

    def test_provider_scratch_dir_is_excluded_from_the_snapshot(self, mgr, work_dir):
        scratch = work_dir / "claude-directsdk-roldywqs"
        scratch.mkdir()
        (scratch / "inert_mcp.py").write_text("inert\n")
        assert mgr.ensure_checkpoint(str(work_dir), "with provider scratch") is True
        tree = _tree(work_dir)
        assert "main.py" in tree
        assert not any(p.startswith("claude-directsdk-") for p in tree)

    def test_a_file_deleted_during_add_is_retried_once(self, mgr, work_dir, monkeypatch):
        (work_dir / "main.py").write_text("print('two')\n")
        calls = _scripted_adds(monkeypatch, [VANISHED_DURING_ADD])
        assert mgr.ensure_checkpoint(str(work_dir), "vanished during add") is True
        assert len(calls) == 2
        assert len(mgr.list_checkpoints(str(work_dir))) == 1
        assert "main.py" in _tree(work_dir)

    def test_the_retry_rescans_a_file_that_grew_past_the_cap(
        self, work_dir, checkpoint_base, monkeypatch,
    ):
        mgr = CheckpointManager(enabled=True, max_snapshots=5, max_file_size_mb=1)
        growing = work_dir / "growing.bin"
        growing.write_bytes(b"\0" * 1024)  # under the cap for the first scan
        (work_dir / "main.py").write_text("print('two')\n")
        calls = _scripted_adds(
            monkeypatch, [VANISHED_DURING_ADD],
            before_first=lambda: growing.write_bytes(b"\0" * (2 * 1024 * 1024)))
        assert mgr.ensure_checkpoint(str(work_dir), "grew while add failed") is True
        assert len(calls) == 2
        # Attempt 1 scanned a small file, so only the rescan hands git a pathspec file.
        assert not any(a.startswith("--pathspec-from-file=") for a in calls[0])
        assert any(a.startswith("--pathspec-from-file=") for a in calls[1])
        assert "growing.bin" not in _tree(work_dir)
        assert "main.py" in _tree(work_dir)

    @pytest.mark.parametrize("failure", [
        "fatal: unable to stat 'secret': Permission denied",
        "fatal: unable to stat 'long-name': File name too long",
        "fatal: Unable to create 'index.lock': File exists.",
    ])
    def test_a_persistent_add_failure_is_not_retried(self, mgr, work_dir, monkeypatch, failure):
        (work_dir / "main.py").write_text("print('two')\n")
        calls = _scripted_adds(monkeypatch, [failure])
        assert mgr.ensure_checkpoint(str(work_dir), "add failed") is False
        assert len(calls) == 1

    def test_repeated_vanishing_failures_stop_after_one_retry(self, mgr, work_dir, monkeypatch):
        (work_dir / "main.py").write_text("print('two')\n")
        calls = _scripted_adds(monkeypatch, [VANISHED_DURING_ADD] * 2)
        assert mgr.ensure_checkpoint(str(work_dir), "still vanishing") is False
        assert len(calls) == 2


def _on_add(monkeypatch, effect):
    """Run ``effect`` once, just before the take's ``git add`` reads the worktree."""
    import agent.checkpoints.manager as cm

    real = cm._run_git
    fired = [False]

    def spy(args, *a, **kw):
        if args and args[0] == "add" and not fired[0]:
            fired[0] = True
            effect()
        return real(args, *a, **kw)

    monkeypatch.setattr(cm, "_run_git", spy)
    return fired


def _failing(monkeypatch, matches):
    """Make every git call whose argv ``matches`` fail as if it timed out."""
    import agent.checkpoints.manager as cm

    real = cm._run_git

    def spy(args, *a, **kw):
        if matches(list(args)):
            return False, "", "timed out"
        return real(args, *a, **kw)

    monkeypatch.setattr(cm, "_run_git", spy)


class TestTakeSizeRuleAndFailClosed:
    """Checkpoint exclusion and safe-restore protection share one on-disk size rule."""

    def test_encoded_file_under_cap_on_disk_round_trips_through_safe_restore(
        self, work_dir, checkpoint_base,
    ):
        # working-tree-encoding stores a 750 KiB Latin-1 file as a 1.5 MiB UTF-8 blob.
        mgr = CheckpointManager(enabled=True, max_snapshots=50, max_file_size_mb=1)
        wd = str(work_dir)
        (work_dir / ".gitattributes").write_text("*.txt working-tree-encoding=ISO-8859-1\n")
        data = work_dir / "data.txt"
        original = "é".encode("latin-1") * (750 * 1024)
        data.write_bytes(original)
        assert mgr.ensure_checkpoint(wd, "initial") is True
        mgr.new_turn()
        base = mgr.list_checkpoints(wd)[0]["hash"]
        assert "data.txt" in _tree(work_dir)

        data.write_bytes(b"agent edit\n")
        mgr.record_agent_write(str(data))
        result = mgr.restore(wd, base, safe=True)

        assert result["success"] is True
        assert data.read_bytes() == original
        assert "data.txt" in result["restored_files"]
        assert "data.txt" not in result.get("skipped_oversize", [])

    def test_first_checkpoint_is_skipped_when_its_only_file_grows_past_the_cap(
        self, tmp_path, checkpoint_base, monkeypatch,
    ):
        mgr = CheckpointManager(enabled=True, max_snapshots=50, max_file_size_mb=1)
        project = tmp_path / "fresh"
        project.mkdir()
        download = project / "download.bin"
        download.write_bytes(b"\0" * 1024)
        with monkeypatch.context() as m:
            fired = _on_add(m, lambda: download.write_bytes(b"\0" * (2 * 1024 * 1024)))
            assert mgr.ensure_checkpoint(str(project), "grew during add") is False
        assert fired[0]
        assert mgr.list_checkpoints(str(project)) == []

        download.write_bytes(b"done\n")
        mgr.new_turn()
        assert mgr.ensure_checkpoint(str(project), "after it shrank") is True
        assert _tree(project) == {"download.bin"}

    def test_a_preflight_oversize_file_that_shrinks_before_add_keeps_its_stored_copy(
        self, work_dir, checkpoint_base, monkeypatch,
    ):
        # Base re-stats at drop time: a tracked file under the cap again keeps the
        # entry ``add`` left untouched, so safe restore still has a copy to revert to.
        mgr = CheckpointManager(enabled=True, max_snapshots=50, max_file_size_mb=1)
        wd = str(work_dir)
        report = work_dir / "report.txt"
        report.write_text("stored\n")
        assert mgr.ensure_checkpoint(wd, "initial") is True
        report.write_bytes(b"x" * (2 * 1024 * 1024))
        (work_dir / "main.py").write_text("print('edit')\n")
        _on_add(monkeypatch, lambda: report.write_text("rewritten\n"))

        mgr.new_turn()
        assert mgr.ensure_checkpoint(wd, "rewritten during add") is True
        assert "report.txt" in _tree(work_dir)

    def test_failed_post_add_diff_aborts_without_moving_the_ref(self, mgr, work_dir, monkeypatch):
        wd = str(work_dir)
        assert mgr.ensure_checkpoint(wd, "first") is True
        before = mgr.list_checkpoints(wd)
        _failing(monkeypatch, lambda argv: argv[0] == "diff-index")
        mgr.new_turn()
        (work_dir / "main.py").write_text("print('two')\n")
        assert mgr.ensure_checkpoint(wd, "diff failed") is False
        assert mgr.list_checkpoints(wd) == before

    def test_failed_first_take_listing_aborts(self, mgr, work_dir, monkeypatch):
        with monkeypatch.context() as m:
            # exactly the post-add listing, not the exclude or preflight listings
            _failing(m, lambda argv: argv in (["ls-files", "--cached", "-z"], ["ls-files", "--cached"]))
            assert mgr.ensure_checkpoint(str(work_dir), "listing failed") is False
        assert mgr.list_checkpoints(str(work_dir)) == []

    def test_unreadable_project_metadata_is_never_overwritten_with_cache_keys(
        self, mgr, work_dir, monkeypatch,
    ):
        import pathlib

        wd = str(work_dir)
        assert mgr.ensure_checkpoint(wd, "first") is True
        meta_path = _project_meta_path(_store_path(), _project_hash(wd))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert {"workdir", "workdir_parent_dev", "workdir_parent_ino"} <= meta.keys()

        real_read = pathlib.Path.read_text

        def flaky_read(self, *args, **kwargs):
            if self == meta_path:
                raise OSError(5, "Input/output error")
            return real_read(self, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(pathlib.Path, "read_text", flaky_read)
            mgr.new_turn()
            (work_dir / "main.py").write_text("print('two')\n")
            assert mgr.ensure_checkpoint(wd, "metadata unreadable") is True

        after = json.loads(meta_path.read_text(encoding="utf-8"))
        assert after["workdir"] == meta["workdir"]
        assert after["workdir_parent_dev"] == meta["workdir_parent_dev"]
        assert after["workdir_parent_ino"] == meta["workdir_parent_ino"]


class TestTouchProjectMalformedMeta:
    """_touch_project must not raise when the project metadata file is corrupted.

    The try/except in _touch_project only catches ``(OSError, ValueError)``.
    When ``json.load`` succeeds but returns a non-dict (e.g. a list ``[]``,
    ``null``, or a scalar), the subsequent ``meta["workdir"] = ...`` raises
    ``TypeError: list indices must be integers…``.  This TypeError propagates
    uncaught out of ``_touch_project`` and up through ``_take`` into
    ``ensure_checkpoint``, where it is swallowed by the broad ``except
    Exception`` safety net — but the effect is that the checkpoint is silently
    skipped for the entire session.

    Fix: add ``if not isinstance(meta, dict): meta = {}`` after parsing,
    mirroring the same guard already present in ``_list_projects``.
    """

    def test_non_dict_meta_does_not_raise(self, tmp_path):
        store = tmp_path / "store"
        workdir = str(tmp_path / "project")
        _init_store(store, workdir)

        dir_hash = _project_hash(workdir)
        meta_path = _project_meta_path(store, dir_hash)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text("[]", encoding="utf-8")

        # Must not raise TypeError
        _touch_project(store, workdir)

        # Metadata file should now be a valid dict with last_touch updated
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert "last_touch" in data
        assert "workdir" in data


# =========================================================================
# Security / input validation
# =========================================================================

class TestSecurity:
    def test_restore_rejects_argument_injection(self, mgr, work_dir):
        mgr.ensure_checkpoint(str(work_dir), "initial")
        result = mgr.restore(str(work_dir), "--patch")
        assert result["success"] is False
        assert "Invalid commit hash" in result["error"]
        assert "must not start with '-'" in result["error"]

        result = mgr.restore(str(work_dir), "-p")
        assert result["success"] is False
        assert "Invalid commit hash" in result["error"]

    def test_restore_rejects_invalid_hex_chars(self, mgr, work_dir):
        mgr.ensure_checkpoint(str(work_dir), "initial")
        result = mgr.restore(str(work_dir), "abc; rm -rf /")
        assert result["success"] is False
        assert "expected 4-64 hex characters" in result["error"]

        result = mgr.diff(str(work_dir), "abc&def")
        assert result["success"] is False
        assert "expected 4-64 hex characters" in result["error"]

    def test_restore_file_path_confined_to_working_dir(self, mgr, work_dir):
        mgr.ensure_checkpoint(str(work_dir), "initial")
        cps = mgr.list_checkpoints(str(work_dir))
        target_hash = cps[0]["hash"]

        result = mgr.restore(str(work_dir), target_hash, file_path=str(work_dir.parent / "outside_file.txt"))
        assert result["success"] is False
        assert "got absolute path" in result["error"]

        result = mgr.restore(str(work_dir), target_hash, file_path="../outside_file.txt")
        assert result["success"] is False
        assert "escapes the working directory" in result["error"]

        # Relative paths inside the working dir are accepted, nested included.
        result = mgr.restore(str(work_dir), target_hash, file_path="main.py")
        assert result["success"] is True

        (work_dir / "subdir").mkdir()
        (work_dir / "subdir" / "test.txt").write_text("hello")
        mgr.new_turn()
        mgr.ensure_checkpoint(str(work_dir), "second")
        cps = mgr.list_checkpoints(str(work_dir))
        result = mgr.restore(str(work_dir), cps[0]["hash"], file_path="subdir/test.txt")
        assert result["success"] is True


# =========================================================================
# GPG / global git config isolation
# =========================================================================

class TestGpgIsolation:
    def test_checkpoint_works_with_global_gpgsign_and_broken_gpg(
        self, work_dir, checkpoint_base, monkeypatch, tmp_path,
    ):
        fake_home = tmp_path / "fake_home"
        fake_home.mkdir()
        (fake_home / ".gitconfig").write_text(
            "[user]\n    email = real@user.com\n    name = Real User\n"
            "[commit]\n    gpgsign = true\n"
            "[tag]\n    gpgSign = true\n"
            "[gpg]\n    program = /nonexistent/fake-gpg-binary\n"
        )
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.delenv("GPG_TTY", raising=False)
        monkeypatch.delenv("DISPLAY", raising=False)

        m = CheckpointManager(enabled=True)
        assert m.ensure_checkpoint(str(work_dir), reason="with-global-gpgsign") is True
        assert len(m.list_checkpoints(str(work_dir))) == 1


# =========================================================================
# prune_checkpoints + maybe_auto_prune_checkpoints
# =========================================================================

def _seed_legacy_repo(base: Path, name: str, workdir: Path, mtime: float | None = None) -> Path:
    """Create a minimal pre-v2 shadow repo directly under base."""
    shadow = base / name
    shadow.mkdir(parents=True)
    (shadow / "HEAD").write_text("ref: refs/heads/main\n")
    (shadow / "HERMES_WORKDIR").write_text(str(workdir) + "\n")
    (shadow / "info").mkdir()
    (shadow / "info" / "exclude").write_text("node_modules/\n")
    if mtime is not None:
        for p in shadow.rglob("*"):
            os.utime(p, (mtime, mtime))
        os.utime(shadow, (mtime, mtime))
    return shadow


class TestPruneCheckpointsLegacy:
    """Backwards-compat: prune still handles pre-v2 per-project shadow repos."""

    def test_deletes_orphan_when_workdir_missing(self, tmp_path):
        base = tmp_path / "checkpoints"
        alive_work = tmp_path / "alive"
        alive_work.mkdir()
        alive_repo = _seed_legacy_repo(base, "aaaa" * 4, alive_work)
        orphan_repo = _seed_legacy_repo(base, "bbbb" * 4, tmp_path / "was-deleted")

        result = prune_checkpoints(retention_days=0, checkpoint_base=base)

        assert result["scanned"] == 2
        assert result["deleted_orphan"] == 1
        assert result["deleted_stale"] == 0
        assert alive_repo.exists()
        assert not orphan_repo.exists()


    def test_noop_cases_delete_nothing(self, tmp_path):
        # Missing base.
        result = prune_checkpoints(checkpoint_base=tmp_path / "does-not-exist")
        assert result["scanned"] == 0
        assert result["deleted_orphan"] == 0

        base = tmp_path / "checkpoints"
        orphan = _seed_legacy_repo(base, "ffff" * 4, tmp_path / "gone")
        (base / "garbage-dir").mkdir()
        (base / "garbage-dir" / "random.txt").write_text("hi")

        # delete_orphans=False keeps orphans; non-shadow dirs aren't even scanned.
        result = prune_checkpoints(
            retention_days=0, delete_orphans=False, checkpoint_base=base,
        )
        assert result["scanned"] == 1
        assert result["deleted_orphan"] == 0
        assert orphan.exists()
        assert (base / "garbage-dir").exists()


class TestPruneCheckpointsPreV2PreviewExecutionParity:
    """P2 fix on PR #147152: `store_status()`'s pre-v2 ``orphan_confirmable``
    must agree with what ``prune_checkpoints()`` actually deletes, including
    the blank-marker and unreadable-marker edge cases that the old
    ``(not wd)`` truthiness check previewed as prunable while execution
    skipped them.
    """

    @staticmethod
    def _seed_shadow(
        base, name, workdir=None, *, blank_marker=False, unreadable_marker=False,
    ):
        shadow = base / name
        shadow.mkdir(parents=True)
        (shadow / "HEAD").write_text("ref: refs/heads/main\n")
        (shadow / "info").mkdir()
        (shadow / "info" / "exclude").write_text("node_modules/\n")
        if blank_marker:
            # Marker exists but strips to "" — a blank HERMES_WORKDIR.
            (shadow / "HERMES_WORKDIR").write_text("\n")
        elif unreadable_marker:
            marker = shadow / "HERMES_WORKDIR"
            marker.write_text(str(workdir) + "\n")
            marker.chmod(0o000)
        elif workdir is not None:
            (shadow / "HERMES_WORKDIR").write_text(str(workdir) + "\n")
        # No marker file at all when workdir is None and not blank/unreadable.
        return shadow

    def test_blank_marker_not_confirmable_nor_deleted(self, tmp_path):
        base = tmp_path / "checkpoints"
        gone = tmp_path / "was-deleted"
        blank_repo = self._seed_shadow(base, "aaaa" * 4, gone, blank_marker=True)

        info = store_status(checkpoint_base=base)
        entry = info["pre_v2_projects"][0]
        assert entry["orphan_confirmable"] is False
        assert entry["unconfirmable_reason"] == "blank workdir recorded"

        result = prune_checkpoints(retention_days=0, checkpoint_base=base, delete_orphans=True)
        assert result["deleted_orphan"] == 0
        assert blank_repo.exists()

    def test_unreadable_marker_not_confirmable_nor_deleted(self, tmp_path):
        base = tmp_path / "checkpoints"
        gone = tmp_path / "was-deleted"
        repo = self._seed_shadow(base, "bbbb" * 4, gone, unreadable_marker=True)
        try:
            info = store_status(checkpoint_base=base)
            entry = info["pre_v2_projects"][0]
            assert entry["marker_unreadable"] is True
            assert entry["orphan_confirmable"] is False
            assert entry["unconfirmable_reason"] == "shadow repo marker is unreadable"

            result = prune_checkpoints(retention_days=0, checkpoint_base=base, delete_orphans=True)
            assert result["deleted_orphan"] == 0
            assert repo.exists()
        finally:
            (repo / "HERMES_WORKDIR").chmod(0o644)  # allow tmp cleanup

    def test_none_marker_is_not_confirmable_and_kept(self, tmp_path):
        base = tmp_path / "checkpoints"
        repo = self._seed_shadow(base, "cccc" * 4, None)  # no marker file

        info = store_status(checkpoint_base=base)
        entry = info["pre_v2_projects"][0]
        assert entry["orphan_confirmable"] is False
        assert entry["unconfirmable_reason"] == "no workdir recorded (marker absent)"

        result = prune_checkpoints(retention_days=0, checkpoint_base=base, delete_orphans=True)
        assert result["deleted_orphan"] == 0
        assert repo.exists()

    def test_preview_set_equals_execution_set(self, tmp_path):
        """The core invariant: the set of pre-v2 repos the preview marks
        ``orphan_confirmable`` is exactly the set prune deletes, across all
        marker states (blank / unreadable / missing / live / gone)."""
        base = tmp_path / "checkpoints"
        alive = tmp_path / "alive"
        alive.mkdir()
        gone = tmp_path / "was-deleted"
        repos = {
            "blank": self._seed_shadow(base, "aaaa" * 4, gone, blank_marker=True),
            "unreadable": self._seed_shadow(base, "bbbb" * 4, gone, unreadable_marker=True),
            "none": self._seed_shadow(base, "cccc" * 4, None),
            "live": self._seed_shadow(base, "dddd" * 4, alive),
            "gone": self._seed_shadow(base, "eeee" * 4, gone),
        }
        try:
            info = store_status(checkpoint_base=base)
            # Map each shadow path back to its semantic key, then compare
            # confirmable sets. Only a recorded workdir that is observably
            # gone is confirmable; blank / unreadable / absent-marker repos are
            # all preserved (none of them confirm the project is gone).
            by_path = {str(repo): name for name, repo in repos.items()}
            confirmable = {
                by_path[p["path"]] for p in info["pre_v2_projects"] if p["orphan_confirmable"]
            }
            assert confirmable == {"gone"}

            result = prune_checkpoints(retention_days=0, checkpoint_base=base, delete_orphans=True)
            assert result["deleted_orphan"] == 1
            deleted = {name for name, repo in repos.items() if not repo.exists()}
            assert deleted == {"gone"}
        finally:
            for repo in repos.values():
                marker = repo / "HERMES_WORKDIR"
                if marker.exists():
                    marker.chmod(0o644)


class TestPruneCheckpointsV2:
    """v2 pruning walks the shared store's projects/ metadata."""

    def test_deletes_orphan_project_entry(self, tmp_path, monkeypatch):
        base = get_hermes_home() / "checkpoints"

        alive = tmp_path / "alive"
        alive.mkdir()
        (alive / "f").write_text("a")
        gone = tmp_path / "was-gone"
        gone.mkdir()
        (gone / "g").write_text("b")

        m = CheckpointManager(enabled=True)
        assert m.ensure_checkpoint(str(alive), "alive") is True
        m.new_turn()
        assert m.ensure_checkpoint(str(gone), "gone") is True

        # Simulate deletion of "gone"
        shutil.rmtree(gone)

        result = prune_checkpoints(retention_days=0, checkpoint_base=base)

        assert result["deleted_orphan"] >= 1
        # Alive project survives
        alive_hash = _project_hash(str(alive))
        assert (base / "store" / "projects" / f"{alive_hash}.json").exists()
        # Gone project metadata wiped
        gone_hash = _project_hash(str(gone))
        assert not (base / "store" / "projects" / f"{gone_hash}.json").exists()

    def test_retention_prunes_stale_projects_and_legacy_archives(
        self, tmp_path, monkeypatch,
    ):
        base = get_hermes_home() / "checkpoints"

        fresh = tmp_path / "fresh"
        fresh.mkdir()
        (fresh / "f").write_text("f")
        stale = tmp_path / "stale"
        stale.mkdir()
        (stale / "s").write_text("s")

        m = CheckpointManager(enabled=True)
        m.ensure_checkpoint(str(fresh), "fresh")
        m.new_turn()
        m.ensure_checkpoint(str(stale), "stale")

        # Backdate stale's last_touch to 60 days ago
        stale_hash = _project_hash(str(stale))
        meta_path = base / "store" / "projects" / f"{stale_hash}.json"
        meta = json.loads(meta_path.read_text())
        meta["last_touch"] = time.time() - 60 * 86400
        meta_path.write_text(json.dumps(meta))

        # A legacy-<ts>/ archive older than retention is wiped too.
        old_legacy = base / "legacy-20200101-000000"
        old_legacy.mkdir()
        (old_legacy / "junk").write_bytes(b"x" * 1000)
        old = time.time() - 60 * 86400
        for p in old_legacy.rglob("*"):
            os.utime(p, (old, old))
        os.utime(old_legacy, (old, old))

        result = prune_checkpoints(
            retention_days=30, delete_orphans=False, checkpoint_base=base,
        )

        assert result["deleted_stale"] >= 2
        fresh_hash = _project_hash(str(fresh))
        assert (base / "store" / "projects" / f"{fresh_hash}.json").exists()
        assert not meta_path.exists()
        assert not old_legacy.exists()


class TestPruneCheckpointsOrphanAllowlist:
    """P1 fix on PR #69141: the confirmation preview must bind to exactly
    what gets deleted. A project that only becomes orphaned *after* the
    preview was built (e.g. its workdir vanishes while a human is answering
    the y/N prompt) must survive a rescan-based prune unless its identity
    was in the previewed/approved set.
    """

    def test_v2_allowlist_restricts_deletion_to_approved_hash(self, tmp_path, monkeypatch):
        base = get_hermes_home() / "checkpoints"

        previewed = tmp_path / "previewed-gone"
        previewed.mkdir()
        (previewed / "f").write_text("a")
        newly_gone = tmp_path / "newly-gone"
        newly_gone.mkdir()
        (newly_gone / "f").write_text("b")

        m = CheckpointManager(enabled=True)
        assert m.ensure_checkpoint(str(previewed), "previewed") is True
        m.new_turn()
        assert m.ensure_checkpoint(str(newly_gone), "newly-gone") is True

        shutil.rmtree(previewed)
        shutil.rmtree(newly_gone)

        previewed_hash = _project_hash(str(previewed))
        newly_gone_hash = _project_hash(str(newly_gone))

        result = prune_checkpoints(
            retention_days=0, checkpoint_base=base,
            orphan_allowlist={previewed_hash},
        )

        assert result["deleted_orphan"] == 1
        assert not (base / "store" / "projects" / f"{previewed_hash}.json").exists()
        # Not in the allowlist -> survives this prune even though it is orphaned.
        assert (base / "store" / "projects" / f"{newly_gone_hash}.json").exists()

    def test_pre_v2_allowlist_restricts_deletion_to_approved_path(self, tmp_path):
        base = tmp_path / "checkpoints"
        previewed_repo = _seed_legacy_repo(base, "aaaa" * 4, tmp_path / "previewed-gone")
        newly_gone_repo = _seed_legacy_repo(base, "bbbb" * 4, tmp_path / "newly-gone")

        result = prune_checkpoints(
            retention_days=0, checkpoint_base=base,
            orphan_allowlist={str(previewed_repo)},
        )

        assert result["deleted_orphan"] == 1
        assert not previewed_repo.exists()
        assert newly_gone_repo.exists()

    def test_end_to_end_timing_change_during_confirmation_prompt(self, tmp_path, monkeypatch):
        """Reproduces the exact PR #69141 review scenario end-to-end through
        `hermes checkpoints prune`: the preview shows one pre-v2 orphan; a
        second project's workdir is removed by the input() callback while
        the human is "answering" the prompt. Only the previewed orphan may
        be deleted.
        """
        import hermes_cli.checkpoints as checkpoints_cli

        base = get_hermes_home() / "checkpoints"

        previewed_work = tmp_path / "was-deleted-before-preview"
        still_alive_work = tmp_path / "still-alive-during-preview"
        still_alive_work.mkdir()
        _seed_legacy_repo(base, "eeee" * 4, previewed_work)
        second_repo = _seed_legacy_repo(base, "ffff" * 4, still_alive_work)

        def _confirm_and_go_stale(_prompt):
            # Simulate the workdir disappearing after the preview was shown
            # but before the human's answer is processed.
            shutil.rmtree(still_alive_work)
            return "y"

        monkeypatch.setattr("builtins.input", _confirm_and_go_stale)

        args = argparse.Namespace(
            retention_days=0, max_size_mb=0, keep_orphans=False, force=False,
        )
        rc = checkpoints_cli.cmd_prune(args)

        assert rc == 0
        # The orphan shown in the preview is gone.
        assert not (base / ("eeee" * 4)).exists()
        # The one that only went orphan mid-confirmation must survive.
        assert second_repo.exists()


class TestPruneSweepsTmpPackDebris:
    """A ``git gc`` killed by the store timeout strands ``tmp_pack_*`` files in
    ``objects/pack/``; ``gc.auto=0`` means git itself never reclaims them and the gc
    only runs when a ref moved — so the prune sweeps the debris unconditionally (#115410)."""

    def test_sweeps_debris_even_when_no_ref_moved(self, checkpoint_base, tmp_path, monkeypatch):
        import agent.checkpoints.manager as cm
        monkeypatch.setattr("hermes_cli.gitlock._git_proc_running", lambda: False)
        work = tmp_path / "proj"
        work.mkdir()
        (work / "f").write_text("f")
        CheckpointManager(enabled=True).ensure_checkpoint(str(work), "seed")

        pack = checkpoint_base / "store" / "objects" / "pack"
        pack.mkdir(parents=True, exist_ok=True)
        debris = pack / "tmp_pack_killedGc"
        debris.write_bytes(b"x" * 512)
        stamp = time.time() - 11 * 60  # past the sweep's 10-minute age floor
        os.utime(debris, (stamp, stamp))
        fresh = pack / "tmp_pack_inFlight"
        fresh.write_bytes(b"y")

        result = prune_checkpoints(retention_days=30, delete_orphans=False, checkpoint_base=checkpoint_base)

        assert result["deleted_stale"] == 0  # no ref moved: the expensive gc never ran…
        assert not debris.exists()           # …but the debris is still swept
        assert fresh.exists()                # a pack possibly being written NOW is spared
        assert result["bytes_freed"] >= 512


class TestMaybeAutoPruneCheckpoints:
    def test_prunes_once_then_skips_within_interval(self, tmp_path):
        base = tmp_path / "checkpoints"
        base.mkdir()
        # A corrupt marker is treated as "no prior run".
        (base / ".last_prune").write_text("not-a-timestamp")
        _seed_legacy_repo(base, "0000" * 4, tmp_path / "gone")

        out = maybe_auto_prune_checkpoints(
            checkpoint_base=base, min_interval_hours=24,
        )
        assert out["skipped"] is False
        assert out["result"]["deleted_orphan"] == 1
        assert (base / ".last_prune").exists()

        _seed_legacy_repo(base, "2222" * 4, tmp_path / "also-gone")
        second = maybe_auto_prune_checkpoints(
            checkpoint_base=base, min_interval_hours=24,
        )
        assert second["skipped"] is True
        assert (base / ("2222" * 4)).exists()


# =========================================================================
# store_status / clear_all / clear_legacy
# =========================================================================

class TestStoreStatus:
    def test_reports_projects_and_legacy(self, tmp_path, monkeypatch, work_dir):
        base = get_hermes_home() / "checkpoints"

        m = CheckpointManager(enabled=True)
        m.ensure_checkpoint(str(work_dir), "initial")

        # Add a legacy archive dir manually
        legacy = base / "legacy-20200101-000000"
        legacy.mkdir()
        (legacy / "junk").write_bytes(b"x" * 100)

        info = store_status()
        assert info["project_count"] == 1
        assert info["projects"][0]["workdir"] == str(work_dir.resolve())
        assert info["projects"][0]["commits"] >= 1
        assert info["projects"][0]["exists"] is True
        assert len(info["legacy_archives"]) == 1
        assert info["legacy_archives"][0]["size_bytes"] >= 100


class TestClearFunctions:
    def test_clear_all_wipes_base_then_is_a_noop(self, tmp_path, monkeypatch, work_dir):
        base = get_hermes_home() / "checkpoints"
        m = CheckpointManager(enabled=True)
        m.ensure_checkpoint(str(work_dir), "initial")
        assert base.exists()

        result = clear_all()
        assert result["deleted"] is True
        assert result["bytes_freed"] > 0
        assert not base.exists()

        # Second call on a now-missing base is a no-op, not an error.
        result = clear_all()
        assert result["deleted"] is False
        assert result["bytes_freed"] == 0

    def test_clear_legacy_only_removes_legacy_dirs(
        self, tmp_path, monkeypatch, work_dir,
    ):
        base = get_hermes_home() / "checkpoints"
        m = CheckpointManager(enabled=True)
        m.ensure_checkpoint(str(work_dir), "initial")

        legacy = base / "legacy-20200101-000000"
        legacy.mkdir()
        (legacy / "junk").write_bytes(b"x" * 1000)

        result = clear_legacy()
        assert result["deleted"] == 1
        assert result["bytes_freed"] >= 1000
        assert not legacy.exists()
        # Store preserved
        assert (base / "store" / "HEAD").exists()


# =========================================================================
# Orphan pruning must not act on an unreachable volume
# =========================================================================

class TestOrphanPruneRequiresObservableDeletion:
    """A missing workdir is ambiguous: deleted, or just not mounted right now.

    Orphan pruning deletes a project's whole checkpoint history and runs
    unattended at startup (``maybe_auto_prune_checkpoints`` from the CLI and
    the gateway), so it must only fire when the deletion is something we
    actually observed — the parent directory present, the project gone. An
    unplugged drive, a share behind a downed VPN, or a bind-mount absent from
    this container must not cost the user their restore points.
    """

    def _project_with_history(self, work_dir, checkpoint_base, monkeypatch):
        m = CheckpointManager(enabled=True, max_snapshots=10)
        m.ensure_checkpoint(str(work_dir), "initial")
        return m

    def _history_survives(self, checkpoint_base, work_dir):
        store = _store_path(checkpoint_base)
        return _project_meta_path(
            store, _project_hash(str(work_dir))
        ).exists()

    def test_absent_workdir_without_deletion_evidence_keeps_history(
        self, tmp_path, checkpoint_base, monkeypatch,
    ):
        """Two unmount shapes, both ambiguous → both keep their history.

        1. The whole mount disappears (parent missing too).
        2. The mount point outlives the volume as an empty dir — the classic
           static layout (fstab entry, container bind-mount) does not remove
           the mount point on unmount, and an empty parent looks exactly the
           same whether the volume was detached or the project deleted.
        """
        vanished_mount = tmp_path / "mnt-a"
        vanished = vanished_mount / "work" / "proj"
        vanished.mkdir(parents=True)
        (vanished / "main.py").write_text("print('x')\n")
        self._project_with_history(vanished, checkpoint_base, monkeypatch)

        mount_point = tmp_path / "mnt-b" / "volume"
        unmounted = mount_point / "proj"
        unmounted.mkdir(parents=True)
        (unmounted / "main.py").write_text("print('y')\n")
        self._project_with_history(unmounted, checkpoint_base, monkeypatch)

        shutil.rmtree(vanished_mount)
        shutil.rmtree(unmounted)
        assert not vanished.exists()
        assert mount_point.is_dir() and not any(mount_point.iterdir())

        prune_checkpoints(
            retention_days=0, delete_orphans=True, checkpoint_base=checkpoint_base,
        )

        assert self._history_survives(checkpoint_base, vanished), (
            "checkpoint history was deleted for a project whose volume was "
            "merely unmounted"
        )
        assert self._history_survives(checkpoint_base, unmounted), (
            "checkpoint history was deleted for a project whose mount point "
            "merely survived the unmount as an empty directory"
        )


    def test_populated_underlay_mountpoint_keeps_its_checkpoints(
        self, tmp_path, checkpoint_base, monkeypatch,
    ):
        """A detached volume exposing a populated underlay dir → keep history.

        An entry in the parent does not prove the project volume is attached.
        Unmounting swaps which directory is visible at the mount point's
        path: the mounted filesystem's root gives way to the *underlying*
        directory, whose own files (a ``.keep`` placeholder, sibling mount
        points) become visible. Those entries were never next to the project,
        so they must not corroborate an orphan classification — yet a naive
        "parent has any entry" guard treats them as proof of deletion.

        Simulate the detach faithfully: the directory visible at
        ``mnt/volume`` after the unmount is a *different* directory (new
        inode — the underlay) carrying a ``.keep`` placeholder.
        """
        mount_point = tmp_path / "mnt" / "volume"
        work_dir = mount_point / "project"
        work_dir.mkdir(parents=True)
        (work_dir / "main.py").write_text("print('x')\n")
        self._project_with_history(work_dir, checkpoint_base, monkeypatch)

        # Detach: the directory that was mounted at the path (with the
        # project on it) stops being visible there; the underlay directory —
        # same path, different directory, its own contents — shows through,
        # exposing a placeholder. Renaming (rather than deleting) the mounted
        # directory keeps its inode alive, so the underlay directory is
        # guaranteed a distinct identity, exactly as in a real unmount.
        mount_point.rename(tmp_path / "detached-volume")
        mount_point.mkdir()
        (mount_point / ".keep").write_text("")
        assert not work_dir.exists()
        assert any(mount_point.iterdir())

        result = prune_checkpoints(
            retention_days=0, delete_orphans=True, checkpoint_base=checkpoint_base,
        )

        assert result["deleted_orphan"] == 0
        assert self._history_survives(checkpoint_base, work_dir), (
            "checkpoint history was deleted because underlay entries exposed "
            "by an unmount were mistaken for attachment evidence"
        )

    def test_recorded_parent_identity_survives_probe_failure_on_touch(
        self, tmp_path, checkpoint_base, monkeypatch,
    ):
        """A later failed evidence probe must not erase recorded identity."""
        from agent.checkpoints.manager import _register_project

        parent = tmp_path / "projects"
        work_dir = parent / "proj"
        work_dir.mkdir(parents=True)
        (work_dir / "main.py").write_text("print('x')\n")
        self._project_with_history(work_dir, checkpoint_base, monkeypatch)

        store = _store_path(checkpoint_base)
        meta_path = _project_meta_path(store, _project_hash(str(work_dir)))
        before = json.loads(meta_path.read_text())
        assert "workdir_parent_dev" in before
        assert "workdir_parent_ino" in before

        # Re-register while the evidence probe fails (e.g. transient I/O
        # error): the previously recorded identity must be preserved.
        monkeypatch.setattr(
            "agent.checkpoints.manager._volume_evidence", lambda _wd: {},
        )
        _register_project(store, str(work_dir))

        after = json.loads(meta_path.read_text())
        assert after["workdir_parent_dev"] == before["workdir_parent_dev"]
        assert after["workdir_parent_ino"] == before["workdir_parent_ino"]


# =========================================================================
# session_diff — cumulative "what changed" view that powers /diff session
# =========================================================================

class TestSessionDiff:
    def test_empty_when_nothing_changed(self, mgr, work_dir):
        """No checkpoints, and a checkpoint with no later edits, both report empty."""
        result = mgr.session_diff(str(work_dir))
        assert result["success"] is True
        assert result.get("empty") is True
        assert result["diff"] == ""

        mgr.ensure_checkpoint(str(work_dir), "baseline")
        result = mgr.session_diff(str(work_dir))
        assert result["success"] is True
        assert result.get("empty") is True
        assert result["diff"] == ""


    def test_includes_newly_added_files(self, mgr, work_dir):
        mgr.ensure_checkpoint(str(work_dir), "baseline")
        (work_dir / "feature.py").write_text("x = 1\n")

        result = mgr.session_diff(str(work_dir))
        assert result["success"] is True
        assert "feature.py" in result["diff"]
        assert "+x = 1" in result["diff"]
