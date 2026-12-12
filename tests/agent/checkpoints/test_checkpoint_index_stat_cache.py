"""Checkpoint index resets: content-safe by default, stat-cache-keeping on opt-in.

A plain ``git read-tree <tip>`` writes every index entry with zeroed stat data,
so the ``git add -A`` of the next checkpoint re-reads and re-hashes every
tracked file. That is the default because it sees every content change: the
first test below pins a same-size rewrite that restores the old mtime, which a
kept stat cache can miss.

``checkpoints.trust_stat_cache`` opts into ``read-tree -m``, which keeps the
cached stat of unchanged files across the resets in ``_take``, ``diff`` and
``_safe_restore_plan`` so a checkpoint costs what changed rather than the
project's whole size.
"""

import os
import re
import time
from pathlib import Path

import pytest

from agent.checkpoints.manager import (
    CheckpointManager,
    _index_path,
    _project_hash,
    _run_git,
    _store_path,
)
from hermes_constants import get_hermes_home

_MTIME = re.compile(r"^\s*mtime: (\d+):(\d+)", re.MULTILINE)


@pytest.fixture()
def project(tmp_path):
    d = tmp_path / "project"
    d.mkdir()
    # Backdate the files so no entry is "racily clean": git smudges the cached
    # size of an entry whose mtime is not older than the index file itself.
    past = time.time() - 3600
    for i in range(5):
        f = d / f"f{i}.txt"
        f.write_text(f"content {i}\n")
        os.utime(f, (past, past))
    return d


@pytest.fixture()
def mgr():
    return CheckpointManager(enabled=True, max_snapshots=50, trust_stat_cache=True)


def _index_mtimes(project: Path) -> dict[str, int]:
    """Cached mtime seconds per path in the project's checkpoint index."""
    store = _store_path(get_hermes_home() / "checkpoints")
    index = _index_path(store, _project_hash(str(project)))
    ok, out, err = _run_git(["ls-files", "--debug"], store, str(project), index_file=index)
    assert ok, err
    # ``--debug`` prints the path, then indented ctime/mtime/dev/... lines.
    mtimes = {}
    for block in re.split(r"^(?=\S)", out, flags=re.MULTILINE):
        if block.strip():
            match = _MTIME.search(block)
            assert match, block
            mtimes[block.splitlines()[0]] = int(match.group(1))
    return mtimes


def _checkpointed_bytes(project: Path, commit: str, name: str) -> str:
    store = _store_path(get_hermes_home() / "checkpoints")
    ok, out, err = _run_git(["show", f"{commit}:{name}"], store, str(project))
    assert ok, err
    return out.strip()


def _spy_on_staging(monkeypatch, project: Path) -> dict[str, int]:
    """Capture the index's cached mtimes just before ``add -A`` runs."""
    seen: dict[str, int] = {}
    original = CheckpointManager._stage_with_oversize_preflight

    def spy(self, store, working_dir, index_file):
        seen.update(_index_mtimes(project))
        return original(self, store, working_dir, index_file)

    monkeypatch.setattr(CheckpointManager, "_stage_with_oversize_preflight", spy)
    return seen


def test_default_captures_a_same_size_rewrite_that_restores_mtime(project):
    """Regression: by default a checkpoint must not trust the stat cache.

    ``cp -p``, archive extraction and re-stamping build steps rewrite a file
    without changing its size or mtime. With the stat cache kept, git sees the
    same size and mtime (plus the same ctime: on Windows it is the creation
    time, elsewhere whole seconds are compared by default) and reports no
    change, so the edit is never checkpointed and cannot be rolled back.
    """
    mgr = CheckpointManager(enabled=True, max_snapshots=50)
    assert mgr.trust_stat_cache is False

    target = project / "f0.txt"
    target.write_bytes(b"aaaa")
    past = time.time() - 3600
    os.utime(target, (past, past))
    assert mgr.ensure_checkpoint(str(project), "first") is True
    before = os.stat(target)

    target.write_bytes(b"bbbb")
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(target)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)

    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(project), "second") is True
    checkpoints = mgr.list_checkpoints(str(project))
    assert len(checkpoints) == 2
    assert _checkpointed_bytes(project, checkpoints[0]["hash"], "f0.txt") == "bbbb"


def test_default_reset_drops_the_stat_cache(project, monkeypatch):
    mgr = CheckpointManager(enabled=True, max_snapshots=50)
    assert mgr.ensure_checkpoint(str(project), "first") is True
    mgr.new_turn()
    (project / "f0.txt").write_text("changed\n")

    seen = _spy_on_staging(monkeypatch, project)
    assert mgr.ensure_checkpoint(str(project), "second") is True
    # Every entry is "stat unknown" (zero mtime), so add -A re-hashes them all.
    assert len(seen) == 5
    assert not any(seen.values()), seen


def test_take_stages_from_an_index_that_still_knows_unchanged_files(mgr, project, monkeypatch):
    assert mgr.ensure_checkpoint(str(project), "first") is True
    mgr.new_turn()
    (project / "f0.txt").write_text("changed\n")

    seen = _spy_on_staging(monkeypatch, project)
    assert mgr.ensure_checkpoint(str(project), "second") is True

    unchanged = {p: m for p, m in seen.items() if p != "f0.txt"}
    assert len(unchanged) == 4
    # A zero mtime is git's "stat unknown": add -A would have to hash the file.
    assert all(unchanged.values()), unchanged


def test_diff_resets_the_index_without_dropping_the_stat_cache(mgr, project):
    assert mgr.ensure_checkpoint(str(project), "first") is True
    (project / "f0.txt").write_text("changed\n")
    commit = mgr.list_checkpoints(str(project))[0]["hash"]

    result = mgr.diff(str(project), commit)
    assert result["success"] is True
    assert "f0.txt" in result["diff"]

    mtimes = _index_mtimes(project)
    assert set(mtimes) == {f"f{i}.txt" for i in range(5)}
    assert all(m for p, m in mtimes.items() if p != "f0.txt"), mtimes


def test_unreadable_index_still_resets_and_checkpoints(mgr, project):
    assert mgr.ensure_checkpoint(str(project), "first") is True
    store = _store_path(get_hermes_home() / "checkpoints")
    _index_path(store, _project_hash(str(project))).write_bytes(b"not an index")
    mgr.new_turn()
    (project / "f1.txt").write_text("changed\n")

    assert mgr.ensure_checkpoint(str(project), "after corruption") is True
    assert len(mgr.list_checkpoints(str(project))) == 2
