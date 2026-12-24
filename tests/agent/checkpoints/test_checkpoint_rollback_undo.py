"""Rollback either refuses before touching the project or leaves an undo that restores it byte-for-byte.

The pre-rollback snapshot is the only copy of edits made since the last checkpoint. A readable
ref tip does not prove that snapshot can be taken or read back: its tree or a blob it names can be
missing from the store while ``cat-file``/``for-each-ref`` still succeed.
"""

import os
import time
from pathlib import Path

import pytest

from agent.checkpoints.manager import CheckpointManager, _run_git, _store_path


@pytest.fixture()
def work_dir(tmp_path):
    d = tmp_path / "project"
    d.mkdir()
    (d / "main.py").write_bytes(b"v1\n")
    (d / "README.md").write_bytes(b"# Project\n")
    return d


@pytest.fixture()
def mgr(work_dir):
    return CheckpointManager(enabled=True, max_snapshots=50)


def _snapshot(work_dir: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(work_dir)): p.read_bytes()
        for p in sorted(work_dir.rglob("*")) if p.is_file()
    }


def _checkpoint(mgr: CheckpointManager, work_dir: Path, reason: str) -> str:
    mgr.new_turn()
    assert mgr.ensure_checkpoint(str(work_dir), reason) is True
    return mgr.list_checkpoints(str(work_dir))[0]["hash"]


def _drop_object(work_dir: Path, rev: str) -> None:
    store = _store_path()
    ok, sha, err = _run_git(["rev-parse", rev], store, str(work_dir))
    assert ok, err
    loose = store / "objects" / sha[:2] / sha[2:]
    assert loose.is_file(), f"{rev} is not a loose object"
    loose.chmod(0o600)
    loose.unlink()


def _two_checkpoints(mgr, work_dir):
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2\n")
    latest = _checkpoint(mgr, work_dir, "latest")
    return older, latest


def _assert_refused_or_recoverable(mgr, work_dir, before, result):
    if not result["success"]:
        assert _snapshot(work_dir) == before, "a refused rollback must not touch the project"
        return
    assert _snapshot(work_dir)["main.py"] == b"v1\n"
    undo = mgr.list_checkpoints(str(work_dir))[0]["hash"]
    back = mgr.restore(str(work_dir), undo)
    assert back["success"], back
    assert _snapshot(work_dir) == before, "the undo point must restore the pre-rollback bytes"


RESTORES = [
    pytest.param({}, id="full"),
    pytest.param({"safe": True}, id="safe"),
    pytest.param({"file_path": "main.py"}, id="file"),
]


@pytest.mark.parametrize("kwargs", RESTORES)
def test_latest_tree_missing_with_unsaved_edits(mgr, work_dir, kwargs):
    older, latest = _two_checkpoints(mgr, work_dir)
    (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    _drop_object(work_dir, f"{latest}^{{tree}}")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
def test_latest_tree_missing_without_edits(mgr, work_dir, kwargs):
    older, latest = _two_checkpoints(mgr, work_dir)
    _drop_object(work_dir, f"{latest}^{{tree}}")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
def test_latest_blob_missing_without_edits(mgr, work_dir, kwargs):
    older, latest = _two_checkpoints(mgr, work_dir)
    _drop_object(work_dir, f"{latest}:main.py")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
@pytest.mark.parametrize("edited", [True, False], ids=["edited", "unchanged"])
def test_healthy_store_still_rolls_back_with_undo(mgr, work_dir, kwargs, edited):
    older, _latest = _two_checkpoints(mgr, work_dir)
    if edited:
        (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    assert result["success"], result
    _assert_refused_or_recoverable(mgr, work_dir, before, result)


@pytest.mark.parametrize("kwargs", RESTORES)
@pytest.mark.parametrize("edited", [True, False], ids=["edited", "unchanged"])
def test_latest_subtree_missing(mgr, work_dir, kwargs, edited):
    (work_dir / "sub").mkdir()
    (work_dir / "sub" / "a.txt").write_bytes(b"a1\n")
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2\n")
    (work_dir / "sub" / "a.txt").write_bytes(b"a2\n")
    for path in work_dir.rglob("*"):
        # Not racily clean: the take trusts the stored subtree instead of re-reading it.
        os.utime(path, (time.time() - 60, time.time() - 60))
    latest = _checkpoint(mgr, work_dir, "latest")
    if edited:
        (work_dir / "main.py").write_bytes(b"v3 unsaved\n")
    _drop_object(work_dir, f"{latest}:sub")
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, **kwargs)

    _assert_refused_or_recoverable(mgr, work_dir, before, result)
