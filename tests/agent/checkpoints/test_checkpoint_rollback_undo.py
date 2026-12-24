"""Rollback either refuses before touching the project or leaves an undo that restores it byte-for-byte.

The pre-rollback snapshot is the only copy of edits made since the last checkpoint. A readable
ref tip does not prove that snapshot can be taken or read back: its tree or a blob it names can be
missing from the store, or present with damaged bytes, while ``cat-file``/``for-each-ref`` still
succeed. A refusal names what failed, so the user knows what to fix.
"""

import os
import subprocess
import time
import zlib
from pathlib import Path

import pytest

from agent.checkpoints import manager
from agent.checkpoints.manager import CheckpointManager, _run_git, _store_path

REFUSED = "Could not snapshot the current files first; rollback was not performed"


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


def _loose(work_dir: Path, rev: str) -> Path:
    store = _store_path()
    ok, sha, err = _run_git(["rev-parse", rev], store, str(work_dir))
    assert ok, err
    loose = store / "objects" / sha[:2] / sha[2:]
    assert loose.is_file(), f"{rev} is not a loose object"
    loose.chmod(0o600)
    return loose


def _drop_object(work_dir: Path, rev: str) -> None:
    _loose(work_dir, rev).unlink()


def _damage_object(work_dir: Path, rev: str, data: bytes) -> None:
    """Keep ``rev``'s object file but replace its bytes: it still exists, so ``add -A`` does
    not rewrite it, yet it no longer reads back (a crash before loose objects reach disk)."""
    _loose(work_dir, rev).write_bytes(data)


DAMAGE = [
    pytest.param(b"", id="truncated"),
    pytest.param(b"\x00not zlib at all", id="garbage"),
    # Well-formed, but the content no longer matches the object's name.
    pytest.param(zlib.compress(b"blob 3\x00v9\n"), id="wrong-content"),
]


def _two_checkpoints(mgr, work_dir):
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2\n")
    latest = _checkpoint(mgr, work_dir, "latest")
    return older, latest


def _assert_refused_or_recoverable(mgr, work_dir, before, result):
    if not result["success"]:
        assert _snapshot(work_dir) == before, "a refused rollback must not touch the project"
        assert result["error"].startswith(REFUSED + ": "), result
        assert result["error"][len(REFUSED) + 2:].strip(), "a refusal must say what failed"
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
@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("edited", [True, False], ids=["edited", "unchanged"])
def test_latest_blob_damaged(mgr, work_dir, kwargs, damage, edited):
    # main.py is unchanged since the latest checkpoint, so the undo point reuses its v2 blob, and
    # rollback overwrites main.py with v1: the damaged blob is then the only copy of v2.
    older, latest = _two_checkpoints(mgr, work_dir)
    if edited:
        (work_dir / "README.md").write_bytes(b"# edited, unsaved\n")
    _damage_object(work_dir, f"{latest}:main.py", damage)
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


def _agent_writes(mgr, work_dir):
    """Hermes edits main.py and creates new.py, both recorded in the agent-write ledger, so a safe
    restore checks out one file and deletes the other rather than falling back to a full restore."""
    older = _checkpoint(mgr, work_dir, "older")
    (work_dir / "main.py").write_bytes(b"v2 by hermes\n")
    (work_dir / "new.py").write_bytes(b"created by hermes\n")
    mgr.record_agent_write(str(work_dir / "main.py"))
    mgr.record_agent_write(str(work_dir / "new.py"))
    latest = _checkpoint(mgr, work_dir, "latest")
    plan = mgr._safe_restore_plan(str(work_dir), older)
    assert not plan.get("ledger_empty") and sorted(plan["restore"]) == ["main.py", "new.py"], plan
    return older, latest


BREAKS = [
    pytest.param(lambda d, latest: _drop_object(d, f"{latest}^{{tree}}"), id="tree-missing"),
    pytest.param(lambda d, latest: _damage_object(d, f"{latest}:main.py", b""), id="blob-truncated"),
]


@pytest.mark.parametrize("break_store", BREAKS)
def test_safe_restore_with_ledger_refuses_before_deleting(mgr, work_dir, break_store):
    older, latest = _agent_writes(mgr, work_dir)
    break_store(work_dir, latest)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, safe=True)

    assert not result["success"], result
    _assert_refused_or_recoverable(mgr, work_dir, before, result)


def test_safe_restore_with_ledger_deletes_and_undo_brings_back(mgr, work_dir):
    older, _latest = _agent_writes(mgr, work_dir)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, safe=True)

    assert result["success"], result
    assert sorted(result["restored_files"]) == ["main.py", "new.py"], result
    assert not (work_dir / "new.py").exists()
    _assert_refused_or_recoverable(mgr, work_dir, before, result)


def test_refusal_names_unstageable_path(mgr, work_dir):
    # An empty nested repository makes `git add -A` fail, even for a single-file rollback.
    older, _latest = _two_checkpoints(mgr, work_dir)
    subprocess.run(["git", "init", "-q", str(work_dir / "sub")], check=True)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older, file_path="main.py")

    assert not result["success"], result
    assert "sub" in result["error"][len(REFUSED):], result
    assert _snapshot(work_dir) == before


def test_refusal_names_file_cap(mgr, work_dir, monkeypatch):
    older, _latest = _two_checkpoints(mgr, work_dir)
    monkeypatch.setattr(manager, "_MAX_FILES", 1)
    before = _snapshot(work_dir)

    result = mgr.restore(str(work_dir), older)

    assert not result["success"], result
    assert "more than 1 files" in result["error"], result
    assert _snapshot(work_dir) == before


def test_refusal_names_damaged_object(mgr, work_dir):
    older, latest = _two_checkpoints(mgr, work_dir)
    ok, sha, err = _run_git(["rev-parse", f"{latest}:main.py"], _store_path(), str(work_dir))
    assert ok, err
    _damage_object(work_dir, sha, b"")

    result = mgr.restore(str(work_dir), older)

    assert not result["success"], result
    # git names the object by its loose path (`8c/1384…`) or its full id.
    assert "store is damaged" in result["error"] and sha[2:] in result["error"], result
