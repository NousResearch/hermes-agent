"""``utils.rmtree_readonly`` removes trees that ``shutil.rmtree`` refuses.

Git marks loose object files read-only on Windows (``WinError 5``), and package
installs arrive as read-only trees on POSIX, so every cleanup path that deletes a
clone needs the retry.  Regression coverage for #117170, #117176, #117179, #117184
and sharing-violation backoff (#146288).
"""

from __future__ import annotations

import shutil as real_shutil
import stat
from pathlib import Path

import pytest

import utils.files
from utils import rmtree_readonly


def _read_only_object_dir(root: Path) -> Path:
    """A clone-shaped tree whose loose object and its directory are read-only."""
    obj_dir = root / ".git" / "objects" / "4b"
    obj_dir.mkdir(parents=True)
    obj = obj_dir / "825dc642cb6eb9a060e54bf8d69288fbee4904"
    obj.write_text("blob", encoding="utf-8")
    obj.chmod(0o444)
    obj_dir.chmod(0o555)  # POSIX unlink needs a writable parent
    return obj_dir


def test_checkpoint_clear_all_removes_tree_with_read_only_object(tmp_path):
    """Driven through a production call site (#117170): ``checkpoint_maintenance.clear_all`` must
    reach ``rmtree_readonly`` — a bare ``shutil.rmtree`` there reports ``deleted=False``."""
    from agent.checkpoints.maintenance import clear_all

    root = tmp_path / "checkpoints"
    obj_dir = _read_only_object_dir(root)
    assert not (obj_dir / "825dc642cb6eb9a060e54bf8d69288fbee4904").stat().st_mode & stat.S_IWUSR

    out = clear_all(root)

    assert out["deleted"] is True
    assert not root.exists()


@pytest.mark.platforms("windows")
def test_removes_read_only_file_in_writable_directory(tmp_path):
    """The Git-for-Windows shape: the file is read-only, its directory is writable."""
    root = tmp_path / "plugins" / "demo"
    obj_dir = root / ".git" / "objects" / "4b"
    obj_dir.mkdir(parents=True)
    (obj_dir / "825dc642cb6eb9a060e54bf8d69288fbee4904").write_text("blob", encoding="utf-8")
    (obj_dir / "825dc642cb6eb9a060e54bf8d69288fbee4904").chmod(stat.S_IREAD)

    rmtree_readonly(root)

    assert not root.exists()


def test_non_permission_failures_propagate(tmp_path, monkeypatch):
    """Only ``PermissionError`` / Windows lock codes are retried — everything else keeps rmtree semantics."""
    attempts: list = []

    def _fake(path, **kwargs):
        attempts.append(path)
        raise OSError(39, "Directory not empty", str(path))

    monkeypatch.setattr(utils.files.shutil, "rmtree", _fake)

    with pytest.raises(OSError) as excinfo:
        rmtree_readonly(tmp_path)

    assert excinfo.value.errno == 39
    assert len(attempts) == 1  # no second attempt for a non-permission failure


def test_sharing_violation_retries_then_succeeds(tmp_path, monkeypatch):
    """A transient WinError 32 (child cwd / scanner) clears after a short backoff (#146288)."""
    attempts: list[int] = []
    target = tmp_path / "held"
    target.mkdir()
    (target / "marker").write_text("x", encoding="utf-8")
    real_rmtree = real_shutil.rmtree

    def _fake(path, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            err = PermissionError(
                13, "The process cannot access the file because it is being used by another process")
            err.winerror = 32
            err.filename = str(path)
            raise err
        real_rmtree(path)

    monkeypatch.setattr(utils.files.shutil, "rmtree", _fake)
    monkeypatch.setattr(utils.files.time, "sleep", lambda _s: None)

    rmtree_readonly(target)

    assert len(attempts) == 3
    assert not target.exists()


def test_sharing_violation_exhausted_propagates(tmp_path, monkeypatch):
    """After the lock-retry budget, a still-held tree raises (unless ignore_errors)."""
    attempts: list[int] = []

    def _fake(path, **kwargs):
        attempts.append(1)
        err = PermissionError(13, "sharing violation")
        err.winerror = 32
        err.filename = str(path)
        raise err

    monkeypatch.setattr(utils.files.shutil, "rmtree", _fake)
    monkeypatch.setattr(utils.files.time, "sleep", lambda _s: None)

    with pytest.raises(PermissionError) as excinfo:
        rmtree_readonly(tmp_path)

    assert getattr(excinfo.value, "winerror", None) == 32
    assert len(attempts) == utils.files._RMTREE_LOCK_RETRY_ATTEMPTS

    attempts.clear()
    rmtree_readonly(tmp_path, ignore_errors=True)
    assert len(attempts) == utils.files._RMTREE_LOCK_RETRY_ATTEMPTS
