"""Regression tests for ``hermes_cli.fs_utils.rmtree_force``.

Windows refuses to delete a tree carrying ``FILE_ATTRIBUTE_READONLY``: a
read-only *file* cannot be unlinked, and a read-only *directory* fails
``rmdir`` with ``[WinError 5] Access is denied`` naming the directory itself.
That second shape is what broke ``state-snapshots`` pruning — the removal never
happened and only a warning was logged, so snapshots leaked until the disk
filled. ``rmtree_force`` must clear the attribute and retry rather than surface
the error, and it must stay quiet when the path is already gone.
"""

from __future__ import annotations

import os
import shutil
import stat
import threading
from pathlib import Path

import pytest

from hermes_cli.fs_utils import _retry_with_writable, rmtree_force

IS_WINDOWS = os.name == "nt"


def _make_readonly(path: Path, *, directory: bool = False) -> None:
    """Mark ``path`` read-only the way the real snapshots were marked.

    On Windows ``os.chmod`` only toggles ``FILE_ATTRIBUTE_READONLY`` (the bit
    that makes ``rmdir`` fail with WinError 5); on POSIX use a mode a non-root
    user cannot delete from.
    """
    if IS_WINDOWS:
        os.chmod(path, stat.S_IREAD)
    else:
        os.chmod(path, 0o500 if directory else 0o400)


def test_rmtree_force_removes_readonly_file(tmp_path: Path) -> None:
    """A read-only file (git object storage) must not survive the removal."""
    target = tmp_path / "tree"
    target.mkdir()
    leaf = target / "readonly.txt"
    leaf.write_text("payload", encoding="utf-8")
    _make_readonly(leaf)

    if IS_WINDOWS:
        with pytest.raises(PermissionError):
            shutil.rmtree(target)

    rmtree_force(target)

    assert not target.exists()
    assert tmp_path.exists()  # only the target goes away


def test_rmtree_force_removes_readonly_directory_itself(tmp_path: Path) -> None:
    """The exact WinError 5 regression: the directory's own attribute is set.

    ``shutil.rmtree`` reports the failure against the directory path, not a file
    inside it, which is why retrying without clearing the attribute never helped.
    """
    target = tmp_path / "20261211-094411-pre-update"
    target.mkdir()

    if IS_WINDOWS:
        _make_readonly(target, directory=True)
        with pytest.raises(PermissionError) as excinfo:
            shutil.rmtree(target)
        message = str(excinfo.value)
        assert "WinError 5" in message
        # The failure names the directory itself (Windows escapes the separators,
        # so match on the last component rather than the full path).
        assert target.name in message

    rmtree_force(target)

    assert not target.exists()


def test_rmtree_force_removes_tree_with_nested_readonly_entries(tmp_path: Path) -> None:
    """Snapshot-shaped tree: read-only files and read-only subdirectories."""
    root = tmp_path / "state-snapshots" / "20261211-135613-pre-update"
    nested = root / "profiles" / "default"
    nested.mkdir(parents=True)
    (root / "state.db").write_text("db", encoding="utf-8")
    (nested / "memories.md").write_text("notes", encoding="utf-8")

    _make_readonly(root / "state.db")
    _make_readonly(nested / "memories.md")
    _make_readonly(nested, directory=True)

    if IS_WINDOWS:
        _make_readonly(root, directory=True)
        with pytest.raises(PermissionError):
            shutil.rmtree(root)

    rmtree_force(root)

    assert not root.exists()
    assert (tmp_path / "state-snapshots").exists()


def test_rmtree_force_is_a_noop_when_path_is_already_gone(tmp_path: Path) -> None:
    """Callers prune on a schedule; a vanished directory is success, not an error."""
    missing = tmp_path / "already-gone"

    rmtree_force(missing)

    assert not missing.exists()


@pytest.mark.platforms("posix")
def test_rmtree_force_removes_dangling_symlink(tmp_path: Path) -> None:
    link = tmp_path / "dangling"
    link.symlink_to(tmp_path / "missing-target")

    rmtree_force(link)

    assert not link.exists()
    assert not link.is_symlink()


@pytest.mark.platforms("windows")  # POSIX unlinks open files; no retry window
def test_rmtree_force_rides_out_a_handle_that_closes_mid_flight(tmp_path: Path) -> None:
    """The outer retry loop, not the chmod hook, is what saves a closing handle.

    A checkpointing SQLite ``-wal``/``-shm`` or an AV scan holds the file for a
    moment and ``unlink`` reports ``WinError 32``; clearing the read-only bit
    cannot help, so only a later attempt succeeds.
    """
    target = tmp_path / "tree"
    target.mkdir()
    leaf = target / "state.db"
    leaf.write_bytes(b"payload")
    handle = open(leaf, "rb")

    timer = threading.Timer(0.8, handle.close)
    timer.start()
    try:
        rmtree_force(target)  # attempts at ~0.0 s, 0.3 s, 0.9 s
    finally:
        timer.cancel()
        if not handle.closed:
            handle.close()

    assert not target.exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", [0o000, 0o400])
def test_rmtree_force_removes_directory_without_owner_search(
    tmp_path: Path, mode: int
) -> None:
    """Restoring only the write bit leaves such a directory impossible to empty."""
    locked = tmp_path / "tree" / "locked"
    locked.mkdir(parents=True)
    (locked / "leaf").write_text("payload", encoding="utf-8")
    os.chmod(locked, mode)

    rmtree_force(tmp_path / "tree")

    assert not (tmp_path / "tree").exists()


@pytest.mark.platforms("posix")
def test_retry_hook_does_not_chmod_symlink_target(tmp_path: Path) -> None:
    target = tmp_path / "outside"
    target.write_text("keep", encoding="utf-8")
    os.chmod(target, 0o400)
    link = tmp_path / "link"
    link.symlink_to(target)

    calls: list[str] = []

    def retry(path: str) -> None:
        calls.append(path)
        raise PermissionError(13, "still denied")

    with pytest.raises(PermissionError):
        _retry_with_writable(retry, str(link), PermissionError(13, "denied"))

    assert stat.S_IMODE(os.stat(target).st_mode) == 0o400
    assert calls == [str(link)]
    assert link.is_symlink()


def test_retry_hook_propagates_non_permission_errors(tmp_path: Path) -> None:
    """Only permission failures are retried; anything else must surface at once."""
    calls: list[str] = []

    def fail(path: str) -> None:  # pragma: no cover - must never be called
        calls.append(path)

    with pytest.raises(FileNotFoundError):
        _retry_with_writable(fail, str(tmp_path), FileNotFoundError(2, "gone"))
    with pytest.raises(FileNotFoundError):
        _retry_with_writable(
            fail, str(tmp_path), (FileNotFoundError, FileNotFoundError(2, "gone"), None)
        )

    assert calls == []
