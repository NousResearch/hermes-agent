"""Kanban worker logs are durable and may quote secrets: never world-readable (#63594)."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def log_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # The folder's mode is left alone on managed installs and in containers: do not inherit the test host's.
    monkeypatch.setattr("hermes_constants.get_managed_system", lambda *a, **k: None)
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: False)
    return kb.worker_log_path("t_mode")


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_new_worker_log_is_not_world_readable(log_path):
    old = os.umask(0o002)
    try:
        with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
            f.write(b"x")
    finally:
        os.umask(old)
    assert _mode(log_path) & 0o007 == 0
    assert _mode(log_path) & 0o600 == 0o600


def test_existing_world_readable_log_and_its_backup_are_tightened(log_path, monkeypatch):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(b"old secret output\n" * 10)
    log_path.chmod(0o664)
    monkeypatch.setattr("hermes_cli.kanban_worker_log.worker_log_rotation_config", lambda: (16, 1))

    with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
        f.write(b"x")

    backup = log_path.with_suffix(".log.1")
    assert _mode(backup) == 0o660  # group bits kept for shared-group homes
    assert _mode(log_path) & 0o007 == 0


def _make_shared_folder(folder: Path, mode: int = 0o2775) -> None:
    folder.mkdir(parents=True)
    # The temp folder may pass on a group this account is not in (macOS); chmod would then drop setgid.
    os.chown(folder, -1, os.getegid())
    folder.chmod(mode)


def test_the_log_folder_loses_world_access_and_keeps_group_access(log_path):
    """A finished card's 0644 log is never reopened, so the folder has to close it off."""
    _make_shared_folder(log_path.parent)
    finished = log_path.with_name("t_finished.log")
    finished.write_bytes(b"old output\n")
    finished.chmod(0o644)

    with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
        f.write(b"x")

    assert _mode(log_path.parent) == 0o2770
    assert finished.read_bytes() == b"old output\n"


def test_a_folder_of_a_group_the_account_is_not_in_keeps_setgid(log_path, tmp_path, monkeypatch):
    """Without setgid new logs get the writer's own group, and the shared group cannot read them."""
    _make_shared_folder(log_path.parent)
    finished = log_path.with_name("t_finished.log")
    rotated = log_path.with_name("t_finished.log.2")
    linked = tmp_path / "elsewhere.log"
    for old in (finished, rotated, linked):
        old.write_bytes(b"old output\n")
        old.chmod(0o644)
    log_path.with_name("t_linked.log").symlink_to(linked)
    kept = log_path.with_name("kept.logs")
    kept.mkdir()
    kept.chmod(0o755)
    shared, real_chmod = log_path.parent.stat().st_gid, os.chmod

    def chmod_outside_the_group(path, mode, **kwargs):
        real_chmod(path, mode & ~stat.S_ISGID, **kwargs)  # what the kernel does, without an error

    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(os, "getegid", lambda: shared + 1)
    monkeypatch.setattr(os, "getgroups", lambda: [shared + 1])
    monkeypatch.setattr(os, "chmod", chmod_outside_the_group)

    with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
        f.write(b"x")

    assert _mode(log_path.parent) == 0o2775
    assert (_mode(finished), _mode(rotated), _mode(log_path) & 0o007) == (0o640, 0o640, 0)
    assert (_mode(linked), _mode(kept)) == (0o644, 0o755)


@pytest.mark.parametrize("mode", [0o2775, 0o775])
def test_an_account_that_cannot_close_the_folder_closes_its_own_logs(log_path, monkeypatch, mode):
    """Only its owner can close the folder. Each other account of a shared home can still close what it wrote."""
    _make_shared_folder(log_path.parent, mode)
    own, others = log_path.with_name("t_own.log"), log_path.with_name("t_others.log")
    for old in (own, others):
        old.write_bytes(b"old output\n")
        old.chmod(0o644)
    real_chmod = os.chmod

    def chmod_of_another_account(path, new_mode, **kwargs):
        if Path(path) in (log_path.parent, others):
            raise PermissionError(errno.EPERM, "Operation not permitted")
        real_chmod(path, new_mode, **kwargs)

    monkeypatch.setattr(os, "chmod", chmod_of_another_account)

    with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
        f.write(b"x")

    assert (_mode(log_path.parent), _mode(own), _mode(others)) == (mode, 0o640, 0o644)


def test_a_linked_log_the_account_cannot_reach_does_not_stop_the_worker(log_path, tmp_path, monkeypatch):
    """The folder stays open here, so the logs in it are looked at one by one."""
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: True)
    _make_shared_folder(log_path.parent)
    log_path.with_name("t_linked.log").symlink_to(tmp_path / "private" / "t_linked.log")
    real_is_file = Path.is_file

    def is_file_before_python_314(path, **kwargs):
        if path.name == "t_linked.log":
            raise PermissionError(errno.EACCES, "Permission denied")
        return real_is_file(path, **kwargs)

    monkeypatch.setattr(Path, "is_file", is_file_before_python_314)

    with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
        f.write(b"x")

    assert log_path.read_bytes() == b"x"


@pytest.mark.parametrize("uid, before, after", [
    (1000, 0o755, 0o750),  # nothing to lose without setgid
    (0, 0o2775, 0o2770),  # root's chmod keeps it
])
def test_a_folder_of_another_group_is_closed_when_chmod_keeps_its_group(log_path, monkeypatch, uid, before, after):
    _make_shared_folder(log_path.parent, before)
    shared = log_path.parent.stat().st_gid
    monkeypatch.setattr(os, "geteuid", lambda: uid)
    monkeypatch.setattr(os, "getegid", lambda: shared + 1)
    monkeypatch.setattr(os, "getgroups", lambda: [shared + 1])

    with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
        f.write(b"x")

    assert _mode(log_path.parent) == after


def test_a_linked_log_folder_keeps_the_mode_its_owner_chose(log_path, tmp_path):
    target = tmp_path / "shared-logs"
    target.mkdir()
    target.chmod(0o755)
    log_path.parent.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.symlink_to(target)

    with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
        f.write(b"x")

    assert _mode(target) == 0o755
    assert _mode(target / "t_mode.log") & 0o007 == 0
