"""Kanban worker logs are durable and may quote secrets: never world-readable (#63594)."""

from __future__ import annotations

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


def test_the_log_folder_loses_world_access_and_keeps_group_access(log_path):
    """A finished card's 0644 log is never reopened, so the folder has to close it off."""
    log_path.parent.mkdir(parents=True)
    log_path.parent.chmod(0o2775)
    finished = log_path.with_name("t_finished.log")
    finished.write_bytes(b"old output\n")
    finished.chmod(0o644)

    with kbd._open_worker_log(SimpleNamespace(id="t_mode"), None) as f:
        f.write(b"x")

    assert _mode(log_path.parent) == 0o2770
    assert finished.read_bytes() == b"old output\n"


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
