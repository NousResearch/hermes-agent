"""Regression tests for ``hermes_cli.backup._prune_quick_snapshots``.

The prune used to call ``shutil.rmtree`` directly, so any snapshot carrying a
read-only entry was silently kept (the failure only reached the log as
``Failed to prune snapshot ...: [WinError 5] Access is denied``) while the keep
limit kept rejecting newer snapshots. These tests pin the three behaviours that
fix depends on: the keep-N cut, read-only removal, and reclaiming abandoned
``.partial`` staging dirs without touching a staging dir still being written.
"""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path

import pytest

from hermes_cli import backup
from hermes_cli.backup import _STALE_STAGING_SECONDS, _prune_quick_snapshots

IS_WINDOWS = os.name == "nt"


def _snapshot(root: Path, name: str) -> Path:
    """Create a snapshot directory shaped like a real one (state.db + profile dir)."""
    snap = root / name
    (snap / "profiles" / "default").mkdir(parents=True)
    (snap / "state.db").write_bytes(b"db")
    (snap / "profiles" / "default" / "memories.md").write_text("notes", encoding="utf-8")
    return snap


def _mark_readonly(*paths: Path) -> None:
    for path in paths:
        os.chmod(path, stat.S_IREAD)


def _age(path: Path, seconds: int) -> None:
    stamp = time.time() - seconds
    os.utime(path, (stamp, stamp))


def test_prune_quick_snapshots_keeps_newest_and_deletes_the_rest(tmp_path: Path) -> None:
    root = tmp_path / "state-snapshots"
    names = [f"2026120{d}-120000-pre-update" for d in range(1, 5)]
    for name in names:
        _snapshot(root, name)

    deleted = _prune_quick_snapshots(root, keep=2)

    assert deleted == 2
    assert sorted(p.name for p in root.iterdir()) == names[-2:]


def test_prune_quick_snapshots_removes_readonly_snapshot(tmp_path: Path) -> None:
    """The production failure: the oldest snapshot was read-only and never went away."""
    root = tmp_path / "state-snapshots"
    oldest = _snapshot(root, "20261201-094411-pre-update")
    for name in ("20261202-120000-pre-update", "20261203-120000-pre-update"):
        _snapshot(root, name)
    _mark_readonly(
        oldest / "state.db",
        oldest / "profiles" / "default" / "memories.md",
        oldest / "profiles" / "default",
    )
    if IS_WINDOWS:
        _mark_readonly(oldest)  # read-only directory itself -> [WinError 5]

    deleted = _prune_quick_snapshots(root, keep=2)

    assert deleted == 1
    assert not oldest.exists()
    assert len(list(root.iterdir())) == 2


def test_prune_quick_snapshots_reclaims_only_stale_staging(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "state-snapshots"
    _snapshot(root, "20261211-135613-pre-update")
    stale = root / ".20261209-124507-pre-update.4648.partial"
    fresh = root / ".20261212-000000-pre-update.999.partial"
    for staging in (stale, fresh):
        staging.mkdir()
        (staging / "state.db").write_bytes(b"partial")
    _age(stale, _STALE_STAGING_SECONDS + 60)
    monkeypatch.setattr(backup, "pid_exists_stdlib", lambda pid: False)

    deleted = _prune_quick_snapshots(root, keep=20)

    assert deleted == 0  # staging dirs are housekeeping, not counted as snapshots
    assert not stale.exists()
    assert fresh.exists()  # a snapshot in flight must survive the prune
    assert (root / "20261211-135613-pre-update").exists()


def test_prune_quick_snapshots_keeps_live_staging_directory(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "state-snapshots"
    live = root / f".20261212-000000-pre-update.{os.getpid()}.partial"
    live.mkdir(parents=True)
    (live / "state.db").write_bytes(b"partial")
    _age(live, _STALE_STAGING_SECONDS + 60)
    monkeypatch.setattr(backup, "pid_exists_stdlib", lambda pid: True)

    deleted = _prune_quick_snapshots(root, keep=20)

    assert deleted == 0
    assert live.exists()


def test_prune_quick_snapshots_ignores_malformed_partial_entries(tmp_path: Path) -> None:
    root = tmp_path / "state-snapshots"
    root.mkdir()
    unrelated = root / ".notes.partial"
    malformed = root / ".20261212-pre-update.4648.partial"
    oversized_pid = root / ".20261212-000000-pre-update.999999999999999999999.partial"
    for entry in (unrelated, malformed):
        entry.mkdir()
        (entry / "keep.txt").write_text("keep", encoding="utf-8")
    oversized_pid.mkdir()
    (oversized_pid / "keep.txt").write_text("keep", encoding="utf-8")
    _age(unrelated, _STALE_STAGING_SECONDS + 60)
    _age(malformed, _STALE_STAGING_SECONDS + 60)
    _age(oversized_pid, _STALE_STAGING_SECONDS + 60)

    deleted = _prune_quick_snapshots(root, keep=20)

    assert deleted == 0
    assert unrelated.exists()
    assert malformed.exists()
    assert oversized_pid.exists()


def test_prune_quick_snapshots_ignores_non_snapshot_entries(tmp_path: Path) -> None:
    root = tmp_path / "state-snapshots"
    _snapshot(root, "20261211-135613-pre-update")
    (root / "notes.txt").write_text("keep me", encoding="utf-8")
    hidden = root / ".hidden-dir"
    hidden.mkdir()

    _prune_quick_snapshots(root, keep=0)

    assert (root / "notes.txt").exists()
    assert hidden.exists()
    assert not (root / "20261211-135613-pre-update").exists()


def test_prune_quick_snapshots_warns_but_survives_a_failed_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "state-snapshots"
    stuck = _snapshot(root, "20261201-094411-pre-update")
    _snapshot(root, "20261202-120000-pre-update")

    def refuse(_path: Path) -> None:
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(backup, "rmtree_force", refuse)

    with caplog.at_level("WARNING", logger="hermes_cli.backup"):
        deleted = _prune_quick_snapshots(root, keep=1)

    assert deleted == 0
    assert stuck.exists()  # a locked tree is left alone, not half-deleted
    assert "Failed to prune snapshot 20261201-094411-pre-update" in caplog.text


def test_prune_quick_snapshots_tolerates_a_missing_root(tmp_path: Path) -> None:
    assert _prune_quick_snapshots(tmp_path / "never-created", keep=5) == 0
