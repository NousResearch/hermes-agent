"""Regression tests for quick-snapshot pruning with oversized databases (#167478)."""

import json
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import backup as backup_mod
from hermes_cli.backup import create_quick_snapshot, list_quick_snapshots
from tests.hermes_cli.test_backup import _advance_backup_clock


@pytest.fixture
def hermes_home(tmp_path: Path) -> Path:
    """Isolated HERMES_HOME with a small config.yaml and a real state.db (> 1 KiB)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  provider: openrouter\n", encoding="utf-8")
    conn = sqlite3.connect(str(home / "state.db"))
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, data TEXT)")
    conn.execute("INSERT INTO sessions VALUES ('s1', ?)", ("x" * 2048,))
    conn.commit()
    conn.close()
    assert (home / "state.db").stat().st_size > 1024
    return home


def _snapshot_dir_names(home: Path) -> list[str]:
    root = home / "state-snapshots"
    if not root.exists():
        return []
    return sorted(
        d.name for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".") and not d.name.endswith(".partial")
    )


def test_persistently_oversized_db_prunes_to_keep_limit(hermes_home: Path) -> None:
    """When state.db is persistently oversized and no older snapshot holds it,
    repeated quick snapshots with keep=1 must prune older incomplete snapshots
    so state-snapshots/ stays at 1 instead of growing without bound."""
    for i in range(4):
        if i:
            _advance_backup_clock()
        snap_id = create_quick_snapshot(
            label="pre-update", hermes_home=hermes_home, keep=1, max_file_size=1024,
        )
        assert snap_id is not None
        snaps = list_quick_snapshots(limit=100, hermes_home=hermes_home)
        assert [s["id"] for s in snaps] == [snap_id], (
            f"Run {i + 1}: expected exactly 1 snapshot ([{snap_id}]), got {[s['id'] for s in snaps]}"
        )
        assert "state.db" in snaps[0].get("oversized_skipped", [])
        assert "state.db" not in snaps[0].get("files", {})


def test_older_recovery_snapshot_preserved_while_redundant_oversized_pruned(hermes_home: Path) -> None:
    """An older snapshot holding state.db must survive when newer snapshots skip
    state.db for size, while redundant intermediate incomplete snapshots are pruned
    so state-snapshots/ stays bounded instead of growing on every update."""
    recovery_id = create_quick_snapshot(label="complete", hermes_home=hermes_home)
    assert recovery_id is not None
    assert (hermes_home / "state-snapshots" / recovery_id / "state.db").exists()

    latest_id = None
    for _ in range(3):
        _advance_backup_clock()
        latest_id = create_quick_snapshot(
            label="pre-update", hermes_home=hermes_home, keep=1, max_file_size=1024,
        )
        assert latest_id is not None
        snap_ids = {s["id"] for s in list_quick_snapshots(limit=100, hermes_home=hermes_home)}
        assert snap_ids == {recovery_id, latest_id}


def test_failed_db_copy_still_skips_pruning(hermes_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed DB capture (failed_dbs) keeps full prune-skip protection."""
    from tests.fixtures.storage_holder import store_copy_seam

    first_id = create_quick_snapshot(label="complete", hermes_home=hermes_home)
    assert first_id is not None
    _advance_backup_clock()

    for copy_target in ((backup_mod, "_safe_copy_db"), store_copy_seam()):
        monkeypatch.setattr(*copy_target, lambda *_args, **_kwargs: False)

    second_id = create_quick_snapshot(label="failed", hermes_home=hermes_home, keep=1)
    assert second_id is not None
    snap_ids = {s["id"] for s in list_quick_snapshots(limit=100, hermes_home=hermes_home)}
    assert snap_ids == {first_id, second_id}


def test_single_oversized_snapshot_with_keep_one_is_noop(hermes_home: Path) -> None:
    """A single oversized snapshot with keep=1 completes cleanly without pruning itself."""
    snap_id = create_quick_snapshot(
        label="pre-update", hermes_home=hermes_home, keep=1, max_file_size=1024,
    )
    assert snap_id is not None
    snaps = list_quick_snapshots(limit=100, hermes_home=hermes_home)
    assert len(snaps) == 1
    assert snaps[0]["id"] == snap_id
    assert "config.yaml" in snaps[0]["files"]
    assert "state.db" in snaps[0]["oversized_skipped"]


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_unreadable_manifest_preserved_fail_safe_when_db_oversized(
    hermes_home: Path, damage: str,
) -> None:
    """An older snapshot with a corrupt or missing manifest.json is preserved fail-safe
    when the new snapshot skips a DB for size."""
    older_id = create_quick_snapshot(
        label="pre-update", hermes_home=hermes_home, keep=1, max_file_size=1024,
    )
    assert older_id is not None
    manifest_path = hermes_home / "state-snapshots" / older_id / "manifest.json"
    if damage == "corrupt":
        manifest_path.write_text("{not valid json", encoding="utf-8")
    else:
        manifest_path.unlink()

    _advance_backup_clock()
    newer_id = create_quick_snapshot(
        label="pre-update", hermes_home=hermes_home, keep=1, max_file_size=1024,
    )
    assert newer_id is not None
    assert set(_snapshot_dir_names(hermes_home)) == {older_id, newer_id}


def test_complete_snapshot_inside_keep_window_allows_pruning_older_complete(hermes_home: Path) -> None:
    """When a kept snapshot inside the keep window already holds the oversized DB,
    even older snapshots beyond keep can be pruned safely."""
    oldest_id = create_quick_snapshot(label="complete-1", hermes_home=hermes_home)
    _advance_backup_clock()
    kept_complete_id = create_quick_snapshot(label="complete-2", hermes_home=hermes_home)
    _advance_backup_clock()
    newest_id = create_quick_snapshot(
        label="pre-update", hermes_home=hermes_home, keep=2, max_file_size=1024,
    )
    assert oldest_id and kept_complete_id and newest_id
    snap_ids = {s["id"] for s in list_quick_snapshots(limit=100, hermes_home=hermes_home)}
    assert snap_ids == {kept_complete_id, newest_id}
    # Confirm kept_complete_id still lists state.db in its manifest.
    meta = json.loads((hermes_home / "state-snapshots" / kept_complete_id / "manifest.json").read_text())
    assert "state.db" in meta["files"]
