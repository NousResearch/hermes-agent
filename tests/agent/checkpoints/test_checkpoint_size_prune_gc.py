"""The size prune's gc count: one gc once the freed estimate fits, not one per drop (#175156)."""
from __future__ import annotations

import os

import agent.checkpoints.manager as checkpoints
from agent.checkpoints import maintenance as checkpoint_maintenance
from hermes_constants import get_hermes_home


def _many_small_snapshots(tmp_path, projects=3, snapshots=5):
    """Every snapshot holds its own incompressible blob, so each drop frees a little (#175156)."""
    manager = checkpoints.CheckpointManager(enabled=True, max_total_size_mb=0)
    dirs = []
    for p in range(projects):
        project = tmp_path / f"many-{p}"
        project.mkdir()
        for s in range(snapshots):
            (project / "blob.bin").write_bytes(os.urandom(150_000))
            manager.new_turn()
            assert manager.ensure_checkpoint(str(project), f"s{s}")
        dirs.append(project)
    return get_hermes_home() / "checkpoints", dirs, manager


def _count_gc(monkeypatch):
    calls = []
    original = checkpoint_maintenance._run_git

    def wrapped(args, *rest, **kwargs):
        if args[0] == "gc":
            calls.append(args)
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(checkpoint_maintenance, "_run_git", wrapped)
    return calls


def test_size_prune_of_many_small_snapshots_runs_a_bounded_number_of_gc(tmp_path, monkeypatch):
    """A gc after every drop ran one full gc per snapshot; the reporter's store took hours and
    held up every profile's cron deliveries (#175156). Dropping by the freed estimate needs one
    gc to start and one once the estimate fits, here against nine drops."""
    base, dirs, manager = _many_small_snapshots(tmp_path)
    store = checkpoints._store_path(base)
    assert checkpoints._dir_size_bytes(store) > 2 * 1024 * 1024
    gc_calls = _count_gc(monkeypatch)
    result = checkpoint_maintenance.prune_checkpoints(retention_days=0, checkpoint_base=base, max_total_size_mb=1)
    assert result["errors"] == 0
    assert checkpoints._dir_size_bytes(store) <= 1024 * 1024
    assert len(gc_calls) <= 3
    # Round-robin as before: every project keeps its newest snapshots, none is flattened first.
    kept = [len(manager.list_checkpoints(str(project))) for project in dirs]
    assert max(kept) - min(kept) <= 1
    assert all(manager.list_checkpoints(str(project))[0]["reason"] == "s4" for project in dirs)


def test_size_prune_does_not_count_a_file_the_kept_snapshots_share(tmp_path, monkeypatch):
    """A large file unchanged across snapshots is freed by no drop. Counted as freed, every drop
    looked like enough and ran its own gc, as before the fix. Here the cap cannot be met: the
    prune drops to the newest snapshot and runs one gc at the start and one at the end."""
    manager = checkpoints.CheckpointManager(enabled=True, max_total_size_mb=0)
    dirs = []
    for p in range(3):
        project = tmp_path / f"shared-{p}"
        project.mkdir()
        (project / "shared.bin").write_bytes(os.urandom(400_000))
        for s in range(5):
            (project / "small.txt").write_text(f"{p}-{s}", encoding="utf-8")
            manager.new_turn()
            assert manager.ensure_checkpoint(str(project), f"s{s}")
        dirs.append(project)
    base = get_hermes_home() / "checkpoints"
    gc_calls = _count_gc(monkeypatch)
    result = checkpoint_maintenance.prune_checkpoints(retention_days=0, checkpoint_base=base, max_total_size_mb=1)
    assert result["errors"] == 1  # over the cap with one snapshot each: reported, not hidden
    assert len(gc_calls) <= 2
    assert all([row["reason"] for row in manager.list_checkpoints(str(project))] == ["s4"] for project in dirs)


def test_size_prune_stops_when_the_estimate_cannot_be_read(tmp_path, monkeypatch):
    """The estimate is a Git step like the rest: if it fails, the prune stops before a drop."""
    base, dirs, manager = _many_small_snapshots(tmp_path)
    original = checkpoint_maintenance._run_git

    def fail_cat_file(args, *rest, **kwargs):
        if args[0] == "cat-file":
            return False, "", "injected Git failure"
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(checkpoint_maintenance, "_run_git", fail_cat_file)
    result = checkpoint_maintenance.prune_checkpoints(retention_days=0, checkpoint_base=base, max_total_size_mb=1)
    assert result["errors"] > 0
    assert all(len(manager.list_checkpoints(str(project))) == 5 for project in dirs)
