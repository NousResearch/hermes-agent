"""Missing checkpoint refs must not stall the size-cap round or hide prune diagnostics.

Two cases are covered:
- A project ledger whose ref is already absent is reported in ``skipped_details``
  while ``enforce_size`` continues trimming live refs.
- A ref that disappears between ``for-each-ref`` and ``rev-list`` (e.g. via an
  out-of-band delete) is skipped and recorded once across multi-round size-cap
  loops instead of raising ``PruneError`` and aborting the round.
"""
from __future__ import annotations

import os

import pytest

import agent.checkpoints.manager as checkpoints
from agent.checkpoints import maintenance as checkpoint_maintenance


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Two live projects; the large history lives in the project whose ref Git reads *second*.

    Ordering matters: the cap round must reach the doomed ref before it converges, so the
    project it can trim has to come after it in ref order.
    """
    base = tmp_path / "checkpoints"
    monkeypatch.setattr(checkpoints, "_resolve_checkpoint_base", lambda: base)
    paths = []
    for name in ("project-a", "project-b"):
        path = tmp_path / name
        path.mkdir()
        paths.append(path)
    first, second = sorted(paths, key=lambda p: checkpoints._project_hash(str(p)))
    manager = checkpoints.CheckpointManager(enabled=True, max_total_size_mb=0)
    for index in range(2):
        (first / "f.txt").write_text(str(index), encoding="utf-8")
        manager.new_turn()
        assert manager.ensure_checkpoint(str(first), f"f-{index}")
    blob = second / "old.bin"
    blob.write_bytes(os.urandom(1_300_000))
    assert manager.ensure_checkpoint(str(second), "large-oldest")
    blob.unlink()
    for index in range(3):
        (second / "small.txt").write_text(str(index), encoding="utf-8")
        manager.new_turn()
        assert manager.ensure_checkpoint(str(second), f"small-{index}")
    return base, (first, second), manager


def _drop_ref(base, project) -> str:
    store_dir = checkpoints._store_path(base)
    ref = checkpoints._ref_name(checkpoints._project_hash(str(project)))
    ok, _, err = checkpoints._run_git(["update-ref", "-d", ref], store_dir, str(base))
    assert ok, err
    return ref


def test_ledger_without_a_ref_is_skipped_and_named_while_the_cap_round_still_runs(store):
    base, (first, second), manager = store
    store_dir = checkpoints._store_path(base)
    ref = _drop_ref(base, first)
    ledger = checkpoints._project_meta_path(store_dir, checkpoints._project_hash(str(first)))
    assert ledger.is_file() and first.exists()

    result = checkpoint_maintenance.prune_checkpoints(
        retention_days=0, delete_orphans=False, checkpoint_base=base, max_total_size_mb=1,
    )

    assert result["errors"] == 0, result
    assert checkpoints._dir_size_bytes(store_dir) <= 1024 * 1024
    assert [row["reason"] for row in manager.list_checkpoints(str(second))] == ["small-2", "small-1", "small-0"]
    assert result["skipped"] == 1
    detail = "\n".join(result["skipped_details"])
    assert checkpoints._project_hash(str(first)) in detail and str(first) in detail
    assert ledger.is_file() and first.exists()
    assert checkpoints._ref_name(checkpoints._project_hash(str(first))) == ref


def test_a_ref_that_vanishes_mid_round_is_skipped_instead_of_aborting_it(store, monkeypatch):
    base, (first, second), _manager = store
    store_dir = checkpoints._store_path(base)
    doomed = _drop_ref(base, first)
    original = checkpoint_maintenance._run_git
    listings = []

    def vanish_after_listing(args, *rest, **kwargs):
        if args[0] == "for-each-ref":
            ok, out, err = original(args, *rest, **kwargs)
            listings.append(True)
            lines = [line for line in out.splitlines() if line.strip()]
            if len(listings) <= 2:
                lines = sorted(lines + [doomed])
            return ok, "\n".join(lines), err
        if args[0] == "rev-list" and args[-1] == doomed:
            return False, "", f"fatal: bad revision '{doomed}'"
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(checkpoint_maintenance, "_run_git", vanish_after_listing)
    result = checkpoint_maintenance.prune_checkpoints(
        retention_days=0, delete_orphans=False, checkpoint_base=base, max_total_size_mb=1,
    )

    assert result["errors"] == 0, result
    assert checkpoints._dir_size_bytes(store_dir) <= 1024 * 1024
    assert any(doomed in line for line in result["skipped_details"]), result
    assert result["skipped"] == 1
    ledger = checkpoints._project_meta_path(store_dir, checkpoints._project_hash(str(first)))
    assert ledger.is_file() and first.exists()
    assert second.exists()


def test_a_vanished_ref_is_recorded_once_across_multiple_size_cap_rounds(store, monkeypatch):
    """``enforce_size`` reuses its ref list across up to 20 rounds; a vanished ref
    must only appear once in ``skipped`` / ``skipped_details``."""
    base, (first, second), manager = store
    store_dir = checkpoints._store_path(base)
    # Add a second large snapshot so enforce_size needs multiple rounds to converge.
    blob2 = second / "old2.bin"
    blob2.write_bytes(os.urandom(1_300_000))
    manager.new_turn()
    assert manager.ensure_checkpoint(str(second), "large-second")
    blob2.unlink()
    (second / "final.txt").write_text("tail", encoding="utf-8")
    manager.new_turn()
    assert manager.ensure_checkpoint(str(second), "final-small")

    doomed = _drop_ref(base, first)
    original = checkpoint_maintenance._run_git
    listings = []
    rev_list_hits = 0

    def vanish_after_listing(args, *rest, **kwargs):
        nonlocal rev_list_hits
        if args[0] == "for-each-ref":
            ok, out, err = original(args, *rest, **kwargs)
            listings.append(True)
            lines = [line for line in out.splitlines() if line.strip()]
            if len(listings) <= 2:
                lines = sorted(lines + [doomed])
            return ok, "\n".join(lines), err
        if args[0] == "rev-list" and args[-1] == doomed:
            rev_list_hits += 1
            return False, "", f"fatal: bad revision '{doomed}'"
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(checkpoint_maintenance, "_run_git", vanish_after_listing)
    result = checkpoint_maintenance.prune_checkpoints(
        retention_days=0, delete_orphans=False, checkpoint_base=base, max_total_size_mb=1,
    )

    assert result["errors"] == 0, result
    assert rev_list_hits >= 2
    assert checkpoints._dir_size_bytes(store_dir) <= 1024 * 1024
    assert result["skipped"] == 1
    assert sum(1 for line in result["skipped_details"] if doomed in line) == 1


def test_a_ref_that_still_exists_but_cannot_be_read_still_reports_an_error(store, monkeypatch):
    """The skip narrowly covers a *gone* ref: a real Git failure must not be swallowed."""
    base, _projects, _manager = store
    original = checkpoint_maintenance._run_git
    injected = []

    def fail_one_live_read(args, *rest, **kwargs):
        if args[0] == "rev-list" and not injected:
            injected.append(args[-1])
            return False, "", "injected Git failure"
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(checkpoint_maintenance, "_run_git", fail_one_live_read)
    result = checkpoint_maintenance.prune_checkpoints(
        retention_days=0, delete_orphans=False, checkpoint_base=base, max_total_size_mb=1,
    )

    assert result["errors"] == 1
    assert "injected Git failure" in "\n".join(result["error_details"])
    assert result["skipped"] == 0


def test_the_size_cap_shortfall_names_the_cap_and_the_floor(store):
    """``Errors: 1`` must say why: over the cap with every project at its last snapshot."""
    base, (_first, second), manager = store
    result = checkpoint_maintenance.prune_checkpoints(
        retention_days=0, delete_orphans=False, checkpoint_base=base, max_total_size_mb=1,
    )
    assert result["errors"] == 0, result

    (second / "huge.bin").write_bytes(os.urandom(2_500_000))
    manager.new_turn()
    assert manager.ensure_checkpoint(str(second), "huge")

    result = checkpoint_maintenance.prune_checkpoints(
        retention_days=0, delete_orphans=False, checkpoint_base=base, max_total_size_mb=1,
    )
    assert result["errors"] == 1
    detail = "\n".join(result["error_details"])
    assert "size cap" in detail and "1 MB cap" in detail and "minimum history retained" in detail
