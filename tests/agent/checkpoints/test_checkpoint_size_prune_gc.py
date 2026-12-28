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


def test_size_prune_on_an_old_git_reclaims_after_every_drop(tmp_path, monkeypatch):
    """Git before 2.23 lacks ``--no-object-names``, so it cannot count what a drop frees. The cap
    still holds there: a measured gc after every drop, as before #175156, and the same snapshots."""
    base, dirs, manager = _many_small_snapshots(tmp_path)
    store = checkpoints._store_path(base)
    gc_calls = _count_gc(monkeypatch)
    counted = checkpoint_maintenance._run_git

    def old_git(args, *rest, **kwargs):
        if args == ["--version"]:
            return True, "git version 2.20.1", ""
        if "--no-object-names" in args:
            return False, "", "usage: git rev-list [OPTION] <commit-id>... [ -- paths... ]"
        return counted(args, *rest, **kwargs)

    monkeypatch.setattr(checkpoint_maintenance, "_run_git", old_git)
    result = checkpoint_maintenance.prune_checkpoints(retention_days=0, checkpoint_base=base, max_total_size_mb=1)
    assert result["errors"] == 0
    assert checkpoints._dir_size_bytes(store) <= 1024 * 1024
    kept = [len(manager.list_checkpoints(str(project))) for project in dirs]
    assert max(kept) - min(kept) <= 1
    assert len(gc_calls) == 1 + (15 - sum(kept))  # one to start, then one per drop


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


def _pruner(store, cwd):
    from agent.checkpoints.pruning import Pruner

    m = checkpoint_maintenance
    return Pruner(m._run_git, store, str(cwd), m._GIT_TIMEOUT, m._dir_size_bytes, m._REFS_PREFIX)


def _history(pruner, ref):
    return pruner._git(["log", "--format=%s", ref]).splitlines()


def test_size_prune_drops_no_more_history_than_a_gc_per_drop(tmp_path):
    """Pack and reverse indexes and the commit-graph hold about 32 bytes per object. Left out of
    the estimate, a snapshot of 1,500 tiny files freed far more than counted, and the prune went
    on into another project's history (review on #175754). The cap is what the old gc per drop
    reaches after its first drop, so exactly one snapshot may go."""
    import shutil

    tiny, other = sorted((tmp_path / "p-a", tmp_path / "p-b"), key=lambda p: checkpoints._project_hash(str(p)))
    manager = checkpoints.CheckpointManager(enabled=True, max_total_size_mb=0)
    (tiny / "d").mkdir(parents=True)
    for i in range(1500):
        (tiny / "d" / f"f{i}").write_text(f"0-{i}", encoding="utf-8")
    assert manager.ensure_checkpoint(str(tiny), "t0")
    shutil.rmtree(tiny / "d")
    for s in range(1, 4):
        (tiny / "f.txt").write_text(str(s), encoding="utf-8")
        manager.new_turn()
        assert manager.ensure_checkpoint(str(tiny), f"t{s}")
    other.mkdir()
    for s in range(4):
        (other / "x.bin").write_bytes(os.urandom(20_000))
        manager.new_turn()
        assert manager.ensure_checkpoint(str(other), f"o{s}")
    base = get_hermes_home() / "checkpoints"
    store = checkpoints._store_path(base)
    pruner = _pruner(store, tmp_path)
    pruner.reclaim()
    refs = pruner._git(["for-each-ref", "--format=%(refname)", pruner.refs_prefix]).splitlines()
    before = {ref: _history(pruner, ref) for ref in refs}
    assert [h[-1] for h in before.values()] == ["t0", "o0"]  # the tiny project's ref comes first

    copy = tmp_path / "copy"
    shutil.copytree(store, copy, symlinks=True)
    reference = _pruner(copy, tmp_path)
    commits = reference._commits(refs[0])
    reference._rewrite(refs[0], commits, commits[1:], gc=True)
    cap = checkpoints._dir_size_bytes(copy) + 2_000

    assert pruner.enforce_size(cap)
    assert _history(pruner, refs[0]) == before[refs[0]][:-1]
    assert _history(pruner, refs[1]) == before[refs[1]]


def test_size_prune_that_fails_after_a_drop_loses_only_that_snapshot(tmp_path, monkeypatch):
    """A failed estimate after a rewrite stops the prune with that one snapshot gone and the store
    marked for the next gc."""
    from agent.checkpoints.pruning import GC_PENDING_NAME

    base, dirs, manager = _many_small_snapshots(tmp_path)
    original = checkpoint_maintenance._run_git

    def fail_walk(args, *rest, **kwargs):
        if args[:2] == ["rev-list", "--objects"] and "--all" in args:
            return False, "", "injected Git failure"
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(checkpoint_maintenance, "_run_git", fail_walk)
    result = checkpoint_maintenance.prune_checkpoints(retention_days=0, checkpoint_base=base, max_total_size_mb=1)
    assert result["errors"] > 0
    assert sum(len(manager.list_checkpoints(str(project))) for project in dirs) == 14
    assert (checkpoints._store_path(base) / GC_PENDING_NAME).exists()


def test_size_prune_recovers_from_a_gc_that_fails_after_several_drops(tmp_path, monkeypatch):
    """The first gc works, several rewrites pile up, and the gc that should reclaim them fails. The
    store stays marked and every project keeps its newest snapshots. While gc keeps failing no
    pass drops more, and the next pass that can gc reclaims the batch without another drop."""
    from agent.checkpoints.pruning import GC_PENDING_NAME

    base, dirs, manager = _many_small_snapshots(tmp_path)
    store = checkpoints._store_path(base)
    original = checkpoint_maintenance._run_git
    gc_calls = []

    def fail_later_gc(args, *rest, **kwargs):
        if args[0] == "gc":
            gc_calls.append(args)
            if len(gc_calls) > 1:
                return False, "", "injected Git failure"
        return original(args, *rest, **kwargs)

    def prune():
        return checkpoint_maintenance.prune_checkpoints(
            retention_days=0, checkpoint_base=base, max_total_size_mb=1)

    def histories():
        return [[row["reason"] for row in manager.list_checkpoints(str(project))] for project in dirs]

    with monkeypatch.context() as patcher:
        patcher.setattr(checkpoint_maintenance, "_run_git", fail_later_gc)
        assert prune()["errors"] > 0
        assert len(gc_calls) == 2
        kept = histories()
        assert 15 - sum(map(len, kept)) > 1  # a batch, not the first drop
        newest_first = ["s4", "s3", "s2", "s1", "s0"]
        assert all(rows and rows == newest_first[:len(rows)] for rows in kept)
        assert (store / GC_PENDING_NAME).exists()

        assert prune()["errors"] > 0
        assert histories() == kept
        assert (store / GC_PENDING_NAME).exists()

    assert prune()["errors"] == 0
    assert histories() == kept
    assert not (store / GC_PENDING_NAME).exists()
    assert checkpoints._dir_size_bytes(store) <= 1024 * 1024


def test_size_prune_of_reverted_snapshots_drops_what_the_cap_needs(tmp_path):
    """A file toggled back and forth, as a /rollback leaves it, makes every tree recur, so a drop
    frees only its commit: about 220 bytes with its commit-graph entry. Spread over every object,
    that entry made each drop count 137 bytes, and the prune dropped 49 snapshots where 30 were
    enough (review on #175754). The cap is what 30 drops and one gc reach. Repacking after
    different drops packs a few hundred bytes differently, so one drop either way is allowed for."""
    import shutil

    manager = checkpoints.CheckpointManager(enabled=True, max_total_size_mb=0)
    for p in range(3):
        project = tmp_path / f"toggle-{p}"
        (project / "d").mkdir(parents=True)
        for i in range(300):
            (project / "d" / f"f{i}").write_bytes(os.urandom(40))
        for s in range(20):  # the default max_snapshots
            (project / "toggle").write_text("AB"[s % 2], encoding="utf-8")
            manager.new_turn()
            assert manager.ensure_checkpoint(str(project), f"s{s}")
    store = checkpoints._store_path(get_hermes_home() / "checkpoints")
    pruner = _pruner(store, tmp_path)
    pruner.reclaim()
    probe = tmp_path / "probe"
    shutil.copytree(store, probe, symlinks=True)
    reference = _pruner(probe, tmp_path)
    refs = reference._git(["for-each-ref", "--format=%(refname)", reference.refs_prefix]).splitlines()
    held = sum(len(_history(pruner, ref)) for ref in refs)
    assert held == 60
    for k in range(30):
        commits = reference._commits(refs[k % 3])
        reference._rewrite(refs[k % 3], commits, commits[1:], gc=False)
    reference.reclaim()

    assert pruner.enforce_size(checkpoints._dir_size_bytes(probe))
    dropped = held - sum(len(_history(pruner, ref)) for ref in refs)
    assert dropped <= 31  # packing can let it fit a little early; never later
