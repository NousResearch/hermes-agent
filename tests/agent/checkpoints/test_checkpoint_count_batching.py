"""Regression for #135009: count trims are batched, and the extra history they leave stays invisible.

A trim re-creates every kept commit, so it runs once per ``max_snapshots // 5 + 1`` takes instead of on
every take. In between, the ref holds snapshots past the limit. Nothing a user sees may depend on them:
not a listing, not one file's versions, and not which snapshots the size cap gives up."""
from __future__ import annotations

import argparse
import os

import pytest

import agent.checkpoints.manager as checkpoints
from agent.checkpoints import maintenance
from agent.checkpoints.file_versions import CheckpointedFile
from agent.checkpoints.pruning import GC_PENDING_NAME
from hermes_cli.checkpoints import cmd_prune
from hermes_constants import get_hermes_home


@pytest.fixture
def base():
    """The active profile's checkpoint base (conftest isolates HERMES_HOME per test)."""
    return get_hermes_home() / "checkpoints"


@pytest.fixture
def git_log(monkeypatch):
    """Subcommands the take path ran; a commit re-created under its original dates is ``rewrite``."""
    calls = []
    original = checkpoints._run_git

    def record(args, *rest, **kwargs):
        rewrite = args[0] == "commit-tree" and kwargs.get("extra_env")
        calls.append("rewrite" if rewrite else args[0])
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(checkpoints, "_run_git", record)
    return calls


def _take(manager, project, reason, **files):
    for name, text in files.items():
        (project / f"{name}.txt").write_text(text, encoding="utf-8")
    manager.new_turn()
    assert manager.ensure_checkpoint(str(project), reason)


def _kept(project) -> int:
    ref = checkpoints._ref_name(checkpoints._project_hash(str(project)))
    ok, out, error = checkpoints._run_git(["rev-list", "--count", ref], checkpoints._store_path(), str(project))
    assert ok, error
    return int(out)


def _reasons(manager, project) -> list[str]:
    return [row["reason"] for row in manager.list_checkpoints(str(project))]


def _versions_in_window(project, listed, name) -> list[str]:
    """What one file's history must show, from the ``/rollback`` list alone: each listed snapshot in
    which the content differs from the listed snapshot before it; the oldest one has none before it."""
    found, previous = [], None
    for commit in reversed(listed):
        ok, blob, _ = checkpoints._run_git(["rev-parse", "--verify", "-q", f"{commit}:{name}"],
                                           checkpoints._store_path(), str(project), allowed_returncodes={1})
        if ok and blob != previous:
            found.append(commit)
        previous = blob if ok else None
    return found[::-1]


@pytest.mark.parametrize("limit", [5, 10])
def test_count_trim_batches_rewrites_and_preserves_visible_restore_targets(tmp_path, base, git_log, limit):
    project = tmp_path / "project"
    project.mkdir()
    manager = checkpoints.CheckpointManager(enabled=True, max_snapshots=limit, max_total_size_mb=0)
    for index in range(limit):
        _take(manager, project, f"step-{index}", document=f"revision {index}\n")
    assert "rewrite" not in git_log
    slack = limit // 5

    # Two full batches prove that the steady state does not rebuild every turn.
    for index in range(limit, limit + 2 * (slack + 1)):
        git_log.clear()
        _take(manager, project, f"step-{index}", document=f"revision {index}\n")
        trims = (index - limit) % (slack + 1) == slack
        assert git_log.count("rewrite") == (limit if trims else 0)
        assert "gc" not in git_log, "checkpoint takes must leave GC to maintenance"
        assert _kept(project) == (limit if trims else limit + (index - limit) % (slack + 1) + 1)
        assert _reasons(manager, project) == [f"step-{i}" for i in range(index, index - limit, -1)]

    assert (base / "store" / GC_PENDING_NAME).exists()
    oldest = manager.list_checkpoints(str(project))[-1]
    restored = manager.restore(str(project), oldest["hash"])
    assert restored["success"], restored
    assert (project / "document.txt").read_text(encoding="utf-8") == f"revision {index - limit + 1}\n"


@pytest.mark.parametrize("limit", [1, 4, 5, 10])
def test_file_versions_come_from_the_same_snapshots_rollback_lists(tmp_path, base, limit):
    """Before, right after and between trims, with files that change always, sometimes and never. The
    limit counts the project's snapshots, never one file's versions."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "never.txt").write_text("constant\n", encoding="utf-8")
    manager = checkpoints.CheckpointManager(enabled=True, max_snapshots=limit, max_total_size_mb=0)
    hidden = 0
    for index in range(limit + 2 * (limit // 5 + 1) + 1):
        _take(manager, project, f"step-{index}", always=f"{index}\n", sometimes=f"{index // 4}\n",
              **({"late": f"{index}\n"} if index == limit else {}))
        hidden += _kept(project) > limit
        listed = [row["hash"] for row in manager.list_checkpoints(str(project))]
        for name in ("always", "sometimes", "never", "late"):
            if not (project / f"{name}.txt").exists():
                continue
            versions = CheckpointedFile(manager, str(project), f"{name}.txt").versions()
            assert [v.hash for v in versions] == _versions_in_window(project, listed, f"{name}.txt"), (index, name)
            assert versions, (index, name)
    assert bool(hidden) == (limit >= 5)


@pytest.fixture
def crowded(tmp_path, base):
    """Two projects sharing a store over a 1 MB cap only because of a snapshot ``busy`` no longer lists.
    ``quiet`` is within its limit and its ref sorts first, so a plain round takes from it first."""
    quiet, busy = sorted((tmp_path / name for name in ("a", "b")), key=lambda p: checkpoints._project_hash(str(p)))
    manager = checkpoints.CheckpointManager(enabled=True, max_snapshots=5, max_total_size_mb=0)
    for project in (quiet, busy):
        project.mkdir()
    (busy / "old.bin").write_bytes(os.urandom(1_300_000))
    _take(manager, busy, "hidden")
    (busy / "old.bin").unlink()
    for index in range(5):
        _take(manager, busy, f"busy-{index}", small=str(index))
    for index in range(3):
        _take(manager, quiet, f"quiet-{index}", small=str(index))
    assert _kept(busy) == 6 and "hidden" not in _reasons(manager, busy)
    assert checkpoints._dir_size_bytes(base / "store") > 1024 * 1024  # hidden history counts toward the cap
    assert not (base / "store" / GC_PENDING_NAME).exists()
    return manager, quiet, busy


def _prune_command():
    args = argparse.Namespace(retention_days=0, max_size_mb=1, keep_orphans=True, force=True)
    assert cmd_prune(args) == 0


@pytest.mark.parametrize("prune", [maintenance.auto_prune_from_config, _prune_command])
def test_maintenance_gives_up_hidden_history_before_any_listed_snapshot(base, crowded, prune):
    """Both callers give up the snapshot ``busy`` itself records as past its limit, and nothing of ``quiet``."""
    manager, quiet, busy = crowded
    (base.parent / "config.yaml").write_text(
        "checkpoints: {enabled: true, max_snapshots: 5, max_total_size_mb: 1, retention_days: 0}\n", encoding="utf-8")
    listed = _reasons(manager, quiet), _reasons(manager, busy)
    prune()
    assert (_reasons(manager, quiet), _reasons(manager, busy)) == listed
    assert _kept(busy) == 5
    assert checkpoints._dir_size_bytes(base / "store") <= 1024 * 1024


def test_a_failed_headroom_rewrite_drops_nothing_else(base, crowded, monkeypatch):
    _, quiet, busy = crowded
    original = checkpoints._run_git

    def refuse_rewrite(args, *rest, **kwargs):
        return (False, "", "injected") if args[0] == "commit-tree" else original(args, *rest, **kwargs)

    monkeypatch.setattr(maintenance, "_run_git", refuse_rewrite)
    result = maintenance.prune_checkpoints(retention_days=0, checkpoint_base=base, max_total_size_mb=1, max_snapshots=5)
    assert result["errors"] == 1
    assert _kept(quiet) == 3 and _kept(busy) == 6


def test_a_take_over_the_cap_gives_up_hidden_history_before_any_listed_snapshot(base, crowded, git_log, caplog):
    manager, quiet, busy = crowded
    busy_listed = _reasons(manager, busy)
    manager.max_total_size_mb = 1
    _take(manager, quiet, "quiet-3", small="3")
    assert _reasons(manager, quiet) == [f"quiet-{i}" for i in (3, 2, 1, 0)]
    assert _reasons(manager, busy) == busy_listed and _kept(busy) == 5
    assert "dropped the oldest snapshot" not in caplog.text
    # The objects stay until the prune, so the store still measures over the cap: no second round.
    assert (base / "store" / GC_PENDING_NAME).exists() and "gc" not in git_log
    git_log.clear()
    _take(manager, quiet, "quiet-4", small="4")
    assert "rewrite" not in git_log and _kept(quiet) == 5

    result = maintenance.prune_checkpoints(retention_days=0, checkpoint_base=base, max_total_size_mb=1, max_snapshots=5)
    assert result["errors"] == 0 and not (base / "store" / GC_PENDING_NAME).exists()
    assert checkpoints._dir_size_bytes(base / "store") <= 1024 * 1024
    assert _reasons(manager, busy) == busy_listed and len(_reasons(manager, quiet)) == 5


@pytest.mark.parametrize("count_large", [6, 8])
@pytest.mark.parametrize("on_take", [True, False])
def test_size_cap_spares_what_a_larger_limit_lists(tmp_path, base, crowded, count_large, on_take):
    """Six snapshots can be visible under ten or include one hidden under five, in the same store."""
    manager, quiet, busy = crowded
    also_busy, roomy = tmp_path / "also-busy", tmp_path / "roomy"
    larger = checkpoints.CheckpointManager(enabled=True, max_snapshots=10, max_total_size_mb=0)
    for project, owner, count in ((also_busy, manager, 6), (roomy, larger, count_large)):
        project.mkdir()
        for index in range(count):
            _take(owner, project, f"step-{index}", small=str(index))
    listed = _reasons(larger, roomy)
    if on_take:
        manager.max_total_size_mb = 1
        _take(manager, quiet, "quiet-3", small="3")
    else:
        result = maintenance.prune_checkpoints(retention_days=0, checkpoint_base=base,
                                               max_total_size_mb=1, max_snapshots=5)
        assert result["errors"] == 0
    assert _reasons(larger, roomy) == listed
    assert [_kept(project) for project in (busy, also_busy, roomy, quiet)] == [5, 5, count_large, 4 if on_take else 3]


@pytest.mark.parametrize("hot_limit,caller_limit", [(10, 5), (5, 10), (10, 10)])
@pytest.mark.parametrize("on_take", [False, True])
def test_shared_cap_preserves_quiet_blob(tmp_path, base, hot_limit, caller_limit, on_take):
    quiet, hot = sorted((tmp_path / name for name in ("a", "b")), key=lambda p: checkpoints._project_hash(str(p)))
    quiet.mkdir()
    hot.mkdir()
    writer = checkpoints.CheckpointManager(enabled=True, max_snapshots=hot_limit, max_total_size_mb=0)
    caller = checkpoints.CheckpointManager(enabled=True, max_snapshots=caller_limit, max_total_size_mb=0)
    (hot / "large.bin").write_bytes(os.urandom(1_300_000))
    _take(writer, hot, "hidden")
    (hot / "large.bin").unlink()
    for i in range(hot_limit):
        _take(writer, hot, f"hot-{i}", small=f"hot {i}")
    for i in range(3):
        _take(caller, quiet, f"quiet-{i}", small=f"quiet {i}")
    oldest = caller.list_checkpoints(str(quiet))[-1]["hash"]
    store = checkpoints._store_path()
    ok, blob, error = checkpoints._run_git(["rev-parse", f"{oldest}:small.txt"], store, str(quiet))
    assert ok, error
    assert _kept(hot) == hot_limit + 1
    assert checkpoints._dir_size_bytes(store) > 1024 * 1024
    listed = _reasons(writer, hot)
    expected = _reasons(caller, quiet)
    (base.parent / "config.yaml").write_text(
        f"checkpoints: {{auto_prune: true, max_snapshots: {caller_limit}, max_total_size_mb: 1, "
        "retention_days: 0, min_interval_hours: 0}\n", encoding="utf-8")
    if on_take:
        caller.max_total_size_mb = 1
        _take(caller, quiet, "quiet-3", small="quiet 3")
        expected.insert(0, "quiet-3")
        assert (store / GC_PENDING_NAME).exists()
        assert _kept(hot) == hot_limit and _reasons(caller, quiet) == expected
    assert not maintenance.auto_prune_from_config()["skipped"]
    assert checkpoints._dir_size_bytes(store) <= 1024 * 1024
    assert _kept(hot) == hot_limit and _reasons(writer, hot) == listed
    exists, _, _ = checkpoints._run_git(["cat-file", "-e", blob], store, str(quiet))
    assert (_reasons(caller, quiet), exists) == (expected, True)


def test_writer_change_trims_eagerly(tmp_path, base):
    project = tmp_path / "project"
    project.mkdir()
    larger = checkpoints.CheckpointManager(enabled=True, max_snapshots=10, max_total_size_mb=0)
    smaller = checkpoints.CheckpointManager(enabled=True, max_snapshots=5, max_total_size_mb=0)
    for i in range(5):
        _take(larger, project, str(i), small=str(i))
    _take(smaller, project, "5", small="5")
    assert _reasons(larger, project) == _reasons(smaller, project) == ["5", "4", "3", "2", "1"]


@pytest.mark.parametrize("prune", [maintenance.auto_prune_from_config, _prune_command])
@pytest.mark.parametrize("value,budget", [(None, 20), ("null", 0), ("bad", 0), ("5", 5), ("0", 0), ("-1", 0)])
def test_optional_count_does_not_block_cleanup(tmp_path, base, monkeypatch, caplog, prune, value, budget):
    from agent.checkpoints.pruning import Pruner

    project = tmp_path / "existing"
    project.mkdir()
    manager = checkpoints.CheckpointManager(enabled=True, max_total_size_mb=0)
    (project / "large.bin").write_bytes(os.urandom(1_300_000))
    _take(manager, project, "old")
    (project / "large.bin").unlink()
    _take(manager, project, "new", small="keep")
    assert checkpoints._dir_size_bytes(base / "store") > 1024 * 1024
    count = "" if value is None else f"  max_snapshots: {value}\n"
    (base.parent / "config.yaml").write_text(
        "checkpoints:\n  enabled: false\n  auto_prune: true\n  max_total_size_mb: 1\n"
        f"  retention_days: 0\n  min_interval_hours: 0\n{count}", encoding="utf-8")
    budgets = []
    enforce = Pruner.enforce_size

    def record(self, cap_bytes, keep_count=0):
        budgets.append(keep_count)
        return enforce(self, cap_bytes, keep_count)

    monkeypatch.setattr(Pruner, "enforce_size", record)
    result = prune()
    if result is not None:
        assert not result["skipped"], result
    assert _reasons(manager, project) == ["new"]
    assert checkpoints._dir_size_bytes(base / "store") <= 1024 * 1024
    assert budgets == [budget]
    if not budget:
        assert "max_snapshots" in caplog.text


@pytest.mark.parametrize("prune", [maintenance.auto_prune_from_config, _prune_command])
@pytest.mark.parametrize("value,quiet_limits", [
    *(pytest.param(value, [10] * 3, id=str(value)) for value in ("bad", "null", "0", "-1", None, "5")),
    # Control: the limit rose from five to ten, so all six are listed and mixed writers prove no slack.
    *(pytest.param(value, [5] * 5 + [10], id=f"{value}-mixed-quiet") for value in ("null", "5")),
])
def test_proven_slack_goes_first_whatever_count_is_configured(tmp_path, base, prune, value, quiet_limits):
    """Maintenance also runs with creation off and the count omitted or unusable. ``hot`` itself proves that
    its large snapshot is unlisted; ``quiet`` sorts first, so a plain round would take from it first."""
    quiet, hot = sorted((tmp_path / name for name in ("a", "b")), key=lambda p: checkpoints._project_hash(str(p)))
    quiet.mkdir()
    hot.mkdir()
    writers = {limit: checkpoints.CheckpointManager(enabled=True, max_snapshots=limit, max_total_size_mb=0)
               for limit in (5, 10)}
    (hot / "large.bin").write_bytes(os.urandom(1_300_000))
    _take(writers[10], hot, "hidden")
    (hot / "large.bin").unlink()
    for i in range(10):
        _take(writers[10], hot, f"hot-{i}", small=f"hot {i}")
    for i, limit in enumerate(quiet_limits):
        _take(writers[limit], quiet, f"quiet-{i}", small=f"quiet {i}")
    store = checkpoints._store_path()

    def listed():
        return _reasons(writers[10], quiet), _reasons(writers[10], hot)

    def oldest_blob(project, name):
        ref = checkpoints._ref_name(checkpoints._project_hash(str(project)))
        ok, blob, error = checkpoints._run_git(["rev-parse", f"{ref}~{_kept(project) - 1}:{name}"], store, str(project))
        assert ok, error
        return blob

    before, unique, hidden = listed(), oldest_blob(quiet, "small.txt"), oldest_blob(hot, "large.bin")
    assert [len(rows) for rows in before] == [len(quiet_limits), 10] and "hidden" not in before[1]
    assert (_kept(quiet), _kept(hot)) == (len(quiet_limits), 11)
    assert checkpoints._dir_size_bytes(store) > 1024 * 1024
    count = "" if value is None else f"  max_snapshots: {value}\n"
    (base.parent / "config.yaml").write_text(
        "checkpoints:\n  enabled: false\n  auto_prune: true\n  max_total_size_mb: 1\n"
        f"  retention_days: 0\n  min_interval_hours: 0\n{count}", encoding="utf-8")
    prune()

    assert listed() == before
    assert (_kept(quiet), _kept(hot)) == (len(quiet_limits), 10)
    assert checkpoints._dir_size_bytes(store) <= 1024 * 1024
    survives = [checkpoints._run_git(["cat-file", "-e", blob], store, str(quiet), allowed_returncodes={1, 128})[0]
                for blob in (unique, hidden)]
    assert survives == [True, False]  # a real gc ran and took only the unlisted payload


@pytest.mark.parametrize("cap_mb", [0, 1, 500])
def test_takes_past_the_limit_stay_batched_whatever_the_size_cap_says(tmp_path, base, git_log, cap_mb):
    """No cap, a cap the store is over, and a cap with room. Over it, the one size round a reclaimed
    store allows comes on top of the count trims, and the pending gc holds back every later one."""
    project = tmp_path / "project"
    project.mkdir()
    manager = checkpoints.CheckpointManager(enabled=True, max_snapshots=5, max_total_size_mb=cap_mb)
    (project / "keep.bin").write_bytes(os.urandom(1_300_000))  # in every snapshot: no drop gets under 1 MB
    rewriting = 0
    for index in range(17):
        git_log.clear()
        _take(manager, project, f"step-{index}", document=str(index))
        rewriting += "rewrite" in git_log
        assert "gc" not in git_log
        assert _kept(project) <= 6
    # Twelve takes past the limit, one trim for every two of them.
    assert rewriting <= 6 + (cap_mb == 1)
    assert _reasons(manager, project) == [f"step-{i}" for i in range(16, 11, -1)]
