"""Regression for #135009: count trims are batched, and the extra history they leave stays invisible.

A trim re-creates every kept commit, so it runs once per ``max_snapshots // 5 + 1`` takes instead of on
every take. In between, the ref holds snapshots past the limit. Nothing a user sees may depend on them:
not a listing, not one file's versions, and not which snapshots the size cap gives up."""
from __future__ import annotations

import pytest

import agent.checkpoints.manager as checkpoints
from agent.checkpoints.file_versions import CheckpointedFile
from agent.checkpoints.pruning import GC_PENDING_NAME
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
