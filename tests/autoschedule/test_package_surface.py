"""The package public surface and the git-analysis discovery.

The coverage probe showed autoschedule/__init__.py at 20% — its imports run
at module-load, outside the trace window, so a line-level test cannot raise
it; what CAN be proven is the CONTRACT: every name the package advertises
exists, the shim is explicit, and a rename fails loudly here rather than at
some distant import. The git analysis follows with the runner injected.
"""

from __future__ import annotations

import autoschedule
from autoschedule.discovery.task_discovery import TaskDiscoveryEngine
from autoschedule.models import Project, TaskSource, TaskType


# --- the public surface ----------------------------------------------------


def test_every_advertised_name_resolves():
    """__all__ advertising a name the package does not have is a broken
    contract — it only fails at the far-away import site."""
    missing = [name for name in autoschedule.__all__ if not hasattr(autoschedule, name)]

    assert missing == []


def test_all_is_sorted_and_unique():
    names = list(autoschedule.__all__)

    assert len(names) == len(set(names))
    assert names == sorted(names)


def test_version_is_declared():
    assert isinstance(autoschedule.__version__, str)
    assert autoschedule.__version__.count(".") == 2


def test_the_harness_profile_shim_is_explicit():
    """Two HarnessProfiles exist (models + intelligence) — the package exports
    both under distinct names, so a consumer cannot confuse them."""
    assert autoschedule.HarnessProfile is not autoschedule.IntelligenceHarnessProfile
    assert autoschedule.IntelligenceHarnessProfile.__name__ == "HarnessProfile"


def test_entry_points_import_from_the_package_root():
    """The documented import form is the one that must keep working."""
    from autoschedule import (
        RecoveryEngine,
        TaskDiscoveryEngine,
        TaskNormalizer,
        VerificationEngine,
        WorkloadManager,
    )


def test_shim_names_do_not_leak_models_identity():
    """IntelligenceHarnessProfile is the INTELLIGENCE class, not models'."""
    from autoschedule.models import HarnessProfile as ModelsHarnessProfile

    assert autoschedule.IntelligenceHarnessProfile is not ModelsHarnessProfile
    assert autoschedule.HarnessProfile is ModelsHarnessProfile


# --- git analysis discovery ------------------------------------------------


class _Result:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _dispatch(rules: dict[tuple, _Result]):
    def run(cmd, **kwargs):
        for prefix, result in rules.items():
            if tuple(cmd[: len(prefix)]) == tuple(prefix):
                return result
        return _Result(0)

    return run


def _inject(monkeypatch, rules):
    monkeypatch.setattr(
        "autoschedule.discovery.task_discovery.subprocess.run", _dispatch(rules)
    )


def test_uncommitted_changes_become_a_review_task(tmp_path, monkeypatch):
    _inject(monkeypatch, {("git", "status"): _Result(0, " M a.py\n?? b.py\n")})

    tasks = TaskDiscoveryEngine()._discover_git_tasks(
        Project.create("P", str(tmp_path))
    )

    review = [t for t in tasks if t.title.startswith("Review")]
    assert review, "uncommitted changes produced no review task"
    task = review[0]
    assert task.source == TaskSource.GIT_ANALYSIS
    assert task.task_type is TaskType.REFACTORING
    assert task.metadata["change_count"] == 2
    assert task.source_reference == "git status"


def test_clean_working_tree_produces_no_task(tmp_path, monkeypatch):
    _inject(monkeypatch, {("git", "status"): _Result(0, "  \n")})

    tasks = TaskDiscoveryEngine()._discover_git_tasks(
        Project.create("P", str(tmp_path))
    )

    assert [t for t in tasks if t.title.startswith("Review")] == []


def test_git_failure_produces_no_task(tmp_path, monkeypatch):
    """Not a repo (or git missing) must not become a task — the guard is real."""
    _inject(monkeypatch, {("git", "status"): _Result(128, "", "not a git repository")})

    tasks = TaskDiscoveryEngine()._discover_git_tasks(
        Project.create("P", str(tmp_path))
    )

    assert [t for t in tasks if t.title.startswith("Review")] == []


def test_git_commands_are_list_form_with_timeout(tmp_path, monkeypatch):
    seen = []

    def recording_run(cmd, **kwargs):
        seen.append((cmd, kwargs.get("timeout")))
        return _Result(0, "")

    monkeypatch.setattr(
        "autoschedule.discovery.task_discovery.subprocess.run", recording_run
    )

    TaskDiscoveryEngine()._discover_git_tasks(Project.create("P", str(tmp_path)))

    assert seen, "git analysis never ran a command"
    for cmd, timeout in seen:
        assert isinstance(cmd, list) and all(isinstance(c, str) for c in cmd)
        assert timeout is not None and timeout > 0
