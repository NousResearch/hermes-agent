"""``approval.detection.self_repo_guard`` loads against a v0.23.6-cached ``git_options``.

A v0.23.6 managed worker caches ``approval.detection.git_options`` at boot before
``GIT_GLOBAL_OPTIONS_WITH_VALUE`` existed, and first imports ``approval.detection.self_repo_guard``
on its first ``terminal`` tool call after ``hermes update`` moves the checkout.
"""

from __future__ import annotations

import importlib
import sys
import types

from approval import detection


def test_self_repo_guard_imports_against_v0236_git_options(tmp_path, monkeypatch):
    current = importlib.import_module("approval.detection.self_repo_guard")
    monkeypatch.setattr(detection, "self_repo_guard", current)
    monkeypatch.delitem(sys.modules, "approval.detection.self_repo_guard")

    real_git_opts = importlib.import_module("approval.detection.git_options")
    legacy = types.ModuleType("approval.detection.git_options")
    for name, value in vars(real_git_opts).items():
        if name != "GIT_GLOBAL_OPTIONS_WITH_VALUE":
            setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, "approval.detection.git_options", legacy)
    monkeypatch.setattr(detection, "git_options", legacy)

    guard = importlib.import_module("approval.detection.self_repo_guard")

    assert "-C" in guard._GIT_GLOBAL_OPTIONS_WITH_ARG
    assert "--git-dir" in guard._GIT_GLOBAL_OPTIONS_WITH_ARG
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    blocked, msg = guard.detect_self_repo_git_mutation(f"git -C {repo} checkout main", str(tmp_path), source_root=repo)
    assert blocked is True and msg is not None
