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

    assert tuple(guard._DEFAULT_GIT_GLOBAL_OPTIONS_WITH_VALUE) == tuple(real_git_opts.GIT_GLOBAL_OPTIONS_WITH_VALUE)
    assert "-C" in guard._GIT_GLOBAL_OPTIONS_WITH_ARG
    assert "--git-dir" in guard._GIT_GLOBAL_OPTIONS_WITH_ARG
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    blocked, msg = guard.detect_self_repo_git_mutation(f"git -C {repo} checkout main", str(tmp_path), source_root=repo)
    assert blocked is True and msg is not None


def test_remote_vcs_imports_against_v0236_git_options(monkeypatch):
    current = importlib.import_module("approval.detection.remote_vcs")
    monkeypatch.setattr(detection, "remote_vcs", current)
    monkeypatch.delitem(sys.modules, "approval.detection.remote_vcs")

    real_git_opts = importlib.import_module("approval.detection.git_options")
    legacy = types.ModuleType("approval.detection.git_options")
    for name, value in vars(real_git_opts).items():
        if name != "_GIT_ANCHORED_PUSH":
            setattr(legacy, name, value)
    # Emulate v0.23.6 _GIT_PUSH (which stopped at words ending in `.git`) so the fallback cannot rely on it.
    legacy._GIT_PUSH = rf"\bgit(?>{real_git_opts._GIT_OPTION})*\s+push\b"
    monkeypatch.setitem(sys.modules, "approval.detection.git_options", legacy)
    monkeypatch.setattr(detection, "git_options", legacy)

    remote_vcs = importlib.import_module("approval.detection.remote_vcs")

    assert remote_vcs._GIT_ANCHORED_PUSH == real_git_opts._GIT_ANCHORED_PUSH
    for command in (
        "git --git-dir=/repo/.git push origin main",
        "git --git-dir /repo/.git push --all",
        "git -C ~/git --git-dir=/repo/.git push origin HEAD:main",
        "git -C a/git -C b/git -C c/git push origin main",
        "git -C a/git -C b/git -C c/git push --mirror",
    ):
        assert remote_vcs.detect_remote_writes(command), command
    assert remote_vcs.detect_remote_writes("git --git-dir=/repo/.git push origin feature-x") == []
