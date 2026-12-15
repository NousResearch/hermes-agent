"""Review a pinned range: one past turn, or the work since a chosen base.

The remote twin of the Desktop review ops (``hermes_cli.web_git``) against a real repository:
a turn's range shows that turn alone (its mid-turn commit and its uncommitted edit, none of the
turns around it) without touching the user's index, refs or files; a range whose snapshot is
gone says so instead of listing something else; a chosen base resolves to its real merge base and
an unknown one is refused, never replaced by a guessed trunk.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "Test")
    (root / "app.py").write_text("v0\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


def _paths(listing: dict) -> list[str]:
    return [row["path"] for row in listing["files"]]


def test_a_past_turn_shows_only_its_own_interval(repo):
    turns = []
    for n in range(1, 6):
        start = web_git.review_snapshot(str(repo))
        (repo / f"turn{n}.py").write_text(f"{n}\n", encoding="utf-8")
        if n == 2:
            _git(repo, "add", "turn2.py")
            _git(repo, "commit", "-qm", "mid-turn commit")
            (repo / "app.py").write_text("edited in turn two\n", encoding="utf-8")
        turns.append((start, web_git.review_snapshot(str(repo))))
    status_before = _git(repo, "status", "--porcelain")
    refs_before = _git(repo, "for-each-ref")

    start, end = turns[1]
    spec = f"{start['tree']}..{end['tree']}"
    listing = web_git.review_list(str(repo), "range", spec)

    assert _paths(listing) == ["app.py", "turn2.py"]
    assert "+edited in turn two" in web_git.review_diff(str(repo), "app.py", "range", spec, False)
    assert end["head"] != start["head"], "the mid-turn commit is part of the turn's provenance"
    assert _git(repo, "status", "--porcelain") == status_before
    assert _git(repo, "for-each-ref") == refs_before
    assert not list((repo / ".git").glob("index.hermes-review-*"))

    gone = web_git.review_list(str(repo), "range", f"{'0' * 40}..{end['tree']}")
    assert gone == {"files": [], "base": None, "unavailable": "missing"}
    with pytest.raises(RuntimeError):
        web_git.review_list(str(repo), "range", "--output=x..HEAD")


def test_a_chosen_base_resolves_to_its_merge_base_and_never_falls_back(repo):
    _git(repo, "checkout", "-qb", "release/1.2")
    (repo / "release.txt").write_text("rc\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "release prep")
    fork = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-qb", "feature")
    (repo / "feature.py").write_text("f\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "feature work")

    pinned = web_git.review_resolve_target(str(repo), "release/1.2", "mergeBase")
    assert pinned["sha"] == fork
    assert _paths(web_git.review_list(str(repo), "range", f"{pinned['sha']}..HEAD")) == ["feature.py"]
    assert "release.txt" in _paths(web_git.review_list(str(repo), "branch", None)), "main's guess differs"

    _git(repo, "checkout", "-q", "release/1.2")
    _git(repo, "commit", "-qm", "release moved", "--allow-empty")
    _git(repo, "checkout", "-q", "feature")
    moved = web_git.review_resolve_target(str(repo), "release/1.2", "mergeBase")
    assert moved["target"] != pinned["target"] and moved["sha"] == pinned["sha"]

    refusals = {
        ("no-such-branch", "mergeBase"): "unknown",
        ("--all", "commit"): "invalid",
        ("main", "sideways"): "invalid",
    }
    for (ref, mode), error in refusals.items():
        assert web_git.review_resolve_target(str(repo), ref, mode) == {"error": error}
    _git(repo, "checkout", "-q", "--orphan", "unrelated")
    _git(repo, "commit", "-qm", "unrelated root", "--allow-empty")
    assert web_git.review_resolve_target(str(repo), "feature", "mergeBase") == {"error": "unrelated"}
