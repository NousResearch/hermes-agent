"""Per-project worktree defaults (``worktree_projects`` in a profile's config.yaml) on the
remote-gateway git mirror: an opted-in project starts its new chats in a fresh worktree under
the configured parent with the configured branch prefix, every other project (or profile)
starts where it is, and a missing parent or a full disk refuses before git writes anything.
Real repositories, real ``git``."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git required")


def _repo(path: Path) -> Path:
    path.mkdir()
    for args in (["init", "-q"], ["-c", "user.email=t@example.com", "-c", "user.name=T",
                                  "commit", "-q", "--allow-empty", "-m", "root"]):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)
    return path


def _trees(repo: Path) -> list[str]:
    out = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=repo, check=True,
                         capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line.startswith("worktree ")]


def _config(text: str) -> None:
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(text, encoding="utf-8")


def test_an_opted_in_project_starts_in_a_lane_and_others_do_not(tmp_path):
    repo, other = _repo(tmp_path / "repo"), _repo(tmp_path / "other")
    lanes = tmp_path / "lanes"
    lanes.mkdir()
    _config(f"worktree_min_free_gb: 0\nworktree_projects:\n"
            f"  - path: {repo}\n    isolate: true\n    parent: {lanes}\n    branch_prefix: feat/\n")

    lane = web_git.worktree_add(str(repo), {"isolate": True, "name": "task"})
    assert lane["branch"] == "feat/task"
    assert Path(lane["path"]).parent == lanes
    assert not (repo / ".worktrees").exists()

    assert web_git.worktree_add(lane["path"], {"isolate": True}) is None  # already in a lane
    assert web_git.worktree_add(str(other), {"isolate": True}) is None    # project not listed
    assert len(_trees(other)) == 1

    _config("worktree_min_free_gb: 0\n")  # a profile without the setting
    assert web_git.worktree_add(str(repo), {"isolate": True}) is None


@pytest.mark.parametrize("setting", ["parent: {gone}", "parent: {lanes}\nworktree_min_free_gb: 1000000"])
def test_missing_parent_or_low_space_refuses_before_writing(tmp_path, setting):
    repo = _repo(tmp_path / "repo")
    lanes, gone = tmp_path / "lanes", tmp_path / "unmounted"
    lanes.mkdir()
    first, *rest = setting.format(gone=gone, lanes=lanes).split("\n")
    _config(f"worktree_projects:\n  - path: {repo}\n    isolate: true\n    {first}\n" + "".join(f"{r}\n" for r in rest))

    with pytest.raises(RuntimeError, match="worktree_projects|disk"):
        web_git.worktree_add(str(repo), {"isolate": True, "name": "task"})
    assert len(_trees(repo)) == 1
    assert not (repo / ".git" / "worktrees").exists()
    assert not gone.exists() and not any(lanes.iterdir())
