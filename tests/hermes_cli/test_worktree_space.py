"""The free-space gate in front of a fresh worktree: need = margin + 2x the checkout, 0 turns it
off, and an unreadable disk never blocks."""
import shutil
import subprocess
from collections import namedtuple

from hermes_cli import worktree_space
from hermes_constants import get_hermes_home

_Usage = namedtuple("_Usage", "total used free")


def _repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "T"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    (root / "a.bin").write_bytes(b"x" * 1000)
    (root / "sub").mkdir()
    (root / "sub" / "b.bin").write_bytes(b"y" * 500)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=root, check=True, capture_output=True)
    return root


def _margin(gb):
    (get_hermes_home() / "config.yaml").write_text(f"worktree_min_free_gb: {gb}\n", encoding="utf-8")


def test_shortfall_boundary_off_switch_and_fail_open(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    floor = int(0.001 * 1024 ** 3)
    need = floor + 2 * 1500
    free = {"bytes": need - 1}

    def disk_usage(path):
        if free["bytes"] is None:
            raise PermissionError(path)
        return _Usage(10 * need, 0, free["bytes"])

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    _margin(0.001)
    short = worktree_space.worktree_space_shortfall(str(repo))
    assert (short.free_bytes, short.checkout_bytes, short.floor_bytes, short.need_bytes) == (need - 1, 1500, floor, need)
    assert short.path == str(repo)  # .worktrees does not exist yet: its nearest existing parent
    assert "hermes worktree prune --emergency" in worktree_space.shortfall_message(short)
    assert "hermes config set worktree_min_free_gb 0" in worktree_space.shortfall_message(short)

    free["bytes"] = need
    assert worktree_space.worktree_space_shortfall(str(repo)) is None

    free["bytes"] = 0
    _margin(0)
    assert worktree_space.worktree_space_shortfall(str(repo)) is None

    _margin(0.001)
    free["bytes"] = None
    assert worktree_space.worktree_space_shortfall(str(repo)) is None
