"""Scratch prune removes 0444 files and 0555 dirs."""
import os
from pathlib import Path

from hermes_constants_scratch_stuck import rmtree_collecting_permission_errors


def test_prune_removes_readonly_tree(tmp_path):
    root = tmp_path / "profile"
    sub = root / "a" / "b"
    sub.mkdir(parents=True)
    f = sub / "f.txt"
    f.write_text("x")
    os.symlink("/nonexistent-target", root / "link")
    f.chmod(0o444)
    sub.chmod(0o555)
    (root / "a").chmod(0o555)
    root.chmod(0o555)
    try:
        blockers = rmtree_collecting_permission_errors(root)
    finally:
        for p in (root, root / "a", sub):
            if p.exists():
                p.chmod(0o755)
    assert blockers == []
    assert not root.exists()


def test_prune_does_not_follow_symlink_to_outside(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("k")
    outside.chmod(0o555)
    root = tmp_path / "r"
    root.mkdir()
    os.symlink(outside, root / "lnk")
    try:
        rmtree_collecting_permission_errors(root)
        assert (outside / "keep").exists()
        assert (outside.stat().st_mode & 0o777) == 0o555
    finally:
        outside.chmod(0o755)
