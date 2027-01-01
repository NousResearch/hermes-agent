"""Tests for utils/path_safety.py."""

from pathlib import Path

import pytest

from utils.path_safety import validate_within_dir


@pytest.mark.require_symlinks
def test_a_link_loop_is_reported_as_outside_instead_of_raising(tmp_path, monkeypatch):
    """Path.resolve() raises RuntimeError for a link loop on Python 3.11 and 3.12; callers list and
    read files by this answer, so it must be a message, never an exception."""
    root = tmp_path / "root"
    root.mkdir()
    loop = root / "loop.md"
    loop.symlink_to(loop)
    real_resolve = Path.resolve

    def resolve_like_python_311(self, *args, **kwargs):
        if self.name == "loop.md":
            raise RuntimeError(f"Symlink loop from {str(self)!r}")
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_like_python_311)

    assert "Symlink loop" in validate_within_dir(loop, root)
    assert validate_within_dir(root / "plain.md", root) is None
