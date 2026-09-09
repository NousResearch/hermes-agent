"""``.env`` rewrites preserve an existing owner and publish the secure mode."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from hermes_cli import config
import utils.files as utils_files


pytestmark = pytest.mark.platforms("posix")


def test_env_rewrite_publishes_secure_mode_and_preserves_owner(
    tmp_path: Path, monkeypatch,
) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("OLD=1\n", encoding="utf-8")
    os.chmod(env_path, 0o644)

    chowns = []
    # A distinct simulated owner proves the rewrite restores the existing file's
    # owner instead of just retaining the writer's own identity.
    monkeypatch.setattr(utils_files, "preserve_file_owner", lambda _p: (1234, 5678))
    monkeypatch.setattr(utils_files.os, "fchown", lambda fd, uid, gid: chowns.append((uid, gid)))

    config._write_env_lines(env_path, ["NEW=2\n"], preserve_mode=False)

    rewritten = env_path.stat()
    assert env_path.read_text(encoding="utf-8") == "NEW=2\n"
    assert rewritten.st_mode & 0o777 == 0o600
    assert chowns == [(1234, 5678)]

    os.chmod(env_path, 0o640)
    config._write_env_lines(env_path, ["NEW=3\n"], preserve_mode=True)
    assert env_path.stat().st_mode & 0o777 == 0o640

    new_path = tmp_path / "new.env"
    config._write_env_lines(new_path, ["TOKEN=x\n"], preserve_mode=True)
    assert new_path.stat().st_mode & 0o777 == 0o600


def test_incomplete_content_stays_private_and_metadata_lands_before_replace(
    tmp_path: Path, monkeypatch,
) -> None:
    """The temp stays 0600 while writing; owner/mode are on it at replacement."""
    target = tmp_path / "config.yaml"
    target.write_text("old\n", encoding="utf-8")
    os.chmod(target, 0o640)

    events: list[tuple] = []
    modes_during_write: list[int] = []

    monkeypatch.setattr(utils_files, "preserve_file_owner", lambda _p: (1234, 5678))
    monkeypatch.setattr(
        utils_files.os, "fchown", lambda fd, uid, gid: events.append(("fchown", uid, gid))
    )
    real_fchmod = os.fchmod

    def spying_fchmod(fd: int, mode: int) -> None:
        events.append(("fchmod", mode))
        real_fchmod(fd, mode)

    monkeypatch.setattr(utils_files.os, "fchmod", spying_fchmod)
    real_replace = utils_files.atomic_replace

    def spying_replace(tmp, dst):
        events.append(("replace", stat.S_IMODE(os.stat(tmp).st_mode)))
        return real_replace(tmp, dst)

    monkeypatch.setattr(utils_files, "atomic_replace", spying_replace)

    def writer(f) -> None:
        modes_during_write.append(stat.S_IMODE(os.fstat(f.fileno()).st_mode))
        f.write("new\n")
        modes_during_write.append(stat.S_IMODE(os.fstat(f.fileno()).st_mode))

    utils_files._atomic_write(target, writer, prefix=".tmp_", mode=0o640, preserve_owner=True)

    assert modes_during_write == [0o600, 0o600]  # never readable at the final mode while incomplete
    assert events == [("fchown", 1234, 5678), ("fchmod", 0o640), ("replace", 0o640)]
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_metadata_is_restored_after_replace_when_descriptor_calls_are_unavailable(
    tmp_path: Path, monkeypatch,
) -> None:
    """Windows/no-fchown fallback: the staged file is fixed up after publication."""
    target = tmp_path / "config.yaml"
    target.write_text("old\n", encoding="utf-8")
    os.chmod(target, 0o640)

    chown_calls: list[tuple] = []

    monkeypatch.setattr(utils_files, "preserve_file_owner", lambda _p: (1234, 5678))

    def unavailable(*_args, **_kwargs):
        raise OSError("descriptor metadata call unavailable")

    monkeypatch.setattr(utils_files.os, "fchown", unavailable)
    monkeypatch.setattr(utils_files.os, "fchmod", unavailable)
    monkeypatch.setattr(
        utils_files.os, "chown", lambda path, uid, gid: chown_calls.append((Path(path), uid, gid))
    )

    utils_files.atomic_write_text(target, "new\n", preserve_mode=True)

    assert target.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert chown_calls == [(target, 1234, 5678)]
