"""``.env`` rewrites keep incomplete content private and preserve the original owner."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

import utils.files as files
from hermes_cli import config

pytestmark = pytest.mark.platforms("posix")


@pytest.mark.parametrize("preserve_mode", [True, False])
def test_new_env_is_private(tmp_path: Path, monkeypatch, preserve_mode: bool) -> None:
    target = tmp_path / ".env"
    monkeypatch.setattr(files.os, "fchown", lambda *_: pytest.fail("no owner to restore"))
    monkeypatch.setattr(files.os, "chown", lambda *_: pytest.fail("no owner to restore"))
    config._write_env_lines(target, ["KEY=new\n"], preserve_mode=preserve_mode)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


@pytest.fixture
def partial_writes(monkeypatch):
    """Flush part of the actual .env write; leave the rest buffered until the writer flushes."""
    real_fdopen = os.fdopen
    partial = []

    def observe_open(fd, *args, **kwargs):
        stream = real_fdopen(fd, *args, **kwargs)
        write = stream.write

        def write_in_parts(text):
            count = write(text[:2])
            stream.flush()
            partial.append(os.fstat(fd))
            return count + write(text[2:])

        monkeypatch.setattr(stream, "write", write_in_parts)
        return stream

    monkeypatch.setattr(files.os, "fdopen", observe_open)
    return partial


@pytest.mark.parametrize("preserve_mode, failure", [
    (False, None), (True, None), (True, "fchmod"), (True, "fchown"), (True, "both_chowns"),
])
def test_env_metadata_during_write_and_at_publication(
    tmp_path: Path, monkeypatch, partial_writes, preserve_mode: bool, failure: str | None,
) -> None:
    target = tmp_path / ".env"
    target.write_bytes(b"KEY=old\n")
    target.chmod(0o640)
    payload = b"KEY=new\n"
    expected_mode = 0o640 if preserve_mode else 0o600
    owner = (os.geteuid() + 1, os.getegid() + 1)
    deferred_owner = failure in ("fchown", "both_chowns")
    real_fchmod, real_replace = os.fchmod, files.atomic_replace
    # Track simulated ownership by inode: a call on the wrong descriptor must not pass.
    owners = {}
    events = []

    def fchown(fd, uid, gid):
        staged = os.fstat(fd)
        assert staged.st_size == len(payload)
        assert stat.S_IMODE(staged.st_mode) == 0o600
        if deferred_owner:
            raise PermissionError("cannot set owner by fd")
        owners[staged.st_ino] = (uid, gid)

    def fchmod(fd, mode):
        assert owners[os.fstat(fd).st_ino] == owner
        if failure == "fchmod":
            raise OSError("cannot set mode by fd")
        real_fchmod(fd, mode)

    def replace(tmp, dst):
        assert Path(dst) == target and target.read_bytes() == b"KEY=old\n"
        staged = Path(tmp).stat()
        partial, = partial_writes
        assert partial.st_ino == staged.st_ino and partial.st_size == 2
        assert stat.S_IMODE(partial.st_mode) == 0o600
        assert Path(tmp).read_bytes() == payload
        assert owners.get(staged.st_ino) == (None if deferred_owner else owner)
        assert stat.S_IMODE(staged.st_mode) == (0o600 if failure else expected_mode)
        result = real_replace(tmp, dst)
        events.append("published")
        return result

    def chown(path, uid, gid):
        assert deferred_owner and events == ["published"]
        assert Path(path) == target and target.read_bytes() == payload
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        events.append("chown")
        if failure == "both_chowns":
            raise PermissionError("cannot restore owner by path either")
        owners[target.stat().st_ino] = (uid, gid)

    monkeypatch.setattr(files, "preserve_file_owner", lambda path: owner if path == target else None)
    monkeypatch.setattr(files.os, "fchown", fchown)
    monkeypatch.setattr(files.os, "fchmod", fchmod)
    monkeypatch.setattr(files.os, "chown", chown)
    monkeypatch.setattr(files, "atomic_replace", replace)

    config._write_env_lines(target, ["KEY=new\n"], preserve_mode=preserve_mode)

    assert events == (["published", "chown"] if deferred_owner else ["published"])
    final = target.stat()
    assert target.read_bytes() == payload
    if failure == "both_chowns":
        assert stat.S_IMODE(final.st_mode) == 0o600  # never grant access to the wrong group
    else:
        assert owners[final.st_ino] == owner
        assert stat.S_IMODE(final.st_mode) == expected_mode
