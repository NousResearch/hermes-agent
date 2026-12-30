"""``process_account``: whose process it is, judged by its user ids and by how its program was started."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from hermes_cli import process_identity

ME = os.geteuid() if hasattr(os, "geteuid") else 0
WAIT = "echo up; read line"


@pytest.fixture
def start():
    """Start a shell that says ``up`` and waits."""
    procs = []

    def _start(program: str | None = None, script: str = WAIT) -> subprocess.Popen:
        proc = subprocess.Popen([program or shutil.which("sh"), "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        procs.append(proc)
        assert proc.stdout.readline().strip() == "up"
        return proc

    yield _start
    for proc in procs:
        proc.kill()
        proc.communicate()


def _record(secure: int | None, bits: int = 64) -> bytes:
    """What Linux keeps in ``/proc/<pid>/auxv``, in its order; ``secure=None`` leaves that entry out."""
    entries = [(33, 0x7FFE1000), (16, 0xBFEBFBFF), (6, 4096), (17, 100), (3, 0x400040), (4, 56 if bits == 64 else 32),
               (5, 13), (7, 0), (8, 0), (9, 0x401000), (11, ME), (12, ME), (13, ME), (14, ME), (23, secure),
               (25, 0x7FFE0B29), (31, 0x7FFE0FF0), (15, 0x7FFE0B39), (0, 0)]
    return b"".join(struct.pack("=QQ" if bits == 64 else "=II", *entry) for entry in entries if entry[1] is not None)


def _answer(monkeypatch, pid: int, record: bytes | OSError) -> None:
    """Reading the start record of *pid* gives *record*; a test runner cannot start such a program itself."""
    real = Path.read_bytes

    def read_bytes(self):
        if str(self) != f"/proc/{pid}/auxv":
            return real(self)
        if isinstance(record, OSError):
            raise record
        return record

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


def _ids(monkeypatch, *ids: int) -> None:
    monkeypatch.setattr(psutil.Process, "uids", lambda self: SimpleNamespace(real=ids[0], effective=ids[1], saved=ids[2]))


@pytest.mark.platforms("posix")
def test_ordinary_process_of_this_account_is_its_own(start):
    assert process_identity.process_account(start().pid) == "own"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("bits", [64, 32])
@pytest.mark.parametrize("secure, account", [(0, "own"), (1, "set_id")], ids=["ordinary", "set_user_id"])
def test_start_record_tells_how_the_program_was_started(start, monkeypatch, bits, secure, account):
    pid = start().pid
    _answer(monkeypatch, pid, _record(secure, bits))
    assert process_identity.process_account(pid) == account


@pytest.mark.platforms("linux")
def test_replaced_program_file_does_not_change_the_answer(start, tmp_path, monkeypatch):
    """A package upgrade clears the mode of the old file and deletes it while the program still runs."""
    program = shutil.copy(shutil.which("sh"), tmp_path / "program")
    os.chmod(program, 0o4755)
    pid = start(program).pid
    _answer(monkeypatch, pid, _record(1))
    assert process_identity.process_account(pid) == "set_id"
    os.chmod(program, 0o600)
    os.unlink(program)
    assert process_identity.process_account(pid) == "set_id"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("uid, account", [(0, "unknown"), (1000, "own")], ids=["root", "ordinary_account"])
@pytest.mark.parametrize("record", [
    PermissionError(13, "Permission denied"), FileNotFoundError(2, "No such file or directory"), b"",
    _record(0)[:7 * 16 + 5], _record(0)[:-16], _record(None), _record(0, 32)[:-8], _record(None, 32),
], ids=["denied", "missing", "empty", "cut_short", "no_end", "no_secure_entry", "no_end_32", "no_secure_entry_32"])
def test_unreadable_or_incomplete_start_record(start, monkeypatch, record, uid, account):
    pid = start().pid
    _answer(monkeypatch, pid, record)
    _ids(monkeypatch, uid, uid, uid)
    monkeypatch.setattr(os, "geteuid", lambda: uid)
    assert process_identity.process_account(pid) == account


@pytest.mark.platforms("linux")
def test_program_that_changes_during_the_check_is_unknown(start, monkeypatch):
    proc = start(script=f"echo up; read line; exec sh -c '{WAIT}'")
    real = psutil.Process.uids

    def uids(self):
        proc.stdin.write("\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "up"
        return real(self)

    monkeypatch.setattr(psutil.Process, "uids", uids)
    assert process_identity.process_account(proc.pid) == "unknown"
    monkeypatch.undo()
    assert process_identity.process_account(proc.pid) == "own"


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("mode, account", [(0o755, "own"), (0o4755, "set_id"), (0o2755, "set_id")],
                         ids=["ordinary", "set_user_id", "set_group_id"])
def test_mode_of_the_reported_program_file_counts(start, monkeypatch, mode, account):
    pid = start().pid
    program, real = psutil.Process(pid).exe(), os.stat
    monkeypatch.setattr(process_identity.os, "stat", lambda path, *args, **kw: (
        SimpleNamespace(st_dev=1, st_ino=1, st_mode=mode) if path == program else real(path, *args, **kw)))
    assert process_identity.process_account(pid) == account


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("differing", [(0, 1, 2), (0,), (1,), (2,)], ids=["all", "real", "effective", "saved"])
def test_every_user_id_counts(start, monkeypatch, differing):
    _ids(monkeypatch, *(ME + 1 if i in differing else ME for i in range(3)))
    assert process_identity.process_account(start().pid) == "other"


@pytest.mark.platforms("posix")
def test_unreadable_user_ids_are_unknown(start, monkeypatch):
    def denied(self):
        raise psutil.AccessDenied(self.pid)

    monkeypatch.setattr(psutil.Process, "uids", denied)
    assert process_identity.process_account(start().pid) == "unknown"


@pytest.mark.platforms("posix")
def test_exited_process_is_gone():
    proc = subprocess.Popen([sys.executable, "-c", ""], stdout=subprocess.PIPE)
    proc.stdout.read()
    deadline = time.monotonic() + 10
    while (account := process_identity.process_account(proc.pid)) != "gone" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert account == "gone", "exited, not collected by its parent yet"
    proc.communicate()
    assert process_identity.process_account(proc.pid) == "gone"
