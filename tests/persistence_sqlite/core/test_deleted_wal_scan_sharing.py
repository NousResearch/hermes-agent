"""The Linux deleted-WAL holder scan shares one ``/proc`` walk between concurrent opens without ever answering a
caller from a walk that started before it arrived, and does not depend on the process's working directory."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from persistence.sqlite._state import dbfile
from persistence.sqlite._state.dbfile import iter_deleted_sqlite_sidecar_holders

pytestmark = pytest.mark.platforms("linux")  # the /proc walk is Linux-only


@pytest.fixture
def scan(monkeypatch):
    fresh = dbfile._ProcFdScan()
    monkeypatch.setattr(dbfile, "_PROC_FD_SCAN", fresh)
    return fresh


def _in_threads(count, target):
    threads = [threading.Thread(target=target, args=(index,)) for index in range(count)]
    for thread in threads:
        thread.start()
    return threads


def _wait_until(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_late_callers_share_the_next_walk_and_see_a_holder_the_running_walk_missed(tmp_path, scan, monkeypatch):
    """The first walk has passed the holder before the others arrive: its result must not answer them."""
    real_walk, walks = dbfile._iter_proc_fd_targets, []
    walking, release = threading.Event(), threading.Event()

    def walk():
        walks.append(None)
        if len(walks) == 1:
            entries = list(real_walk())
            walking.set()
            assert release.wait(10)
            return iter(entries)
        return real_walk()

    monkeypatch.setattr(dbfile, "_iter_proc_fd_targets", walk)
    paths = [tmp_path / f"{index}.db" for index in range(9)]
    found = {}

    def scan_one(index):
        found[index] = iter_deleted_sqlite_sidecar_holders(paths[index])

    first = _in_threads(1, scan_one)
    assert walking.wait(10)
    lost = Path(f"{paths[5]}-wal")
    with lost.open("wb"):  # health: allow HX014 -- the held descriptor is the subject
        lost.unlink()
        arrived = []
        wait = scan._cond.wait
        monkeypatch.setattr(scan._cond, "wait", lambda *a: (arrived.append(None), wait(*a))[1])
        late = [threading.Thread(target=scan_one, args=(index,)) for index in range(1, 9)]
        for thread in late:
            thread.start()
        _wait_until(lambda: len(arrived) >= 8)
        release.set()
        for thread in first + late:
            thread.join(10)
    assert len(walks) == 2
    assert [index for index, holders in found.items() if holders] == [5]
    assert found[5] == [(os.getpid(), f"{lost} (deleted)")]


def test_a_finished_walk_never_answers_a_later_call(tmp_path, scan):
    path = tmp_path / "state.db"
    wal = Path(f"{path}-wal")
    with wal.open("wb"):
        assert iter_deleted_sqlite_sidecar_holders(path) == []
        wal.unlink()
        assert iter_deleted_sqlite_sidecar_holders(path)
    assert iter_deleted_sqlite_sidecar_holders(path) == []


def test_waiters_walk_again_after_a_walk_that_raised(tmp_path, scan, monkeypatch):
    real_walk, walks = dbfile._iter_proc_fd_targets, []
    walking, release = threading.Event(), threading.Event()

    def walk():
        walks.append(None)
        if len(walks) == 1:
            walking.set()
            assert release.wait(10)
            raise OSError("proc went away")
        return real_walk()

    monkeypatch.setattr(dbfile, "_iter_proc_fd_targets", walk)
    path = tmp_path / "state.db"
    wal = Path(f"{path}-wal")
    found = {}
    with wal.open("wb"):
        wal.unlink()
        threads = _in_threads(1, lambda index: found.update({"first": iter_deleted_sqlite_sidecar_holders(path)}))
        assert walking.wait(10)
        threads += _in_threads(1, lambda index: found.update({"second": iter_deleted_sqlite_sidecar_holders(path)}))
        release.set()
        for thread in threads:
            thread.join(10)
    assert found["first"] == []  # the failed scan keeps failing open for its own caller only
    assert found["second"]


def test_a_descriptor_number_reused_since_the_walk_is_not_a_holder(tmp_path, scan, monkeypatch):
    path = tmp_path / "state.db"
    other = tmp_path / "other"
    with other.open("wb") as handle:
        monkeypatch.setattr(dbfile, "_iter_proc_fd_targets", lambda: iter(
            [(os.getpid(), f"{path}-wal (deleted)", f"/proc/self/fd/{handle.fileno()}")]))
        assert iter_deleted_sqlite_sidecar_holders(path) == []


_NO_CWD = """
import os, sqlite3, sys, tempfile
from pathlib import Path
from persistence.sqlite._state.dbfile import refuse_deleted_wal_generation
from persistence.sqlite._state.errors import DeletedWalGenerationError
path = Path(sys.argv[1])
socket_like = os.pipe()  # a descriptor whose /proc target is not a path
writer = sqlite3.connect(path)
writer.execute("PRAGMA journal_mode=WAL"); writer.execute("CREATE TABLE t (v)"); writer.commit()
for suffix in ("-wal", "-shm"):
    os.unlink(f"{path}{suffix}")
gone = tempfile.mkdtemp(); os.chdir(gone); os.rmdir(gone)
try:
    refuse_deleted_wal_generation(path)
except DeletedWalGenerationError:
    print("refused")
"""

_FORKED = """
import os, sys
from persistence.sqlite._state import dbfile
dbfile.iter_deleted_sqlite_sidecar_holders(sys.argv[1])
scan = dbfile._PROC_FD_SCAN
with scan._cond:
    scan._walking = True
    pid = os.fork()
    if pid == 0:
        dbfile.iter_deleted_sqlite_sidecar_holders(sys.argv[1])
        os._exit(7)
print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""


def _run(script, path):
    env = {**os.environ, "HERMES_HOME": str(path.parent)}
    return subprocess.run([sys.executable, "-c", script, str(path)], env=env, capture_output=True, text=True, check=False,
                          timeout=60, cwd=Path(__file__).resolve().parents[3])


def test_the_open_guard_refuses_a_deleted_wal_when_the_working_directory_is_gone(tmp_path):
    """Resolving every socket target against the cwd raised there, and the scan then failed open."""
    done = _run(_NO_CWD, tmp_path / "state.db")
    assert done.stdout.split() == ["refused"], done.stderr


def test_a_child_forked_during_a_walk_can_scan(tmp_path):
    done = _run(_FORKED, tmp_path / "state.db")
    assert done.stdout.split() == ["7"], done.stderr
