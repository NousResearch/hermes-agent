import os
import sqlite3
import struct
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import pytest
from test_checks import child, snapshot

from hermes_upgrade.engine.home import discover
from hermes_upgrade.preflight import liveness


@pytest.mark.parametrize("mode", ["wal", "delete"])
def test_open_store(tmp_path: Path, mode: str) -> None:
    db = tmp_path / "profiles/a/kanban/boards/main/project.sqlite3"
    db.parent.mkdir(parents=True)
    code = (
        "import sqlite3,sys; c=sqlite3.connect(sys.argv[1],autocommit=True);"
        f"c.execute('pragma journal_mode={mode}');c.execute('create table data(x)');"
        + (
            "c.execute('begin immediate')"
            if mode == "delete"
            else "c.execute('select * from data').fetchall()"
        )
    )
    inst = discover(tmp_path)
    with child(code, str(db)) as pid:
        before = snapshot(tmp_path)
        issues = liveness.check(inst)
        assert issues and all(
            p.code == "store-open" and p.overridable_by == "--assume-stopped" for p in issues
        )
        if sys.platform != "win32":
            assert all(str(pid) in p.message for p in issues)
            if mode == "wal":
                assert any(str(db) + "-shm" in p.paths for p in issues)
            from hermes_upgrade.preflight.stores import query

            with db.open("rb") as f:
                main = [
                    query(f.fileno(), off, n)
                    for off, n in ((0x40000000, 1), (0x40000001, 1), (0x40000002, 510))
                ]
            print(mode, "pending/reserved/shared:", main)
            if mode == "wal":
                with Path(str(db) + "-shm").open("rb") as f:
                    print("wal DMS:", query(f.fileno(), 128, 1))
        assert snapshot(tmp_path) == before
    before = snapshot(tmp_path)
    assert not liveness.check(inst)
    assert snapshot(tmp_path) == before
    if mode == "delete":
        assert not Path(str(db) + "-shm").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX F_GETLK")
def test_process_and_description_locks(tmp_path: Path) -> None:
    import fcntl

    from hermes_upgrade.preflight import stores

    p = tmp_path / "example.db"
    p.touch()
    with p.open("rb") as f:
        first = 0x40000002
        fcntl.lockf(f, fcntl.LOCK_SH, 510, first)
        raw = stores.query(f.fileno(), first, 510)
        print("own POSIX", raw)
        assert raw[0] == fcntl.F_UNLCK
        fcntl.lockf(f, fcntl.LOCK_UN, 510, first)
        if sys.platform == "linux":
            for path, offset, length in [(p, first, 510), (Path(str(p) + "-shm"), 128, 1)]:
                path.touch()
                request = struct.pack("@hhqqi0q", fcntl.F_RDLCK, 0, offset, length, 0)
                # Linux UAPI asm-generic/fcntl.h: x86_64/aarch64 SETLK for OFD is 37.
                # Standalone Python built with old headers can omit the name even on
                # recent kernels. The probe itself only needs F_GETLK.
                setlk = getattr(fcntl, "F_OFD_SETLK", 37)
                code = f"import fcntl,sys;f=open(sys.argv[1],'rb');fcntl.fcntl(f,{setlk},{request!r})"
                with child(code, str(path)), path.open("rb") as probe:
                    raw = stores.query(probe.fileno(), offset, length)
                    print("OFD", offset, raw)
                    assert raw == (fcntl.F_RDLCK, -1)


@pytest.mark.usefixtures('symlinks')
def test_shm_symlink(tmp_path: Path) -> None:
    db = tmp_path / "board.db"
    db.touch()
    target = tmp_path / "not-shm"
    target.touch()
    shm = Path(str(db) + "-shm")
    shm.symlink_to(target)
    before = snapshot(tmp_path)
    (problem,) = liveness.check(discover(tmp_path))
    assert problem.code == "liveness-inconclusive" and problem.paths == (str(shm),)
    assert before == snapshot(tmp_path) and shm.resolve() == target.resolve()


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 0)() == 0,
    reason="requires unprivileged POSIX permissions",
)
def test_unreadable_shm(tmp_path: Path) -> None:
    db = tmp_path / "board.db"
    db.touch()
    shm = Path(str(db) + "-shm")
    shm.touch()
    before = snapshot(tmp_path)
    shm.chmod(0)
    try:
        (problem,) = liveness.check(discover(tmp_path))
        assert problem.code == "liveness-inconclusive" and problem.paths == (str(shm),)
        assert shm.stat().st_mode & 0o777 == 0
    finally:
        shm.chmod(0o600)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("stale", [False, True])
def test_killed_writer_wal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: bool) -> None:
    home = tmp_path / "home"
    home.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    db = home / "state.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE gateway_heartbeats(pid,started_at,host)")
    code = (
        "import sqlite3,os,sys,time;c=sqlite3.connect(sys.argv[1],autocommit=True);"
        "c.execute('pragma journal_mode=wal');c.execute('pragma wal_autocheckpoint=0');"
        "c.execute('insert into gateway_heartbeats values(?,?,?)',"
        "(int(sys.argv[2]) or os.getpid(),time.time(),"
        "os.uname().nodename if hasattr(os,'uname') else 'host'))"
    )
    with child(code, str(db), str(0 if stale else os.getpid())):
        pass
    assert Path(str(db) + "-wal").stat().st_size > 32
    before = snapshot(tmp_path)
    problems = liveness.check(discover(home))
    if stale:
        assert not problems
    else:
        (problem,) = problems
        assert problem.code == "liveness-inconclusive" and "lacks its birth time" in problem.message
    assert snapshot(tmp_path) == before and not list(scratch.iterdir())
