import json
import os
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from hermes_upgrade.engine.home import discover
from hermes_upgrade.preflight import liveness, process


@pytest.mark.parametrize("publisher", ["0.22.0", "0.22.2", "1.0.2"])
def test_host_protocol_one(tmp_path: Path, publisher: str, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "locks"
    directory.mkdir()
    root = tmp_path / "install"
    root.mkdir()
    inst = discover(root)
    path = directory / "host-serve.json"
    birth = process.inspect(os.getpid())
    assert birth
    # v0.22.0:gateway/host_rendezvous.py:107-121 (also v0.22.1)
    record = dict(
        role="serve",
        home=str(root),
        pid=os.getpid(),
        createTime=birth.epoch,
        startTime=birth.fingerprint,
        protocolVersion=1,
        host="127.0.0.1",
        port=9000,
        tokenFingerprint="abcd",
        profiles=["default"],
        updatedAt="2026-01-01T00:00:00Z",
    )
    if publisher != "0.22.0":
        # v0.22.2:gateway/host_rendezvous.py:115-127; v1.0.2:gateway/host_rendezvous.py:118-128
        record["bootEpoch"] = "boot:1234"
        monkeypatch.setattr(process, "_epoch_parts", lambda: ("boot", "1234"))
    path.write_text(json.dumps(record))
    assert [p.code for p in liveness.check(inst)] == ["hermes-active"]
    if publisher != "0.22.0":
        monkeypatch.setattr(process, "_epoch_parts", lambda: ("", ""))
        assert [p.code for p in liveness.check(inst)] == ["liveness-inconclusive"]
        monkeypatch.setattr(process, "_epoch_parts", lambda: ("different", "1234"))
        assert not liveness.check(inst)


def test_update_delegate_and_age(tmp_path: Path) -> None:
    path = tmp_path / ".hermes-update-in-progress"
    birth = process.inspect(os.getpid())
    assert birth
    inst = discover(tmp_path)
    path.write_text(f"{os.getpid()}\n1\n")
    assert not liveness.check(inst)
    path.write_text(f"{os.getpid()}\n1\nct:1\ndelegate:{os.getpid()} ct:{birth.epoch:.3f}\n")
    assert [p.code for p in liveness.check(inst)] == ["hermes-active"]


def test_active_session_and_inspection_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "runtime"
    folder.mkdir()
    path = folder / "active_sessions.json"
    inst = discover(tmp_path)
    birth = process.inspect(os.getpid())
    assert birth
    path.write_text(json.dumps({"entries": [{"pid": os.getpid(), "process_start_time": birth.epoch}]}))
    assert [p.code for p in liveness.check(inst)] == ["hermes-active"]

    def denied(pid: int, **kwargs: object) -> None:
        raise PermissionError(pid)

    monkeypatch.setattr(process, "inspect", denied)
    assert [p.code for p in liveness.check(inst)] == ["liveness-inconclusive"]


def test_execution_store_and_sidecars(tmp_path: Path) -> None:
    path = tmp_path / "cron/executions.db"
    path.parent.mkdir()
    birth = process.inspect(os.getpid())
    assert birth
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("create table executions(status,pid,process_started_at)")
        db.execute("insert into executions values(?,?,?)", ("running", os.getpid(), birth.fingerprint))
    before = path.read_bytes()
    inst = discover(tmp_path)
    assert [p.code for p in liveness.check(inst)] == ["hermes-active"]
    wal = Path(f"{path}-wal")
    wal.write_bytes(b"unknown journal")
    assert [p.code for p in liveness.check(inst)] == ["liveness-inconclusive"]
    assert path.read_bytes() == before and wal.read_bytes() == b"unknown journal"
    assert set(path.parent.iterdir()) == {path, wal}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symbolic link")
def test_unprobeable_lock(tmp_path: Path) -> None:
    path = tmp_path / "gateway.lock"
    path.symlink_to(tmp_path / "missing")
    assert [p.code for p in liveness.check(discover(tmp_path))] == ["liveness-inconclusive"]
    assert path.is_symlink() and not path.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symbolic link")
def test_linked_store_sidecars(tmp_path: Path) -> None:
    from hermes_upgrade.preflight import space

    home = tmp_path / "installation"
    home.mkdir()
    db = tmp_path / "external.sqlite3"
    db.write_bytes(b"abc")
    Path(f"{db}-wal").write_bytes(b"01234567")
    (home / "state.db").symlink_to(db)
    inst = discover(home)
    assert space.estimate(inst) == 22
    (problem,) = liveness.check(inst)
    assert problem.code == "liveness-inconclusive" and "uncheckpointed" in problem.message


def test_dashboard_heartbeat_timeout(tmp_path: Path) -> None:
    path = tmp_path / "state/dashboard_clients.heartbeat"
    path.parent.mkdir()
    path.touch()
    (tmp_path / "config.yaml").write_text("scale_to_zero:\n  idle_timeout_minutes: 10\n")
    now = time.time()
    os.utime(path, (now - 500, now - 500))
    assert liveness.check(discover(tmp_path))
    os.utime(path, (now - 601, now - 601))
    assert not liveness.check(discover(tmp_path))
