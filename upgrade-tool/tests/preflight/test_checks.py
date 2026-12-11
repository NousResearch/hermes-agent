import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from hermes_upgrade.engine.home import discover
from hermes_upgrade.preflight import capabilities, check_all, liveness, process, space

CAPS = frozenset({"json", "fts5", "trigram", "writable-schema"})


def snapshot(root: Path) -> dict[str, tuple[int, str] | None]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
        if p.is_file()
        else None
        for p in root.rglob("*")
    }


@contextmanager
def child(code: str, *args: str) -> Iterator[int]:
    with subprocess.Popen(
        [sys.executable, "-c", code + ";print(1,flush=True);input()", *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as p:
        try:
            assert p.stdout and p.stdout.readline().strip() == b"1"
            yield p.pid
        finally:
            p.kill()
            p.wait()


def test_gateway_incarnations(tmp_path: Path) -> None:
    profile = tmp_path / "profiles/a"
    profile.mkdir(parents=True)
    inst = discover(tmp_path)
    path = profile / "gateway.pid"
    with child("import sys") as pid:
        actual = process.inspect(pid)
        assert actual
        if sys.platform in {"linux", "android"}:
            # Read the kernel clock independently, rather than constructing fixtures from the matcher.
            ticks = int(Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[19])
            assert actual.fingerprint == ticks
        # v2026.8.3:gateway/status.py:569-580
        record = dict(
            pid=pid,
            kind="hermes-gateway",
            argv=["hermes"],
            start_time=actual.fingerprint,
            hermes_home=str(profile),
        )
        path.write_text(json.dumps(record))
        before = snapshot(tmp_path)
        assert [p.paths for p in liveness.check(inst)] == [(str(path),)]
        assert snapshot(tmp_path) == before
        path.write_text(json.dumps(record | {"start_time": actual.fingerprint + 1000}))
        assert not liveness.check(inst)
    path.write_text(json.dumps(record))
    assert not liveness.check(inst)


@pytest.mark.parametrize(
    "holder",
    [
        pytest.param(
            "import fcntl;fcntl.flock(f,fcntl.LOCK_EX)",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock"),
        ),
        pytest.param(
            "import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)",
            marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows byte lock"),
        ),
    ],
)
def test_existing_lock(tmp_path: Path, holder: str) -> None:
    path = tmp_path / "cron/.tick.lock"
    path.parent.mkdir()
    path.touch()
    inst = discover(tmp_path)
    before = snapshot(tmp_path)
    with child("import sys;f=open(sys.argv[1],'r+b');" + holder, str(path)):
        assert [p.code for p in liveness.check(inst)] == ["lock-held"]
    assert snapshot(tmp_path) == before
    assert not liveness.check(inst)
    with child("import sys;f=open(sys.argv[1],'r+b');" + holder, str(path)):
        pass
    assert snapshot(tmp_path) == before


def test_external_checkout_lease(tmp_path: Path) -> None:
    home = tmp_path / "home"
    stamp = home / "installs/checkout/inputs/.project-root"
    stamp.parent.mkdir(parents=True)
    common = tmp_path / "git-common"
    worktree_git = common / "worktrees/test"
    worktree_git.mkdir(parents=True)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    stamp.write_text(str(checkout))
    (checkout / ".git").write_text(f"gitdir: {worktree_git}")
    (worktree_git / "commondir").write_text("../..")
    lock = common / "hermes-update.lock"
    lock.touch()
    before = snapshot(tmp_path)
    inst = discover(home)
    # Last Windows checkout slot, not byte zero.
    holder = (
        "import msvcrt;f.seek((1<<20)+16);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)"
        if sys.platform == "win32" else "import fcntl;fcntl.flock(f,fcntl.LOCK_EX)"
    )
    with child("import sys;f=open(sys.argv[1],'r+b');" + holder, str(lock)):
        assert [p.paths for p in liveness.check(inst)] == [(str(lock),)]
    assert not liveness.check(inst)
    assert before == snapshot(tmp_path)


def test_inconclusive_and_override(tmp_path: Path) -> None:
    inst = discover(tmp_path)
    (tmp_path / "gateway.pid").write_text("???")
    before = snapshot(tmp_path)
    problems = check_all(inst, required_capabilities=CAPS, assume_stopped=False)
    assert [(p.code, p.overridable_by) for p in problems] == [("liveness-inconclusive", "--assume-stopped")]
    assert not check_all(inst, required_capabilities=CAPS, assume_stopped=True)
    assert before == snapshot(tmp_path)


@pytest.mark.parametrize("missing", sorted(CAPS))
def test_capabilities(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    assert not capabilities.check(CAPS)
    monkeypatch.setattr(capabilities, "_probe", lambda name: name != missing)
    (problem,) = capabilities.check(CAPS)
    assert missing in problem.message and problem.overridable_by is None


def test_space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [
        "config.yaml",
        ".env",
        "auth.json",
        "sessions/sessions.json",
        "cron/output/x",
        "profiles/p/board/x.sqlite3",
        "profiles/p/board/x.sqlite3-wal",
        "state.db",
        "state.db-journal",
        "state.db-shm",
        ".upgrade/backup/state.db",
    ]:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"0" * 10)
    inst = discover(tmp_path)
    before = snapshot(tmp_path)
    assert space.estimate(inst) == 150
    monkeypatch.setattr(space, "_free", lambda path: 164 if path == tmp_path / ".upgrade" else 0)
    assert space.check(inst, 150)
    monkeypatch.setattr(space, "_free", lambda path: 165)
    assert not space.check(inst, 150)
    assert before == snapshot(tmp_path)


def test_heartbeat(tmp_path: Path) -> None:
    p = tmp_path / "cron/ticker_heartbeat"
    p.parent.mkdir()
    inst = discover(tmp_path)
    p.write_text(str(time.time()))
    assert liveness.check(inst)
    p.write_text(str(time.time() - 300))
    assert not liveness.check(inst)
