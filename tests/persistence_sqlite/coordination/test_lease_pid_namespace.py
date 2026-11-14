"""PID-namespace qualification for state.db lock/lease holder probes.

A ``pid=<n>`` holder is namespace-relative: a sibling sharing one ``state.db``
from another PID namespace (gateway + webui containers on one volume) reads as
dead to a namespace-blind probe, so its live lease/lock must not be reclaimed.
The local namespace is pinned so the invariants hold on every host.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import psutil
import pytest

from persistence.sqlite._state import common as state_common
import process_identity
from agent.compaction.conversation_compression import _compression_lock_holder
from process_identity import LocalPidNamespace
from persistence.sqlite.conversation._store.sessions import create_session

_OURS, _SIBLING = "111", "222"


@pytest.fixture(autouse=True)
def _pinned_namespace(monkeypatch):
    monkeypatch.setattr(process_identity, "_LOCAL_PID_NS", process_identity.LocalPidNamespace(_OURS, True))


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=30)
    assert not psutil.pid_exists(proc.pid), "reaped pid unexpectedly reused"
    return proc.pid


def test_turn_lease_of_sibling_namespace_is_not_stolen(backend, scope_a) -> None:
    """The sibling's turn is still in flight; a dead local reading must not
    end it early. The lease releases at TTL."""
    store = backend.open(scope_a)
    db = store.holder()
    leases = store.coordination
    create_session(db, "shared", source="test")

    sibling = f"pid={_dead_pid()}:pidns={_SIBLING}:turn=webui-turn:platform=webui"
    assert leases.try_acquire_turn_lease(session_id="shared", holder=sibling, ttl_seconds=0.3) is True

    contender = f"pid={os.getpid()}:pidns={_OURS}:turn=gw-turn:platform=cli"
    assert leases.try_acquire_turn_lease(session_id="shared", holder=contender, ttl_seconds=300) is False

    time.sleep(0.4)  # health: allow HX013 -- the sibling lease's TTL expiring on the wall clock is what frees it
    assert leases.try_acquire_turn_lease(session_id="shared", holder=contender, ttl_seconds=300) is True

    # Unstamped (pre-upgrade) TTL holder: STRICT — never probed, defers to TTL.
    create_session(db, "legacy", source="test")
    legacy = f"pid={_dead_pid()}:turn=old:platform=x"
    assert leases.try_acquire_turn_lease(session_id="legacy", holder=legacy, ttl_seconds=300) is True
    assert leases.try_acquire_turn_lease(session_id="legacy", holder=contender, ttl_seconds=300) is False


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("pid_text", [
    str(2 ** 70),  # past the C int range
    "1e309",  # a float that parses as inf
    "[" * 1990 + "0" + "]" * 1990,  # fits the 4096-byte read; exhausts the JSON decoder's recursion on 3.11
], ids=["huge-int", "inf", "deep-nesting"])
def test_held_flock_with_an_out_of_range_holder_pid_defers(tmp_path, pid_text) -> None:
    """A malformed holder record is indeterminate: the timed-out acquire defers instead of raising."""
    import fcntl

    lock_path = tmp_path / "state.db.lock"
    with open(lock_path, "w+b") as holder, open(lock_path, "a+b") as contender:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        holder.write(f'{{"pid": {pid_text}, "pidns": {json.dumps(_OURS)}, "start_ticks": 1}}'.encode())
        holder.flush()

        acquired, handle = state_common._acquire_db_flock(str(lock_path), contender, 0.05, 0.01, "test lock")

        assert acquired is False
        assert handle is contender
        assert os.stat(lock_path).st_ino == os.fstat(holder.fileno()).st_ino, \
            "an unprovable holder's lock must not be broken (a break unlinks and recreates the file)"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("start_ticks", ["bad", [], 1.5, True])
def test_a_live_holder_with_a_malformed_start_time_is_not_provably_dead(start_ticks) -> None:
    """Only an int start time that differs from the live process's proves the PID was recycled."""
    record = {"pid": os.getpid(), "pidns": _OURS, "start_ticks": start_ticks}
    assert state_common._lock_holder_provably_dead(record) is False


@pytest.mark.platforms("posix")
def test_a_huge_holder_timestamp_still_defers_the_fts_rebuild(tmp_path) -> None:
    """The deferral warning describes the holder; an acquired_at past float range must not raise there."""
    import fcntl

    db_path = tmp_path / "state.db"
    with open(f"{db_path}.fts_rebuild.lock", "w+b") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        holder.write(f'{{"pid": 1, "pidns": {json.dumps(_OURS)}, "acquired_at": 1{"0" * 400}}}'.encode())
        holder.flush()

        with state_common.fts_rebuild_admission(db_path, timeout_seconds=0) as admitted:
            assert admitted is False


@pytest.mark.platforms("posix")  # the flock holder record and its liveness probe are the POSIX lock path
def test_flock_holder_record_qualifies_pid_namespaces(monkeypatch, tmp_path) -> None:
    dead = _dead_pid()
    provably_dead = state_common._lock_holder_provably_dead

    # Writers stamp our namespace: the flock record and the compression holder.
    with open(tmp_path / "lock", "w+b") as handle:
        state_common._write_lock_holder_record(handle)
        assert state_common._read_lock_holder_record(handle)["pidns"] == _OURS
    assert f":pidns={_OURS}:" in _compression_lock_holder(object())

    # Same namespace + provably gone: break the orphaned lock (unchanged).
    assert provably_dead({"pid": dead, "pidns": _OURS, "start_ticks": 1, "acquired_at": 0.0}) is True
    # Foreign namespace: a local absence is not proof — defer.
    assert provably_dead({"pid": dead, "pidns": _SIBLING, "start_ticks": 1, "acquired_at": 0.0}) is False
    # Unstamped (pre-upgrade) record: these never expire, so keep probing them.
    assert provably_dead({"pid": dead, "start_ticks": 1, "acquired_at": 0.0}) is True
    assert provably_dead(None) is False

    # Our own namespace lookup failed: a stamped record is unverifiable, but an
    # unstamped one still breaks (#100108 orphan-lock cleanup must not regress).
    monkeypatch.setattr(process_identity, "_LOCAL_PID_NS", None)
    monkeypatch.setattr(process_identity, "_resolve_local_pid_namespace", lambda: LocalPidNamespace(None, True))
    assert provably_dead({"pid": dead, "pidns": _OURS, "start_ticks": 1, "acquired_at": 0.0}) is False
    assert provably_dead({"pid": dead, "start_ticks": 1, "acquired_at": 0.0}) is True

    # The failed lookup was not cached: once it resolves, a stamped record breaks.
    monkeypatch.setattr(process_identity, "_resolve_local_pid_namespace", lambda: LocalPidNamespace(_OURS, True))
    assert provably_dead({"pid": dead, "pidns": _OURS, "start_ticks": 1, "acquired_at": 0.0}) is True
