"""Advisory lease observations never wait for or mutate the registry writer."""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from hermes_cli import active_sessions
from plugins.plugin_storage import file_lock


@pytest.mark.parametrize("explicit_home", [False, True])
def test_read_only_snapshot_is_profile_scoped_and_nonblocking(tmp_path, monkeypatch, explicit_home):
    home, other = tmp_path / "owner", tmp_path / "other"
    monkeypatch.setenv("HERMES_HOME", str(other if explicit_home else home))
    leases = []
    try:
        for target, sid in ((home, "observed"), (other, "foreign")):
            lease, error = active_sessions.try_acquire_active_session(
                session_id=sid, surface="cli", config={}, registry_home=target, track_liveness=True,
            )
            assert error is None and lease is not None
            leases.append(lease)
        observed = leases[0]
        registry = observed.state_path
        assert registry is not None and observed.lock_path is not None
        data = json.loads(registry.read_text(encoding="utf-8"))
        # A recycled PID must not preserve an old lease, even in advisory reads.
        data["entries"].append({
            **data["entries"][0], "lease_id": "stale-owner", "session_id": "stale",
            "process_start_time": -1.0,
        })
        registry.write_text(json.dumps(data), encoding="utf-8")
        before, modified = registry.read_bytes(), registry.stat().st_mtime_ns
        kwargs = {"registry_home": home} if explicit_home else {}
        with ThreadPoolExecutor(max_workers=1) as executor:
            with file_lock(observed.lock_path, timeout=0.0):
                rows = executor.submit(
                    active_sessions.active_session_registry_snapshot, read_only=True, **kwargs,
                ).result(timeout=2.0)
        assert [row["session_id"] for row in rows] == ["observed"]
        assert registry.read_bytes() == before and registry.stat().st_mtime_ns == modified

        active_sessions.mark_release_queued(observed)
        assert active_sessions.active_session_registry_snapshot(read_only=True, **kwargs) == []
        assert registry.read_bytes() == before and registry.stat().st_mtime_ns == modified
    finally:
        for lease in leases:
            lease.release()


@pytest.mark.parametrize("strict", [False, True])
def test_read_only_missing_registry_creates_nothing(tmp_path, strict):
    home = tmp_path / "absent-profile"
    assert active_sessions.active_session_registry_snapshot(home, read_only=True, strict=strict) == []
    assert not home.exists()


@pytest.mark.parametrize("raw", [
    b"{not-json",
    b'{"entries": {}}',
    b'{"entries": [false]}',
    b'{"entries": [{"lease_id": "x", "session_id": "s", "pid": true}]}',
])
def test_read_only_corrupt_registry_fails_closed_without_changes(tmp_path, raw):
    registry = active_sessions._state_path(tmp_path)
    registry.parent.mkdir()
    registry.write_bytes(raw)
    before = registry.stat().st_mtime_ns
    with pytest.raises(active_sessions.ActiveSessionRegistryError):
        active_sessions.active_session_registry_snapshot(tmp_path, read_only=True)
    assert registry.read_bytes() == raw and registry.stat().st_mtime_ns == before
    assert not active_sessions._lock_path(tmp_path).exists()


def test_read_only_unknown_liveness_is_not_an_empty_snapshot(tmp_path, monkeypatch):
    registry = active_sessions._state_path(tmp_path)
    registry.parent.mkdir()
    registry.write_text(json.dumps({"entries": [{
        "lease_id": "tracked", "session_id": "observed", "pid": os.getpid(), "track_liveness": True,
    }]}), encoding="utf-8")
    before = registry.read_bytes()
    monkeypatch.setattr(active_sessions, "_pid_liveness", lambda *args, **kwargs: None)
    with pytest.raises(active_sessions.ActiveSessionRegistryError, match="liveness is unknown"):
        active_sessions.active_session_registry_snapshot(tmp_path, read_only=True)
    assert registry.read_bytes() == before
    assert not active_sessions._lock_path(tmp_path).exists()


@pytest.mark.platforms("posix")
def test_read_only_preserves_modes_while_default_snapshot_still_repairs_them(tmp_path):
    registry = active_sessions._state_path(tmp_path)
    registry.parent.mkdir()
    registry.write_text('{"entries": []}', encoding="utf-8")
    registry.chmod(0o644)
    registry.parent.chmod(0o755)
    before = (registry.stat().st_mode, registry.parent.stat().st_mode)
    assert active_sessions.active_session_registry_snapshot(tmp_path, read_only=True) == []
    assert (registry.stat().st_mode, registry.parent.stat().st_mode) == before
    assert not active_sessions._lock_path(tmp_path).exists()

    assert active_sessions.active_session_registry_snapshot(tmp_path) == []
    assert registry.stat().st_mode & 0o007 == registry.parent.stat().st_mode & 0o007 == 0
