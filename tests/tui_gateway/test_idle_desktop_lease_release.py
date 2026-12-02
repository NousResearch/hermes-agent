"""An idle resident Desktop record stops fencing its chat from every other surface (#146735).

Desktop keeps a chat's runtime alive after its tab closes (no RPC is sent) and the app's live socket
exempts that record from the TTL/LRU reapers, so the active-session lease its first turn claimed used to
refuse Telegram, the dashboard's ``session.resume`` and ``message_agent`` until the app quit. The reaper
tick now releases the lease of an idle record; a record mid-turn keeps it.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time

import pytest

from hermes_cli.active_sessions import active_session_registry_snapshot, try_acquire_active_session
from hermes_constants import mark_named_profile_deleted
from tui_gateway import server


class _LiveSocket:
    _closed = False  # the Desktop app is still connected


def _desktop_record(key: str, **extra) -> dict:
    ready = threading.Event()
    ready.set()
    long_ago = time.time() - 3600
    return {
        "agent": None, "session_key": key, "source": "desktop", "history": [],
        "history_lock": threading.Lock(), "history_version": 0, "running": False, "agent_ready": ready,
        "transport": _LiveSocket(), "created_at": long_ago, "last_active": long_ago, **extra}


@pytest.fixture
def resident(monkeypatch):
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    added: list[str] = []

    def add(sid: str, record: dict) -> dict:
        server._sessions[sid] = record
        added.append(sid)
        assert server._ensure_active_session_slot(sid, record) is None
        return record

    yield add
    for sid in added:
        server._release_active_session_slot(server._sessions.pop(sid, None))


def _held() -> list[str]:
    return sorted(entry["session_id"] for entry in active_session_registry_snapshot())


def test_idle_desktop_record_releases_its_lease_on_the_reaper_tick(resident):
    idle = resident("closed-tab", _desktop_record("stored-idle"))
    resident("mid-turn", _desktop_record("stored-busy", running=True))
    assert _held() == ["stored-busy", "stored-idle"]

    server._reap_idle_sessions()

    other_surface, refusal = try_acquire_active_session(
        session_id="stored-idle", surface="telegram", config={})
    try:
        assert {
            "held": _held(), "other_surface_refusal": refusal,
            "record_resident": server._sessions.get("closed-tab") is idle,
        } == {"held": ["stored-busy", "stored-idle"], "other_surface_refusal": None, "record_resident": True}
    finally:
        if other_surface is not None:
            other_surface.release()
    assert _held() == ["stored-busy"]


def test_idle_lease_in_a_deleted_profile_is_released_once(resident, tmp_path, caplog):
    """``profile delete`` under an idle tab removes the lease's registry: the reaper retires the lease on its
    first tick instead of warning and retrying it every tick for the life of the app."""
    home = tmp_path / ".hermes" / "profiles" / "worker"
    home.mkdir(parents=True)
    lease = resident("deleted-profile-tab", _desktop_record("stored-worker", profile_home=str(home)))[
        "active_session_lease"]
    mark_named_profile_deleted(home)
    shutil.rmtree(home)

    with caplog.at_level(logging.WARNING):
        released = [server._release_idle_session_leases(), server._release_idle_session_leases()]

    assert {
        "released_per_tick": released, "lease_released": lease.released, "home_recreated": home.exists(),
        "warnings": [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING],
    } == {"released_per_tick": [1, 0], "lease_released": True, "home_recreated": False, "warnings": []}
