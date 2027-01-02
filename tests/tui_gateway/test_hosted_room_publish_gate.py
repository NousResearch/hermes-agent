"""The room-log cursor gate on terminal-task publication."""
from __future__ import annotations

import sqlite3

import pytest

from gateway import hosted_rooms
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService
from tests.tui_gateway.test_hosted_room_service import _server


@pytest.fixture(name="store")
def store_fixture(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


def test_prepare_room_publishes_once_per_room_cursor(store, tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    for base in (tmp_path, tmp_path / ".hermes"):
        reviewer = base / "profiles" / "reviewer"
        reviewer.mkdir(parents=True, exist_ok=True)
        (reviewer / "config.yaml").write_text("{}\n")
    service = HostedRoomService(_server(), store=store, placement="profile")
    hosted_rooms.create_room(
        store, placement="profile", room_id="room", name="Room",
        members=[{"member_id": "m", "profile": "default", "handle": "m"},
                 {"member_id": "n", "profile": "reviewer", "handle": "n"}],
        authority_gateway_id=hosted_rooms.local_authority_gateway_id())
    binding, = service.bindings()
    calls = []
    def counted(room):
        calls.append(int(room["latest_seq"]))
        return False  # only the gate is under test; publishing needs a full user-event projection

    monkeypatch.setattr(service, "_publish_terminal_tasks", counted)
    service.prepare_room(binding)
    assert len(calls) == 1
    service.prepare_room(binding)
    assert len(calls) == 1  # unchanged cursor: no full terminal-history scan

    from gateway import hosted_room_driver
    from persistence.gateway.hosted_rooms import HostedTaskIdentity
    identity = HostedTaskIdentity(room_id="room", task_id="task-1", thread_id="thread",
                                  turn_id="d1.r0.p0.s1.m0123456789abcdef01234567")
    hosted_room_driver.admit_task(
        store, identity, placement="profile", clock=lambda: 100.0,
        payload={"target_profile": "default", "prompt": "x", "source_event_seq": 1})
    path = store.scope.profile_dir / "state.db"
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE hosted_room_driver_tasks SET status='settled' WHERE room_id=? AND task_id=?",
                     ("room", "task-1"))
    service.prepare_room(binding)
    assert len(calls) == 2
