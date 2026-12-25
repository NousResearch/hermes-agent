"""Idle Hosted Room cycles must not re-run the full prepare pipeline (#175524)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

from gateway import hosted_room_driver as driver
from gateway import hosted_rooms
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_service import HostedRoomService


def _server():
    return SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())


def _store(tmp_path: Path):
    return open_persistence(profile_scope(home=tmp_path))


def _service(store) -> HostedRoomService:
    service = HostedRoomService(_server(), store=store, placement="profile")
    service.local_profiles = lambda: ("default", "ops")
    return service


def _create_room(service: HostedRoomService):
    return service.create_room(
        room_id="room-1",
        name="Idle room",
        members=[
            {"member_id": "default", "profile": "default", "handle": "hermes"},
            {"member_id": "ops", "profile": "ops", "handle": "ops"},
        ],
    )


def _append_user_message(store, text: str = "@ops inspect") -> None:
    room = hosted_rooms.room_state(store, placement="profile", room_id="room-1")
    hosted_rooms.append_event(
        store, placement="profile", room_id="room-1", event_id="user-1",
        kind="message.user", actor={"kind": "user", "id": "desktop"},
        payload={"text": text, "thread_id": "thread-1"},
        authority_gateway_id=str(room["authority_gateway_id"]),
        authority_epoch=int(room["authority_epoch"]))


def test_idle_room_skips_prepare_until_an_event_arrives(tmp_path, monkeypatch):
    with _store(tmp_path) as store:
        service = _service(store)
        _create_room(service)
        binding = service.bindings()[0]
        snapshots = []
        original = service._policy_snapshot
        monkeypatch.setattr(service, "_policy_snapshot", lambda room: snapshots.append(room["latest_seq"]) or original(room))

        service.prepare_room(binding)
        first = len(snapshots)
        service.prepare_room(binding)
        assert len(snapshots) == first, "an unchanged idle room must not re-derive its snapshot"

        _append_user_message(store)
        service.prepare_room(binding)
        assert len(snapshots) > first, "a new room event must trigger a fresh prepare"
        queued = driver.list_tasks(store, placement="profile", room_id="room-1", status="queued")
        assert len(queued) == 1


def test_terminal_publication_and_idle_skip_with_retained_tasks(tmp_path, monkeypatch):
    with _store(tmp_path) as store:
        service = _service(store)
        _create_room(service)
        binding = service.bindings()[0]
        _append_user_message(store)
        service.prepare_room(binding)
        task = driver.list_tasks(store, placement="profile", room_id="room-1", status="queued")[0]
        lease = driver.acquire_lease(
            store, placement="profile", room_id="room-1", gateway_id=binding.gateway_id,
            authority_epoch=binding.authority_epoch, process_generation="crashed", ttl_seconds=30, clock=time.time)
        attempt = driver.start_task(
            store, task["identity"], lease, placement="profile", expected_cancel_generation=0, clock=time.time)
        driver.settle_task(
            store, attempt, placement="profile", settlement_id="reply-1", status="settled",
            result={"text": "done"}, clock=time.time)

        service.prepare_room(binding)
        events = service._events("room-1")
        assert sum(row["kind"] == "message.member" for row in events) == 1
        assert sum(row["kind"] == "turn.settled" for row in events) == 1
        service.prepare_room(binding)  # settle the final log signature after publication

        def must_not_run(*_args, **_kwargs):
            raise AssertionError("idle prepare re-ran terminal publication")

        monkeypatch.setattr(service, "_publish_terminal_tasks", must_not_run)
        service.prepare_room(binding)


def test_actionable_task_keeps_prepare_running_even_with_unchanged_log(tmp_path, monkeypatch):
    with _store(tmp_path) as store:
        service = _service(store)
        _create_room(service)
        binding = service.bindings()[0]
        _append_user_message(store)
        service.prepare_room(binding)

        room = service._room("room-1")
        service._idle_rooms["room-1"] = service._room_idle_signature(room)
        snapshots = []
        original = service._policy_snapshot
        monkeypatch.setattr(service, "_policy_snapshot", lambda room: snapshots.append(room["latest_seq"]) or original(room))
        service.prepare_room(binding)
        assert snapshots, "a queued task must still trigger prepare even when the room log is unchanged"
