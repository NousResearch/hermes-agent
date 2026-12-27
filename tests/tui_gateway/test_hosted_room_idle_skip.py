"""The room worker leaves an unchanged idle room alone, and sees every change to it (#175524)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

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


def test_an_idle_room_is_left_alone_until_an_event_arrives(tmp_path):
    with _store(tmp_path) as store:
        service = _service(store)
        _create_room(service)
        binding = service.bindings()[0]
        assert service.due_rooms([binding]) == [binding], "a room this process never prepared is visited"
        service.prepare_room(binding)
        assert service.due_rooms([binding]) == []

        _append_user_message(store)
        assert service.due_rooms([binding]) == [binding]
        service.prepare_room(binding)
        queued = driver.list_tasks(store, placement="profile", room_id="room-1", status="queued")
        assert len(queued) == 1
        assert service.due_rooms([binding]) == [binding], "the admitted turn still has to run"


def test_a_settled_turn_is_published_before_its_room_rests(tmp_path):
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

        passes = 0
        while service.due_rooms([binding]):
            service.prepare_room(binding)
            passes += 1
            assert passes < 6, "a finished room must come to rest"
        kinds = [row["kind"] for row in service._events("room-1")]
        assert (kinds.count("message.member"), kinds.count("turn.settled"), kinds[-1]) == (1, 1, "room.activity")


def _run_attempt(store, binding, task, finish) -> None:
    lease = driver.acquire_lease(
        store, placement="profile", room_id="room-1", gateway_id=binding.gateway_id,
        authority_epoch=binding.authority_epoch, process_generation="proc", ttl_seconds=30, clock=time.time)
    attempt = driver.start_task(
        store, task["identity"], lease, placement="profile",
        expected_cancel_generation=task["cancel_generation"], clock=time.time)
    driver.mark_attempt_indeterminate(store, attempt, lease, placement="profile", clock=time.time)
    finish(lease, attempt)


def _defer(store):
    return lambda lease, attempt: driver.defer_indeterminate_task(
        store, attempt.identity, lease, placement="profile", reason="member_unavailable", clock=time.time,
        expected_execution_generation=attempt.execution_generation,
        expected_cancel_generation=attempt.cancel_generation)


def test_a_retry_deferred_again_is_published_although_the_log_and_counts_match(tmp_path):
    """The second deferral leaves the log position and every status count where the idle room had them."""
    with _store(tmp_path) as store:
        service = _service(store)
        _create_room(service)
        binding = service.bindings()[0]
        _append_user_message(store)
        service.prepare_room(binding)
        task = driver.list_tasks(store, placement="profile", room_id="room-1", status="queued")[0]
        _run_attempt(store, binding, task, _defer(store))
        for _ in range(4):
            service.prepare_room(binding)
        assert service.due_rooms([binding]) == []

        held = driver.list_tasks(store, placement="profile", room_id="room-1", status="deferred")[0]
        lease = driver.acquire_lease(
            store, placement="profile", room_id="room-1", gateway_id=binding.gateway_id,
            authority_epoch=binding.authority_epoch, process_generation="proc", ttl_seconds=30, clock=time.time)
        queued = driver.requeue_deferred_task(
            store, held["identity"], lease, placement="profile", clock=time.time,
            expected_execution_generation=held["execution_generation"],
            expected_cancel_generation=held["cancel_generation"])
        _run_attempt(store, binding, queued, _defer(store))
        assert service.due_rooms([binding]) == [binding]
        service.prepare_room(binding)
        deferrals = [row for row in service._events("room-1") if row["kind"] == "turn.deferred"]
        assert [row["payload"]["execution_generation"] for row in deferrals] == [1, 2]


def test_an_unchanged_idle_room_is_visited_again_when_its_mark_expires(tmp_path):
    with _store(tmp_path) as store:
        service = _service(store)
        _create_room(service)
        binding = service.bindings()[0]
        service.prepare_room(binding)
        assert service.due_rooms([binding]) == []
        signal, _ = service._idle_rooms["room-1"]
        service._idle_rooms["room-1"] = signal, 0.0
        assert service.due_rooms([binding]) == [binding]


def test_idle_rooms_take_no_worker_slot_from_a_room_with_a_message(tmp_path, monkeypatch):
    """Twenty quiet rooms and four slots: the pass after a message visits that room, not the next four in turn."""
    with _store(tmp_path) as store:
        service = _service(store)
        for i in range(20):
            service.create_room(room_id=f"quiet-{i}", name="Quiet", members=[
                {"member_id": "default", "profile": "default", "handle": "hermes"},
                {"member_id": "ops", "profile": "ops", "handle": "ops"}])
        _create_room(service)
        visited = []
        monkeypatch.setattr(service.runtime, "_run_room_once", lambda binding: visited.append(binding.room_id))

        def worker_pass():
            visited.clear()
            service.runtime._thread = threading.current_thread()  # the pass the supervisor thread makes
            service.runtime._run_cycle()
            for thread in list(service.runtime._room_threads.values()):
                thread.join()
            return list(visited)

        _append_user_message(store)
        service.prepare_room(next(b for b in service.bindings() if b.room_id == "room-1"))
        assert "room-1" in worker_pass(), "a waiting turn starts even while other rooms were never checked"
        for binding in service.bindings():
            service.prepare_room(binding)
        assert worker_pass() == ["room-1"]


@pytest.mark.parametrize("slots", [1, 4])
def test_turns_that_never_start_hold_up_no_other_room(tmp_path, monkeypatch, slots):
    """Rooms whose turn keeps retrying an offline gateway stay queued: every other room still gets its visit."""
    with _store(tmp_path) as store:
        service = _service(store)
        members = [{"member_id": "default", "profile": "default", "handle": "hermes"},
                   {"member_id": "ops", "profile": "ops", "handle": "ops"}]
        for i in range(5):
            service.create_room(room_id=f"offline-{i}", name="Offline", members=members)
            service.send(room_id=f"offline-{i}", event_id="u", payload={"text": "@ops check", "thread_id": "t"})
        for i in range(3):
            service.create_room(room_id=f"other-{i}", name="Other", members=members)
        for binding in service.bindings():
            if binding.room_id.startswith("offline"):
                service.prepare_room(binding)
                assert driver.list_tasks(store, placement="profile", room_id=binding.room_id, status="queued")
        visited = []
        monkeypatch.setattr(service.runtime, "_run_room_once", lambda binding: visited.append(binding.room_id))
        service.runtime.max_concurrent_rooms = slots
        rooms = {binding.room_id for binding in service.bindings()}
        for i in range(12):  # quiet rooms, which must not lengthen anyone's wait
            service.create_room(room_id=f"quiet-{i}", name="Quiet", members=members)
        for binding in service.bindings():
            if binding.room_id.startswith("quiet"):
                service.prepare_room(binding)
        for _ in range(2 * 5):
            service.runtime._thread = threading.current_thread()
            service.runtime._run_cycle()
            for thread in list(service.runtime._room_threads.values()):
                thread.join()
        assert set(visited) == rooms


@pytest.mark.parametrize("change", ["stop", "members", "message"])
def test_a_change_makes_an_idle_room_due(tmp_path, change):
    with _store(tmp_path) as store:
        service = _service(store)
        _create_room(service)
        binding = service.bindings()[0]
        service.prepare_room(binding)
        assert service.due_rooms([binding]) == []
        if change == "stop":
            service.stop_room("room-1", cancel_id="stop-1")
        elif change == "members":
            service.local_profiles = lambda: ("default", "ops", "scout")
            room = service._room("room-1")
            service.replace_members(
                room_id="room-1", event_id="edit-1", expected_revision=room["revision"],
                members=[*room["members"], {"member_id": "scout", "profile": "scout", "handle": "scout"}])
        else:
            _append_user_message(store)
        assert service.due_rooms([binding]) == [binding]
