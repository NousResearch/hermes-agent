"""Regression tests for the payload cache on the SQLite hosted-room driver."""
from __future__ import annotations

import sqlite3

import pytest

from persistence.gateway.hosted_rooms import HostedTaskIdentity, TaskConflictError


IDENTITY = HostedTaskIdentity(room_id="room-payload-cache", task_id="task-1",
                              thread_id="thread-1", turn_id="turn-1")
PAYLOAD = {"target_profile": "ops", "prompt": "Inspect the release candidate.", "source_event_seq": 1}


@pytest.fixture
def driver(backend, scopes):
    store = backend.open(scopes["a"])
    store.hosted_rooms.create_room(
        placement="profile", room_id=IDENTITY.room_id, name="Cache room",
        members=[{"profile": "ops", "handle": "ops"}], authority_gateway_id="gateway-a", now=90)
    store.hosted_room_driver.admit_task(
        IDENTITY, placement="profile", payload=PAYLOAD, now=100.0)
    return store.hosted_room_driver


def _seed(backend, scopes, room_id):
    store = backend.open(scopes["a"])
    identity = HostedTaskIdentity(room_id=room_id, task_id="task-count",
                                  thread_id="thread-1", turn_id="turn-1")
    store.hosted_rooms.create_room(
        placement="profile", room_id=room_id, name="Cache room",
        members=[{"profile": "ops", "handle": "ops"}], authority_gateway_id="gateway-a", now=90)
    store.hosted_room_driver.admit_task(identity, placement="profile", payload=PAYLOAD, now=100.0)
    return store.hosted_room_driver, identity


def test_second_read_does_not_re_normalize(backend, scopes, monkeypatch):
    from persistence.sqlite.gateway import hosted_room_driver as module

    driver, identity = _seed(backend, scopes, "room-payload-cache-count")
    module._TASK_PAYLOAD_CACHE.clear()  # admit_task may have primed it; start from a cold read
    calls = []
    original = module.normalize_task_payload

    def counted(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(module, "normalize_task_payload", counted)
    driver.get_task(identity, placement="profile")
    assert len(calls) == 1
    driver.get_task(identity, placement="profile")
    assert len(calls) == 1  # the cached read hashes bytes instead of normalizing again


def test_cached_payload_is_copied_on_each_read(driver):
    first = driver.get_task(IDENTITY, placement="profile")
    first["payload"]["prompt"] = "MUTATED"
    second = driver.get_task(IDENTITY, placement="profile")
    assert second["payload"] == PAYLOAD


def test_cache_hit_still_checks_stored_bytes(driver, scopes):
    driver.get_task(IDENTITY, placement="profile")  # populate the cache
    path = scopes["a"].profile_dir / "state.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE hosted_room_driver_tasks SET payload_json=? WHERE room_id=? AND task_id=?",
            ('{"tampered":true}', IDENTITY.room_id, IDENTITY.task_id))
    with pytest.raises(TaskConflictError, match="^stored task payload failed its integrity check$"):
        driver.get_task(IDENTITY, placement="profile")


def test_cache_hit_still_checks_source_event_seq(driver, scopes):
    driver.get_task(IDENTITY, placement="profile")  # populate the cache
    path = scopes["a"].profile_dir / "state.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE hosted_room_driver_tasks SET source_event_seq=99 WHERE room_id=? AND task_id=?",
            (IDENTITY.room_id, IDENTITY.task_id))
    with pytest.raises(TaskConflictError, match="^stored task payload failed its integrity check$"):
        driver.get_task(IDENTITY, placement="profile")
