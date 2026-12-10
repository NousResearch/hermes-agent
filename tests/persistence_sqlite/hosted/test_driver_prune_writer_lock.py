"""``prune_published_terminal_tasks`` enters the store's writer only when a retained terminal task is prunable.

A hosted room's supervisor calls the prune on every preparation cycle (0.25 s while a turn runs), and a room whose
retained history is all within its bounds has nothing to delete. Answering that from a read keeps the writer free for
the session activity, turn leases and transcript appends that otherwise queue behind a delete that never happens.

The bound each candidate must satisfy is unchanged: a terminal task is prunable only once the policy checkpoint has
recorded its outcome as published, and then only past the retention age or beyond the newest ``retain``. An aged task
whose outcome was never published is not a candidate, so it is not a reason to take the writer either.

Whether a write transaction was opened is a property of this backend, not of the repository contract (the reference
backend runs every verb under one lock), so these cases live here rather than in the contract suite.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest

from persistence.gateway.hosted_rooms import DriverLease, HostedTaskIdentity, TaskAttempt
from tests.fixtures.storage_holder import holder_type, raw_holder

MEMBERS = [{"member_id": "m1", "profile": "p1"}]
ROOM = "room"


def _identity(n: int) -> HostedTaskIdentity:
    return HostedTaskIdentity(ROOM, f"task-{n}", f"thread-{n}", f"turn-{n}")


def _room(store) -> DriverLease:
    store.hosted_rooms.create_room(
        placement="profile", room_id=ROOM, name="Room", members=MEMBERS, authority_gateway_id="gw", now=100.0)
    return store.hosted_room_driver.acquire_lease(
        placement="profile", room_id=ROOM, gateway_id="gw", authority_epoch=1, process_generation="proc-a",
        ttl_seconds=600.0, now=100.0)


def _settled(store, lease: DriverLease, n: int, *, at: float) -> TaskAttempt:
    """Task ``n`` admitted, started and settled, so its ``terminal_at`` is ``at``."""
    driver = store.hosted_room_driver
    driver.admit_task(
        _identity(n), placement="profile", payload={"target_profile": "p1", "prompt": "hello", "source_event_seq": n},
        now=100.0)
    attempt = driver.start_task(_identity(n), lease, placement="profile", expected_cancel_generation=0, now=100.0)
    driver.settle_task(
        attempt, placement="profile", settlement_id=f"settle-{n}", status="settled", result=None, now=at)
    return attempt


def _publish(store, n: int, *, now: float) -> None:
    """Record task ``n``'s outcome as published, through the room log and the policy checkpoint."""
    store.hosted_rooms.append_event(
        placement="profile", room_id=ROOM, event_id=f"outcome-{n}", kind="turn.settled",
        actor={"kind": "system", "id": "driver"},
        payload={"task_id": f"task-{n}", "thread_id": f"thread-{n}", "discussion_event_id": f"d-{n}"},
        authority_gateway_id="gw", authority_epoch=1, now=now)
    room = store.hosted_rooms.room_state(placement="profile", room_id=ROOM)
    store.hosted_room_policy.snapshot(placement="profile", room_id=ROOM, latest_seq=room["latest_seq"])


def _prune(store, **bounds: Any) -> int:
    return store.hosted_room_driver.prune_published_terminal_tasks(
        placement="profile", room_id=ROOM, now=140.0, **bounds)


def _task_ids(store) -> list[str]:
    return [task["identity"].task_id
            for task in store.hosted_room_driver.list_tasks(placement="profile", room_id=ROOM)]


@pytest.fixture
def writes(monkeypatch) -> Callable[[Callable[[], Any]], tuple[Any, int]]:
    """``run(fn)`` -> ``(fn(), write transactions this store opened)``.

    Counted on the holder class, so a reacquired holder is still observed. Every caller warms the store's schema
    steps first: a step that is not current opens its own write, which is setup, not per-cycle work.
    """
    opened = [0]
    original = holder_type()._execute_write

    def counted(self, *args: Any, **kwargs: Any) -> Any:
        opened[0] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(holder_type(), "_execute_write", counted)

    def run(fn: Callable[[], Any]) -> tuple[Any, int]:
        before = opened[0]
        return fn(), opened[0] - before

    return run


def test_a_room_with_nothing_prunable_is_answered_without_entering_the_writer(backend, scopes, writes):
    """The steady state of a busy room: retained history, every outcome published, all of it within its bounds."""
    store = backend.open(scopes["a"])
    lease = _room(store)
    for n in (1, 2, 3):
        _settled(store, lease, n, at=135.0)
        _publish(store, n, now=136.0)
    assert _prune(store) == 0  # warm every schema step before counting

    answer, opened = writes(lambda: _prune(store))

    assert (answer, opened) == (0, 0)
    assert _task_ids(store) == ["task-1", "task-2", "task-3"]


def test_an_aged_task_whose_outcome_was_never_published_does_not_enter_the_writer(backend, scopes, writes):
    """The bound is publication first, age second. A settled task whose ``turn.settled`` append was lost stays
    retained for its own sake; it is aged, but it is not a candidate, so it is not a reason to take the writer."""
    store = backend.open(scopes["a"])
    lease = _room(store)
    _settled(store, lease, 1, at=135.0)
    _publish(store, 1, now=136.0)        # published, inside the retention age
    _settled(store, lease, 2, at=100.0)  # aged past the bound below, never published
    assert _prune(store, retention_seconds=10.0) == 0

    answer, opened = writes(lambda: _prune(store, retention_seconds=10.0))

    assert (answer, opened) == (0, 0)
    assert _task_ids(store) == ["task-1", "task-2"]


def test_a_room_whose_policy_checkpoint_never_ran_is_answered_without_entering_the_writer(backend, scopes, writes):
    """No publications table means no outcome was ever recorded as published, so nothing is prunable. The driver
    answers that from the file's schema, without opening a transaction to find out."""
    store = backend.open(scopes["a"])
    lease = _room(store)
    _settled(store, lease, 1, at=100.0)
    assert _prune(store, retention_seconds=10.0) == 0

    answer, opened = writes(lambda: _prune(store, retention_seconds=10.0))

    assert (answer, opened) == (0, 0)
    assert _task_ids(store) == ["task-1"]


def test_a_published_task_past_the_retention_age_is_still_deleted(backend, scopes, writes):
    store = backend.open(scopes["a"])
    lease = _room(store)
    _settled(store, lease, 1, at=100.0)
    _publish(store, 1, now=136.0)
    _settled(store, lease, 2, at=135.0)
    _publish(store, 2, now=137.0)
    assert _prune(store, retention_seconds=60.0) == 0  # warm, and nothing is aged at this bound

    answer, opened = writes(lambda: _prune(store, retention_seconds=10.0))

    assert answer == 1 and opened >= 1
    assert _task_ids(store) == ["task-2"]


def test_published_history_beyond_the_retained_count_is_still_deleted(backend, scopes, writes):
    store = backend.open(scopes["a"])
    lease = _room(store)
    for n in (1, 2, 3):
        _settled(store, lease, n, at=130.0 + n)
        _publish(store, n, now=137.0)
    assert _prune(store) == 0  # warm, and nothing is beyond the default bounds

    answer, opened = writes(lambda: _prune(store, retain=1))

    # terminal_at DESC keeps the newest published outcome, as the contract case pins.
    assert answer == 2 and opened >= 1
    assert _task_ids(store) == ["task-3"]
