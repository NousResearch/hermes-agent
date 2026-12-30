"""Reading a room never blocks on its members or borrows another attempt's children, and parallel attempts overlap."""
from contextlib import contextmanager
import threading
import time
from types import SimpleNamespace

import pytest

from gateway import hosted_room_driver as driver
from gateway.hosted_room_context import groups_state_result
from tests.tui_gateway.test_hosted_room_driver_runtime import (
    FakeSessionRPC, _identity, _runtime, db as _db)
from tests.tui_gateway.test_hosted_room_service import _server, _wait_for, store_fixture
from tui_gateway.hosted_room_service import HostedRoomService

db = _db
store = store_fixture


def test_room_observes_an_exact_settled_attempt_off_thread_and_invalidates_partial_results(store):
    service = HostedRoomService(_server(), store=store, placement="profile")
    service.local_profiles = lambda: ("default", "reader")
    now = [5.0]
    service._children.clock = lambda: now[0]
    members = [{"member_id": x, "profile": x, "handle": x} for x in service.local_profiles()]
    for room in ("team", "other"):
        service.create_room(room_id=room, name=room, members=members)
    binding = next(b for b in service.bindings() if b.room_id == "team")
    service.send(room_id="team", event_id="source", payload={"text": "@reader check this", "thread_id": "topic"})
    [task] = driver.list_tasks(store, room_id="team", placement="profile", status="queued")
    attempt = driver.start_task(store, task["identity"], service.runtime._ensure_lease(binding),
                                placement="profile", expected_cancel_generation=0, clock=service.runtime.clock)
    driver.settle_task(store, attempt, placement="profile", settlement_id="parent", status="settled",
                       result={"text": "I started two checks", "room_followup": {"delegation_ids": ["deleg_a"], "ready": False}},
                       clock=service.runtime.clock)
    done, live = "child-" + "a" * 24, "child-" + "b" * 24
    answers = [[{"id": done, "status": "completed", "completed_at": 8},
                {"id": live, "status": "running", "started_at": 4}]]
    entered, release = threading.Event(), threading.Event()
    probes = []

    def observe(*, task_id, execution_generation, thread_id, turn_id):
        probes.append((task_id, execution_generation, thread_id, turn_id))
        entered.set()
        assert release.wait(3)
        return None if answers[0] is None else {"children": answers[0]}

    service.rpc = SimpleNamespace(room_observe=observe)

    def state(room="team"):
        return groups_state_result(store, service._room(room), service, placement="profile")["driver_status"]

    try:
        assert state()["delegation_activity"] == []
        assert entered.wait(3)
        assert state()["delegation_activity"] == []
        assert state("other")["delegation_activity"] == []
        release.set()
        _wait_for(lambda: state()["delegation_activity"])
        row, = state()["delegation_activity"]
        assert row == {"member_id": "reader", "thread_id": "topic", "task_id": task["identity"].task_id,
                       "execution_generation": attempt.execution_generation, "children": answers[0]}
        assert not state()["working"]
        assert probes == [(task["identity"].task_id, 1, "topic", task["identity"].turn_id)]
        before = service.live_status_sig()["team"]
        answers[0] = None
        now[0] += 10
        service._children.maintain()
        _wait_for(lambda: state()["delegation_activity"][0]["children"][-1]["status"] == "unknown")
        assert state()["delegation_activity"][0]["children"][0]["status"] == "completed"
        assert service.live_status_sig()["team"] != before
        answers[0] = [{"id": done, "status": "completed"}, {"id": live, "status": "failed"}]
        now[0] += 10
        service._children.maintain()
        _wait_for(lambda: state()["delegation_activity"][0]["children"] == answers[0])
        assert state("other")["delegation_activity"] == []
    finally:
        release.set()
        service._children.clear()


def test_roster_change_discards_an_inflight_response_and_bounds_the_new_projection():
    from tui_gateway.hosted_room_children import RoomChildActivity

    old_started, release = threading.Event(), threading.Event()

    def candidates(room, scope):
        return {(m, m, 1, "thread"): {"status": "settled", "seat": m} for m in scope}

    def observe(room, scope, task):
        if task["seat"] == "old":
            old_started.set()
            assert release.wait(3)
            return [{"id": "child-" + "f" * 24, "status": "running"}]
        return [{"id": f"child-{i:024x}", "status": "completed"} for i in range(80)]

    cache = RoomChildActivity(candidates, observe)
    try:
        assert cache.read("r", ("old",))["delegation_activity"] == []
        assert old_started.wait(3)
        assert cache.read("r", ("new-a", "new-b"))["delegation_activity"] == []
        release.set()
        _wait_for(lambda: cache.read("r", ("new-a", "new-b")).get("delegation_activity_truncated"))
        rows = cache.read("r", ("new-a", "new-b"))["delegation_activity"]
        assert [r["member_id"] for r in rows] == ["new-a", "new-b"]
        assert sum(len(r["children"]) for r in rows) == 128
    finally:
        release.set()
        cache.clear()


@pytest.mark.parametrize("stop", [False, True])
def test_different_boxes_with_the_same_profile_can_overlap_then_stop_or_publish(db, store, stop):
    members = ["one", "two"]
    seats = {member: FakeSessionRPC(auto_complete=False) for member in members}
    locks, guard = {}, threading.Lock()

    @contextmanager
    def turn_lock(key):
        with guard:
            lock = locks.setdefault(key, threading.Lock())
        with lock:
            yield

    for member, rpc in seats.items():
        rpc.route = SimpleNamespace(target_install_id="install-" + member)
    runtime = _runtime(store, None, turn_lock, lease_ttl_seconds=10,
                       transport_resolver=lambda binding, task: seats[task["payload"]["target_member_id"]])
    store.hosted_room_driver.admit_assignment(
        [(_identity(member), {
            "target_profile": "interactive", "target_member_id": member, "parallel_members": members,
            "host_assignment": {"seq": 3, "phase": "member"},
            "input_context": {"watermark": 0, "event_seqs": [1, 2]},
            "source_event_seq": 1, "prompt": "Check independently.",
        }) for member in members],
        placement="profile", expected_latest_seq=0, now=time.time())
    runtime.start()
    try:
        assert all(rpc.submitted.wait(5) for rpc in seats.values())
        assert set(runtime.status()["current_tasks"]) == {_identity(m) for m in members}
        assert all(driver.get_task(store, _identity(m), placement="profile")["status"] == "running" for m in members)
        for m in reversed(members):
            if stop:
                runtime.cancel(_identity(m), cancel_id="operator-stop")
            else:
                seats[m].complete(m, content="Result from " + m)
        _wait_for(lambda: all(driver.get_task(store, _identity(m), placement="profile")["status"]
                              == ("cancelled" if stop else "settled") for m in members))
        assert all(sum(n == "submit" for n, _ in rpc.calls) == 1 for rpc in seats.values())
    finally:
        runtime.stop()
