"""Independent agents begin their turns before any sibling has returned."""
from contextlib import contextmanager
from types import SimpleNamespace
import threading
import time

import pytest

from gateway import hosted_room_driver as state
from tests.tui_gateway.test_hosted_room_driver_runtime import BINDING, FakeSessionRPC, _identity, _runtime, _wait_for, db as _db, store_fixture

db = _db

store = store_fixture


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
        placement="profile", expected_latest_seq=0, now=time.time(),
    )
    runtime.start()
    try:
        assert all(rpc.submitted.wait(5) for rpc in seats.values())
        assert set(runtime.status()["current_tasks"]) == {_identity(m) for m in members}
        assert all(state.get_task(store, _identity(m), placement="profile")["status"] == "running" for m in members)
        for m in reversed(members):
            if stop:
                runtime.cancel(_identity(m), cancel_id="operator-stop")
            else:
                seats[m].complete(m, content="Result from " + m)
        _wait_for(lambda: all(state.get_task(store, _identity(m), placement="profile")["status"]
                              == ("cancelled" if stop else "settled") for m in members))
        assert all(sum(n == "submit" for n, _ in rpc.calls) == 1 for rpc in seats.values())
    finally:
        runtime.stop()
