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
    def admit(member):
        state.admit_task(store, _identity(member), placement="profile", payload={
            "target_profile": "interactive", "target_member_id": member, "parallel_members": members,
            "input_context": {"watermark": 0, "event_seqs": [1]},
            "source_event_seq": 1, "prompt": "Check independently."}, clock=time.time)
    admit("one")
    runtime._run_room_once(BINDING)
    assert not seats["one"].submitted.is_set()
    admit("two")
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


def test_reopened_owner_finishes_admitting_a_partial_assignment(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway import hosted_room_driver
    from persistence_assembly import open_persistence, profile_scope
    from tui_gateway.hosted_room_service import HostedRoomService

    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    (other / "config.yaml").write_text("{}\n")
    with open_persistence(profile_scope(home=home)) as store:
        def owner():
            server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
            return HostedRoomService(server, store=store, placement="profile")

        first = owner()
        first.create_room(room_id="r", name="Project", members=[
            {"member_id":"a","profile":"default","handle":"a"},
            {"member_id":"b","profile":"other","handle":"b"}])
        persist = hosted_room_driver.admit_task
        def interrupt_after_first(*args, **kwargs):
            persist(*args, **kwargs)
            raise RuntimeError("owner interrupted after a durable admission")
        with monkeypatch.context() as patch:
            patch.setattr(hosted_room_driver, "admit_task", interrupt_after_first)
            try:
                first.send(room_id="r", event_id="one", payload={"text":"/parallel check", "thread_id":"thread"})
            except RuntimeError as exc:
                assert "owner interrupted" in str(exc)
        def queued():
            return hosted_room_driver.list_tasks(store, room_id="r", placement="profile", status="queued")
        assert [t["payload"]["target_member_id"] for t in queued()] == ["a"]
        resumed = owner()
        resumed.prepare_room(resumed.bindings()[0])
        resumed.prepare_room(resumed.bindings()[0])
        assert [t["payload"]["target_member_id"] for t in queued()] == ["a", "b"]
