"""What the room does about a turn while its member's machine is away, without real gateways."""
from __future__ import annotations

import threading

from gateway import hosted_room_driver as driver
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.tui_gateway import test_hosted_room_peer_recovery as recovery
from tests.waiting import wait_until
from tui_gateway.hosted_room_outage import HOLD_SECONDS
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPError

_DOWN = PeerRunsHTTPError("peer RoomLink endpoint is unreachable", retryable=True)


class _Machine(recovery._RecoveringPeerClient):
    """A member's gateway that can be off; ``closed`` holds the admission keys it closed unused."""

    def __init__(self) -> None:
        super().__init__()
        self.up, self.probes, self.closed = True, 0, []

    def probe(self, **_):
        self.probes += 1
        if not self.up:
            raise _DOWN
        return {}

    def recover_dispatch(self, **kwargs):
        if not self.up:
            raise _DOWN
        return super().recover_dispatch(**kwargs)

    def close_admission(self, *, dispatch, grant):
        self.closed.append(dispatch["task_id"])
        return {"closed": True}


def _status(turn):
    return driver.get_task(turn.db, turn.identity, placement="profile")["status"]


def _pass_until(turn, status, *, step=5.0, passes=30):
    """Run the room's worker passes over *step* seconds each until the turn reads *status*."""
    for _ in range(passes):
        turn.now[0] += step
        turn.service.runtime._process_room(turn.binding)
        if _status(turn) == status:
            return
    raise AssertionError(f"turn stayed {_status(turn)}, never {status}")


def test_a_lost_turn_the_user_moved_past_is_closed_at_its_member_and_never_sent(tmp_path):
    machine = _Machine()
    machine.up = False
    turn = recovery._crashed_turn(tmp_path, machine)
    _pass_until(turn, "deferred")
    turn.service.send(room_id="room-1", event_id="user-2", payload={"text": "@reviewer newer", "thread_id": "thread-1"})
    machine.up = True
    _pass_until(turn, "cancelled")
    assert machine.closed == [turn.identity.task_id]
    assert turn.identity.task_id not in [d["task_id"] for d in machine.dispatches]


def test_a_run_its_member_no_longer_knows_ends_failed_and_is_never_sent_again(tmp_path):
    """The member admitted it and lost its record (a restored backup): it may have acted."""
    machine = _Machine()

    def gone(**_):
        raise PeerRunsHTTPError("run not found", status_code=404, error_code="run_not_found")

    machine.history = machine.status = gone
    machine.prepare = lambda **_: {"session_id": "peer-session"}
    turn = recovery._crashed_turn(tmp_path, machine)
    _pass_until(turn, "failed")
    task = driver.get_task(turn.db, turn.identity, placement="profile")
    assert task["result"] == {"error": "member gateway restarted"} and task["execution_generation"] == 1


def test_a_member_that_refuses_its_grant_does_not_keep_holding_the_room(tmp_path):
    """Only a person can renew it: the turn stays deferred between tries, so the room goes on."""
    machine = _Machine()

    def refused(**_):
        raise PeerRunsHTTPError("refused", status_code=401, error_code="invalid_room_grant")

    machine.history = machine.status = refused
    machine.prepare = lambda **_: {"session_id": "peer-session"}
    turn = recovery._crashed_turn(tmp_path, machine)
    _pass_until(turn, "deferred")
    seen = set()
    for turn.now[0] in range(1000, 1300, 5):
        turn.service.runtime._process_room(turn.binding)
        seen.add(_status(turn))
    assert seen == {"deferred"}


def test_a_machine_that_hangs_holds_one_worker_for_all_its_rooms(tmp_path):
    machine = _Machine()
    service = recovery._peer_room(storage_handle(tmp_path), machine)
    now = [100.0]
    service.runtime.clock = lambda: now[0]
    second = ("room-2", "member-peer")
    service.peer_routes[second] = service.peer_routes["room-1", "member-peer"]
    service.peer_clients[second] = machine
    machine.up = False
    assert service.outages.offline("room-1", "member-peer")
    now[0] += HOLD_SECONDS
    asked, answer = threading.Event(), threading.Event()

    def hang(**_):
        asked.set()
        answer.wait(30)
        raise _DOWN

    machine.probe = hang
    worker = threading.Thread(target=service.outages.offline, args=("room-1", "member-peer"))
    worker.start()
    try:
        assert asked.wait(30)
        assert service.outages.offline(*second), "the other room does not wait for the hung check"
        assert worker.is_alive()
    finally:
        answer.set()
        worker.join(30)
    wait_until(lambda: not worker.is_alive(), timeout=30, what="the check ends")


def test_a_quiet_room_rests_between_tries(tmp_path):
    """Waiting for an offline member brings the room back when the next try is due, not on every pass."""
    machine = _Machine()
    machine.up = False
    turn = recovery._crashed_turn(tmp_path, machine)
    _pass_until(turn, "deferred")
    turn.service.prepare_room(turn.binding)  # the round without this member is over: the room is quiet
    turn.service.runtime._process_room(turn.binding)
    waits = turn.service.runtime.retry_wait("room-1")
    assert waits is not None and waits > 0
    turn.service.prepare_room(turn.binding)
    assert turn.service.due_rooms([turn.binding]) == []
