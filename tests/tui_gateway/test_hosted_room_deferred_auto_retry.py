"""A turn deferred because its member was unavailable retries on its own.

A turn of a member on another gateway is recovered after a capped backoff: one that was never
sent is queued again, one its gateway may hold is only ever recovered under its own key. A turn
of a member on this gateway, or one behind an unconfirmed Stop, waits for a person.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import hosted_room_driver as state
from gateway import hosted_rooms
from tests.tui_gateway.test_hosted_room_driver_runtime import (
    BINDING,
    PROFILE,
    ROOM_ID,
    FakeSessionRPC,
    _identity,
    _runtime,
)
from tui_gateway import hosted_room_driver as runtime_module
from tui_gateway import hosted_room_service as service_module
from tui_gateway.hosted_room_service import HostedRoomService
from persistence_assembly import open_persistence, profile_scope


def _create_room(store) -> None:
    hosted_rooms.create_room(
        store, placement="profile",
        room_id=ROOM_ID,
        name="Release room",
        members=[{"profile": PROFILE, "handle": PROFILE}],
        authority_gateway_id=BINDING.gateway_id,
        now=time.time(),
    )


def _never_sent(monkeypatch) -> None:
    """The member's machine did not answer before the turn was sent: the one deferral that may run anew."""
    defer = state.defer_indeterminate_task
    monkeypatch.setattr(state, "defer_indeterminate_task", lambda *args, **kwargs: defer(
        *args, **{**kwargs, "reason": state.NOT_REACHED_REASON}))


def _deferred_task(store, now, identity, *, rpc: FakeSessionRPC):
    """Start a turn under a lease the restarted runtime does not own, then defer it."""
    state.admit_task(
        store,
        identity, placement="profile",
        payload={"target_profile": PROFILE, "prompt": "Inspect.", "source_event_seq": 1},
        clock=lambda: now[0],
    )
    old_lease = state.acquire_lease(
        store, placement="profile",
        room_id=ROOM_ID, gateway_id=BINDING.gateway_id,
        authority_epoch=BINDING.authority_epoch, process_generation="old-process",
        ttl_seconds=1, clock=lambda: now[0],
    )
    state.start_task(
        store, identity, old_lease, placement="profile",
        expected_cancel_generation=0, clock=lambda: now[0],
    )
    now[0] = 102.0
    runtime = _runtime(
        store, rpc, clock=lambda: now[0],
        lease_ttl_seconds=30, indeterminate_defer_seconds=5, remote_member=lambda *_: True,
        unavailable_retry_min_seconds=2, unavailable_retry_max_seconds=8,
    )
    runtime._process_room(BINDING)
    assert state.get_task(store, identity, placement="profile")["status"] == "indeterminate"
    now[0] = 108.0
    runtime._process_room(BINDING)
    assert state.get_task(store, identity, placement="profile")["status"] == "deferred"
    return runtime


def test_retryable_deferred_turn_retries_after_backoff_and_settles(tmp_path: Path, monkeypatch):
    _never_sent(monkeypatch)
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        identity = _identity("task-deferred")
        rpc = FakeSessionRPC()
        runtime = _deferred_task(store, now, identity, rpc=rpc)
        assert not [call for call in rpc.calls if call[0] == "submit"]

        now[0] = 109.5  # before the first retry is due
        runtime._process_room(BINDING)
        assert state.get_task(store, identity, placement="profile")["status"] == "deferred"
        assert not [call for call in rpc.calls if call[0] == "submit"]

        now[0] = 111.0  # due two seconds after the deferral
        runtime._process_room(BINDING)
        settled = state.get_task(store, identity, placement="profile")
        assert settled["status"] == "settled"
        assert settled["result"]["text"] == "Finished once."
        assert settled["execution_generation"] == 2
        assert [call[0] for call in rpc.calls].count("submit") == 1
    finally:
        handle.close()


def test_a_deferred_turn_of_a_member_on_this_gateway_waits_for_retry(tmp_path: Path):
    """A restart may have cut it off after it acted, and nothing here can tell: it never re-runs itself."""
    with open_persistence(profile_scope(home=tmp_path / ".hermes")) as store:
        _create_room(store)
        now, identity, rpc = [100.0], _identity("task-local"), FakeSessionRPC()
        runtime = _deferred_task(store, now, identity, rpc=rpc)
        runtime.remote_member = lambda *_: False
        for now[0] in (111.0, 200.0, 1000.0):
            runtime._process_room(BINDING)
        assert state.get_task(store, identity, placement="profile")["status"] == "deferred"
        assert not [call for call in rpc.calls if call[0] == "submit"]
        assert runtime.retry_wait(ROOM_ID) is None


def test_deferred_turn_superseded_by_newer_user_message_is_not_retried(tmp_path: Path):
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        identity = _identity("task-superseded")
        rpc = FakeSessionRPC()
        runtime = _deferred_task(store, now, identity, rpc=rpc)
        for event_id in ("user-old", "user-newer"):
            hosted_rooms.append_event(
                store, placement="profile", room_id=ROOM_ID, event_id=event_id,
                kind="message.user", actor={"kind": "user", "id": "test"},
                payload={"text": event_id, "thread_id": identity.thread_id},
                authority_gateway_id=BINDING.gateway_id,
                authority_epoch=BINDING.authority_epoch,
            )
        row = state.get_task(store, identity, placement="profile")
        assert runtime._superseded_by_newer_user_message(ROOM_ID, row) is True
        assert runtime.deferred_retry_due(row, claim=True) is False

        now[0] = 111.0  # past the retry deadline, but the thread has a newer request
        runtime._process_room(BINDING)
        assert state.get_task(store, identity, placement="profile")["status"] == "deferred"
        assert not [call for call in rpc.calls if call[0] == "submit"]
    finally:
        handle.close()


def test_deferred_retry_backoff_is_exponential_and_capped(tmp_path: Path, monkeypatch):
    _never_sent(monkeypatch)
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        identity = _identity("task-backoff")
        rpc = FakeSessionRPC()
        runtime = _deferred_task(store, now, identity, rpc=rpc)
        retry = runtime._retry_deferred
        attempts: list[float] = []
        fail = [True]

        def flaky(binding, task, lease, **kwargs):
            attempts.append(now[0])
            if fail[0]:
                raise RuntimeError("member route unreachable")
            return retry(binding, task, lease, **kwargs)

        monkeypatch.setattr(runtime, "_retry_deferred", flaky)
        for moment in (111.0, 114.0, 115.0, 120.0, 123.0):
            now[0] = moment
            runtime._process_room(BINDING)
        assert attempts == [111.0, 115.0, 123.0]  # 2s, then 4s, then the 8s cap
        assert state.get_task(store, identity, placement="profile")["status"] == "deferred"
        assert "retry failed" in (runtime.status()["last_error"] or "")

        fail[0] = False
        now[0] = 131.0  # the next capped interval elapses
        runtime._process_room(BINDING)
        assert attempts == [111.0, 115.0, 123.0, 131.0]
        assert state.get_task(store, identity, placement="profile")["status"] == "settled"
    finally:
        handle.close()


def test_deferred_unconfirmed_stop_is_not_automatically_retried(tmp_path: Path):
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        identity = _identity("task-stop-deferred")
        state.admit_task(
            store, identity, placement="profile",
            payload={"target_profile": PROFILE, "prompt": "Inspect.", "source_event_seq": 1},
            clock=lambda: now[0],
        )
        lease = state.acquire_lease(
            store, placement="profile",
            room_id=ROOM_ID, gateway_id=BINDING.gateway_id,
            authority_epoch=BINDING.authority_epoch, process_generation="old-process",
            ttl_seconds=1, clock=lambda: now[0],
        )
        state.start_task(
            store, identity, lease, placement="profile",
            expected_cancel_generation=0, clock=lambda: now[0],
        )
        stopping = state.begin_task_cancel(
            store, identity, placement="profile",
            cancel_id="stop-1", expected_cancel_generation=0, clock=lambda: now[0],
        )
        assert stopping["status"] == "stopping"
        assert state.defer_unconfirmed_stop(
            store, identity, lease, placement="profile",
            expected_execution_generation=1, expected_cancel_generation=1,
            reason="member_unavailable", clock=lambda: now[0],
        )["status"] == "deferred"
        now[0] = 102.0

        rpc = FakeSessionRPC()
        runtime = _runtime(
            store, rpc, clock=lambda: now[0],
            lease_ttl_seconds=1000, unavailable_retry_min_seconds=2,
            unavailable_retry_max_seconds=8,
        )
        for moment in (110.0, 200.0, 1000.0):
            now[0] = moment
            runtime._process_room(BINDING)
        task = state.get_task(store, identity, placement="profile")
        assert task["status"] == "deferred"
        assert not runtime.deferred_retry_due(task)
        assert rpc.calls == []
    finally:
        handle.close()


def test_prepare_room_wakes_worker_when_deferred_retry_is_due(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    reviewer_dir = tmp_path / ".hermes" / "profiles" / "reviewer"
    reviewer_dir.mkdir(parents=True)
    (reviewer_dir / "config.yaml").write_text("{}\n")
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
        service = HostedRoomService(server, store=store, placement="profile")
        service.create_room(room_id=ROOM_ID, name="Release room", members=[
            {"member_id": "worker", "profile": "default", "handle": "worker"},
            {"member_id": "reviewer", "profile": "reviewer", "handle": "reviewer"},
        ])
        service.send(room_id=ROOM_ID, event_id="source", payload={"text": "Review", "thread_id": "thread"})
        binding = service.bindings()[0]
        identity = state.list_tasks(store, placement="profile", room_id=ROOM_ID, status="queued")[0]["identity"]
        now = [time.time()]
        service.runtime.clock = lambda: now[0]
        service.runtime.unavailable_retry_min_seconds = 2
        service.runtime.unavailable_retry_max_seconds = 8
        lease = state.acquire_lease(
            store, placement="profile", room_id=ROOM_ID, gateway_id=binding.gateway_id,
            authority_epoch=1, process_generation="old-process", ttl_seconds=1, clock=lambda: now[0],
        )
        attempt = state.start_task(
            store, identity, lease, placement="profile",
            expected_cancel_generation=0, clock=lambda: now[0],
        )
        now[0] += 2
        lease = service.runtime._ensure_lease(binding)
        state.recover_room(store, lease, placement="profile", clock=lambda: now[0])
        state.defer_indeterminate_task(
            store, identity, lease, placement="profile",
            expected_execution_generation=attempt.execution_generation, expected_cancel_generation=0,
            reason="member_unavailable", clock=lambda: now[0],
        )
        row = state.get_task(store, identity, placement="profile")
        assert row["status"] == "deferred"
        # The planner keeps reporting the frozen deferred turn; prepare_room must arm its retry.
        task = service_module.discussion.reconstruct_task_plan(
            service._room(ROOM_ID), service._events(ROOM_ID), row, local_profiles=service.local_profiles())
        decision = service_module.discussion.DiscussionDecision(
            status="task", reason="member_turn", source_event_seq=None, task=task)
        monkeypatch.setattr(service_module.discussion, "plan_next_task", lambda *a, **k: decision)
        monkeypatch.setattr(service, "_publish_terminal_tasks", lambda room, snapshot, *, waiting_sources: False)
        wakeups: list[float] = []
        service.runtime.wakeup = lambda: wakeups.append(now[0])

        service.prepare_room(binding)  # arms the retry two seconds out
        assert wakeups == []
        assert state.get_task(store, identity, placement="profile")["status"] == "deferred"

        now[0] += 2
        due_at = now[0]
        service.prepare_room(binding)
        assert wakeups == [due_at]
        assert state.get_task(store, identity, placement="profile")["status"] == "deferred"
    finally:
        handle.close()


@pytest.mark.parametrize(
    "acknowledge,cancel_id",
    [(True, "stop-1"), (False, "stop-fence:5")],
    ids=["user-stop", "stop-fence-cancel"],
)
def test_unconfirmed_stop_on_deferred_turn_is_not_automatically_retried(
    tmp_path: Path, acknowledge: bool, cancel_id: str,
):
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        identity = _identity("task-unconfirmed-stop")
        rpc = FakeSessionRPC()
        runtime = _deferred_task(store, now, identity, rpc=rpc)
        runtime.confirm_deferred_stop = lambda room_id, task: False

        # The Stop arrives while the turn is already deferred and cannot be confirmed.
        now[0] = 108.5
        after_stop = runtime.cancel(identity, cancel_id=cancel_id, acknowledge=acknowledge)
        assert after_stop["status"] == "deferred"
        assert after_stop["cancel_id"] is None
        assert after_stop["execution_generation"] == 1
        events = hosted_rooms.read_events(
            store, placement="profile", room_id=ROOM_ID, since_seq=0, limit=50)["events"]
        assert [event["kind"] for event in events] == ["room.stop_requested"]

        # No explicit Retry; scans long past the backoff window must leave the turn alone.
        for moment in (111.0, 120.0, 200.0):
            now[0] = moment
            runtime._process_room(BINDING)
        final = state.get_task(store, identity, placement="profile")
        assert final["status"] == "deferred"
        assert final["execution_generation"] == 1
        assert not [call for call in rpc.calls if call[0] == "submit"]
        assert not runtime.deferred_retry_due(final)
    finally:
        handle.close()


def test_service_stop_of_deferred_turn_fences_prepare_room_wake(tmp_path: Path, monkeypatch):
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        server = SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock())
        service = HostedRoomService(server, store=store, placement="profile")
        service.local_profiles = lambda: ("default", "reviewer")
        service.create_room(room_id=ROOM_ID, name="Release room", members=[
            {"member_id": "worker", "profile": "default", "handle": "worker"},
            {"member_id": "reviewer", "profile": "reviewer", "handle": "reviewer"},
        ])
        service.send(room_id=ROOM_ID, event_id="source", payload={"text": "Review", "thread_id": "thread"})
        binding = service.bindings()[0]
        identity = state.list_tasks(store, placement="profile", room_id=ROOM_ID, status="queued")[0]["identity"]
        now = [time.time()]
        service.runtime.clock = lambda: now[0]
        service.runtime.unavailable_retry_min_seconds = 2
        service.runtime.unavailable_retry_max_seconds = 8
        lease = state.acquire_lease(
            store, placement="profile", room_id=ROOM_ID, gateway_id=binding.gateway_id,
            authority_epoch=1, process_generation="old-process", ttl_seconds=1, clock=lambda: now[0],
        )
        attempt = state.start_task(
            store, identity, lease, placement="profile",
            expected_cancel_generation=0, clock=lambda: now[0],
        )
        now[0] += 2
        lease = service.runtime._ensure_lease(binding)
        state.recover_room(store, lease, placement="profile", clock=lambda: now[0])
        state.defer_indeterminate_task(
            store, identity, lease, placement="profile",
            expected_execution_generation=attempt.execution_generation, expected_cancel_generation=0,
            reason="member_unavailable", clock=lambda: now[0],
        )
        row = state.get_task(store, identity, placement="profile")
        assert row["status"] == "deferred"
        assert row["result"] == {"reason": "member_unavailable", "retryable": True}
        # The member's daemon cannot confirm the Stop of this deferred turn.
        monkeypatch.setattr(service.runtime, "confirm_deferred_stop", lambda room_id, task: False)
        wakeups: list[float] = []
        service.runtime.wakeup = lambda: wakeups.append(now[0])

        # The service-level Stop leaves the turn deferred and records the durable Stop fence.
        assert service.stop_room(ROOM_ID, cancel_id="stop-1") == 0
        after_stop = state.get_task(store, identity, placement="profile")
        assert after_stop["status"] == "deferred"
        assert after_stop["cancel_id"] is None
        assert after_stop["execution_generation"] == 1
        events = hosted_rooms.read_events(
            store, placement="profile", room_id=ROOM_ID, since_seq=0, limit=50)["events"]
        fence = max(int(event["seq"]) for event in events if event["kind"] == "room.stop_requested")
        assert int(row["payload"]["source_event_seq"]) < fence
        wakeups.clear()  # stop_room itself wakes the runtime; prepare_room must not

        # prepare_room still plans the turn from inside the fence: it must not wake or arm a retry.
        task = service_module.discussion.reconstruct_task_plan(
            service._room(ROOM_ID), service._events(ROOM_ID), row, local_profiles=service.local_profiles())
        decision = service_module.discussion.DiscussionDecision(
            status="task", reason="member_turn", source_event_seq=int(row["payload"]["source_event_seq"]), task=task)
        monkeypatch.setattr(service_module.discussion, "plan_next_task", lambda *a, **k: decision)
        monkeypatch.setattr(service, "_publish_terminal_tasks", lambda room, snapshot, *, waiting_sources: False)
        now[0] = float(after_stop["updated_at"]) + 100
        service.prepare_room(binding)
        assert wakeups == []
        final = state.get_task(store, identity, placement="profile")
        assert final["status"] == "deferred"
        assert final["execution_generation"] == 1
        assert not service.runtime.deferred_retry_due(final)
        assert (ROOM_ID, identity.task_id) not in service.runtime._deferred_retries
    finally:
        handle.close()


def test_stop_fence_past_the_first_event_page_still_fences_the_turn(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(runtime_module, "_ROOM_EVENT_PAGE", 2)
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        # Pad the room log well past one page, then record the Stop the retry must respect.
        for i in range(250):
            hosted_rooms.append_event(
                store, placement="profile", room_id=ROOM_ID, event_id=f"pad:{i}", kind="room.activity",
                actor={"kind": "gateway", "id": BINDING.gateway_id},
                payload={"status": "settled", "reason_code": "ok", "thread_id": "t", "discussion_event_id": "d1"},
                authority_gateway_id=BINDING.gateway_id, authority_epoch=BINDING.authority_epoch)
        stop = hosted_rooms.request_room_stop(
            store, placement="profile", room_id=ROOM_ID, cancel_id="stop-past-page",
            expected_gateway_id=BINDING.gateway_id, expected_epoch=BINDING.authority_epoch)
        stop_seq = int(stop["seq"])
        assert stop_seq > 250

        now = [100.0]
        identity = _identity("task-paginated")
        rpc = FakeSessionRPC()
        runtime = _deferred_task(store, now, identity, rpc=rpc)
        row = state.get_task(store, identity, placement="profile")
        assert row["status"] == "deferred"
        assert runtime._stopped_through_seq(ROOM_ID) == stop_seq
        assert runtime._behind_stop_fence(ROOM_ID, row)

        for moment in (112.0, 130.0, 300.0):
            now[0] = moment
            runtime._process_room(BINDING)
        final = state.get_task(store, identity, placement="profile")
        assert final["status"] == "deferred"
        assert final["execution_generation"] == 1
        assert not [call for call in rpc.calls if call[0] == "submit"]
        assert not runtime.deferred_retry_due(final)
    finally:
        handle.close()


def test_unconfirmed_stop_is_recorded_when_the_fence_read_fails(tmp_path: Path):
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        identity = _identity("task-read-fail")
        rpc = FakeSessionRPC()
        runtime = _deferred_task(store, now, identity, rpc=rpc)
        runtime.confirm_deferred_stop = lambda room_id, task: False
        real = runtime._stopped_through_seq
        failures = [1]

        def flaky(room_id):
            if failures[0] > 0:
                failures[0] -= 1
                raise RuntimeError("database is locked")
            return real(room_id)

        runtime._stopped_through_seq = flaky
        now[0] = 108.5
        after = runtime.cancel(identity, cancel_id="stop-read-fail", acknowledge=True)
        assert after["status"] == "deferred"
        assert after["cancel_id"] is None
        assert failures[0] == 0
        assert "could not read the stop fence" in (runtime.status()["last_error"] or "")
        events = hosted_rooms.read_events(
            store, placement="profile", room_id=ROOM_ID, since_seq=0, limit=50)["events"]
        assert [event["kind"] for event in events].count("room.stop_requested") == 1

        # Reads recover: the durable Stop is now found and the turn stays deferred.
        runtime._stopped_through_seq = real
        for moment in (120.0, 150.0, 200.0):
            now[0] = moment
            runtime._process_room(BINDING)
        final = state.get_task(store, identity, placement="profile")
        assert final["status"] == "deferred"
        assert final["execution_generation"] == 1
        assert not [call for call in rpc.calls if call[0] == "submit"]
        assert not runtime.deferred_retry_due(final)
    finally:
        handle.close()


def test_a_stuck_deferred_turn_does_not_starve_another(tmp_path: Path, monkeypatch):
    _never_sent(monkeypatch)
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        stuck = _identity("task-a-stuck")
        ready = _identity("task-b-ready")
        rpc = FakeSessionRPC()

        # First turn: its attempt is abandoned when the runtime takes the room over, so the
        # runtime defers it behind the indeterminate-lease deadline.
        state.admit_task(
            store, stuck, placement="profile",
            payload={"target_profile": PROFILE, "prompt": "Inspect.", "source_event_seq": 1},
            clock=lambda: now[0])
        first_lease = state.acquire_lease(
            store, placement="profile", room_id=ROOM_ID, gateway_id=BINDING.gateway_id,
            authority_epoch=BINDING.authority_epoch, process_generation="old-process",
            ttl_seconds=1, clock=lambda: now[0])
        state.start_task(
            store, stuck, first_lease, placement="profile",
            expected_cancel_generation=0, clock=lambda: now[0])
        now[0] = 102.0
        runtime = _runtime(
            store, rpc, clock=lambda: now[0], lease_ttl_seconds=30, remote_member=lambda *_: True,
            indeterminate_defer_seconds=5, unavailable_retry_min_seconds=2,
            unavailable_retry_max_seconds=8,
        )
        runtime._process_room(BINDING)
        now[0] = 108.0
        runtime._process_room(BINDING)
        assert state.get_task(store, stuck, placement="profile")["status"] == "deferred"

        # Second turn: started under the runtime's own lease, then abandoned once that lease
        # expires and the runtime reclaims the room under a newer generation.
        state.admit_task(
            store, ready, placement="profile",
            payload={"target_profile": PROFILE, "prompt": "Inspect.", "source_event_seq": 1},
            clock=lambda: now[0])
        state.start_task(
            store, ready, runtime._ensure_lease(BINDING), placement="profile",
            expected_cancel_generation=0, clock=lambda: now[0])
        now[0] = 139.0
        runtime._process_room(BINDING)
        assert state.get_task(store, ready, placement="profile")["status"] == "indeterminate"
        now[0] = 145.0
        retry = runtime._retry_deferred

        def unreachable(binding, task, lease, **kwargs):
            if task["identity"].task_id == stuck.task_id:
                raise RuntimeError("member route unreachable")
            return retry(binding, task, lease, **kwargs)

        monkeypatch.setattr(runtime, "_retry_deferred", unreachable)
        runtime._process_room(BINDING)
        for identity in (stuck, ready):
            assert state.get_task(store, identity, placement="profile")["status"] == "deferred"

        for moment in (146.0, 148.0, 150.0, 160.0, 180.0):
            now[0] = moment
            runtime._process_room(BINDING)
        assert state.get_task(store, stuck, placement="profile")["status"] == "deferred"
        assert state.get_task(store, ready, placement="profile")["status"] == "settled"
        assert [call[0] for call in rpc.calls].count("submit") == 1
    finally:
        handle.close()


def _deferred_turn_behind_indeterminate(store, now, rpc: FakeSessionRPC):
    """Defer turn A (member unavailable) while turn B stays unresolved indeterminate."""
    a, b = _identity("task-a"), _identity("task-b")
    state.admit_task(
        store, a, placement="profile",
        payload={"target_profile": PROFILE, "prompt": "A", "source_event_seq": 1},
        clock=lambda: now[0])
    old = state.acquire_lease(
        store, placement="profile", room_id=ROOM_ID, gateway_id=BINDING.gateway_id,
        authority_epoch=BINDING.authority_epoch, process_generation="old-process",
        ttl_seconds=1, clock=lambda: now[0])
    state.start_task(store, a, old, placement="profile", expected_cancel_generation=0,
                     clock=lambda: now[0])
    now[0] += 2
    runtime = _runtime(
        store, rpc, clock=lambda: now[0], lease_ttl_seconds=30, poll_interval_seconds=0.1,
        remote_member=lambda *_: True,
        indeterminate_defer_seconds=600.0,
        unavailable_retry_min_seconds=2, unavailable_retry_max_seconds=8,
    )
    lease = runtime._ensure_lease(BINDING)
    state.recover_room(store, lease, placement="profile", clock=lambda: now[0])
    state.defer_indeterminate_task(
        store, a, lease, placement="profile", expected_execution_generation=1,
        expected_cancel_generation=0, reason=state.NOT_REACHED_REASON, clock=lambda: now[0])
    assert state.get_task(store, a, placement="profile")["status"] == "deferred"
    state.admit_task(
        store, b, placement="profile",
        payload={"target_profile": PROFILE, "prompt": "B", "source_event_seq": 2},
        clock=lambda: now[0])
    state.start_task(store, b, runtime._ensure_lease(BINDING), placement="profile",
                     expected_cancel_generation=0, clock=lambda: now[0])
    now[0] += 31  # the runtime's lease expires, so recovery leaves B indeterminate
    lease = runtime._ensure_lease(BINDING)
    state.recover_room(store, lease, placement="profile", clock=lambda: now[0])
    assert state.get_task(store, b, placement="profile")["status"] == "indeterminate"
    return runtime, a, b


def test_prepare_room_wakeup_does_not_spin_worker_behind_indeterminate(tmp_path: Path):
    """A due deferred wakeup must not turn a pass that returns early into a zero-delay spin."""
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        runtime, a, b = _deferred_turn_behind_indeterminate(store, now, FakeSessionRPC())
        wakeups: list[float] = []
        runtime.wakeup = lambda: wakeups.append(now[0])

        def prepare_room(binding):
            # Mirrors HostedRoomService.prepare_room's deferred branch.
            for row in runtime._tasks(binding, "deferred"):
                if runtime.deferred_retry_due(row, claim=True):
                    runtime.wakeup()
                    return

        runtime.prepare_room = prepare_room
        row_a = state.get_task(store, a, placement="profile")
        assert runtime.deferred_retry_due(row_a, claim=True) is False  # arms now + 2s
        now[0] += 2  # due, while B still keeps the retry path out of reach

        passes = [0]
        original = runtime._process_room

        def counted(binding):
            passes[0] += 1
            return original(binding)

        runtime._process_room = counted
        poll = runtime.poll_interval_seconds
        runtime.start()
        started = time.monotonic()
        time.sleep(1.0)  # health: allow HX013 -- this test measures poll-loop wake frequency in wall time
        runtime.stop(timeout=5.0)
        wall = time.monotonic() - started
        cycles = runtime.status()["cycles"]

        # The frozen clock never reaches the claimed window again: prepare_room wakes once,
        # then every pass is an ordinary poll rather than a zero-delay loop.
        assert wakeups == [now[0]]
        assert passes[0] <= wall / poll + 2
        assert cycles <= wall / poll + 2
        assert state.get_task(store, a, placement="profile")["status"] == "deferred"
        assert state.get_task(store, b, placement="profile")["status"] == "indeterminate"
    finally:
        handle.close()


def test_deferred_wakeup_claim_rearms_after_a_delay_and_is_not_lost(tmp_path: Path):
    handle = open_persistence(profile_scope(home=tmp_path / ".hermes"))
    try:
        store = handle
        _create_room(store)
        now = [100.0]
        rpc = FakeSessionRPC()
        runtime, a, _ = _deferred_turn_behind_indeterminate(store, now, rpc)
        row_a = state.get_task(store, a, placement="profile")
        assert runtime.deferred_retry_due(row_a, claim=True) is False  # arms now + 2s
        now[0] += 2
        assert runtime.deferred_retry_due(
            state.get_task(store, a, placement="profile"), claim=True) is True

        # The pass that claimed returns before the retry path: the claim is not consumed there.
        runtime._process_room(BINDING)
        assert state.get_task(store, a, placement="profile")["status"] == "deferred"
        assert not [call for call in rpc.calls if call[0] == "submit"]

        # Inside the claimed delay no second wake is due; one delay later it re-arms.
        now[0] += 1.9
        assert runtime.deferred_retry_due(
            state.get_task(store, a, placement="profile"), claim=True) is False
        now[0] += 0.1
        assert runtime.deferred_retry_due(
            state.get_task(store, a, placement="profile"), claim=True) is True

        # Once the blocker resolves on its own deadline the retry still runs (not lost).
        now[0] += 600.0
        runtime._process_room(BINDING)
        settled = state.get_task(store, a, placement="profile")
        assert settled["status"] == "settled"
        assert settled["result"]["text"] == "Finished once."
        assert [call[0] for call in rpc.calls].count("submit") == 1
    finally:
        handle.close()
