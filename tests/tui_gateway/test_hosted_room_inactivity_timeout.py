"""Tests for Group Chat inactivity-based turn timeouts and safety caps."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gateway import hosted_room_driver as state
from gateway import hosted_rooms
from persistence.gateway.hosted_rooms import HostedTaskIdentity
from persistence_assembly import open_persistence, profile_scope
from tui_gateway.hosted_room_driver import HostedRoomBinding, HostedRoomRuntime
from tui_gateway.hosted_room_server_rpc import HostedRoomServerRPC
from tui_gateway.hosted_room_service import HostedRoomService

from tests.tui_gateway.test_hosted_room_driver_runtime import (
    BINDING,
    PROFILE,
    ROOM_ID,
    FakeSessionRPC,
    RecordingTurnLocks,
    _admit,
    _identity,
    _runtime,
    _wait_for,
)


@pytest.fixture(name="store")
def store_fixture(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path))
    yield handle
    handle.close()


@pytest.fixture
def db(tmp_path: Path, store) -> Path:
    path = tmp_path / "state.db"
    hosted_rooms.create_room(
        store,
        placement="profile",
        room_id=ROOM_ID,
        name="Inactivity timeout room",
        members=[{"profile": PROFILE, "handle": PROFILE}],
        authority_gateway_id=BINDING.gateway_id,
        now=time.time(),
    )
    return path


class _ProgressSessionRPC(FakeSessionRPC):
    def __init__(self, *, info_hook=None) -> None:
        super().__init__(auto_complete=False)
        self.info_hook = info_hook
        self.info_count = 0

    def info(self, *, profile: str, session_id: str, source: str) -> dict[str, Any]:
        result = dict(super().info(profile=profile, session_id=session_id, source=source))
        self.info_count += 1
        if self.info_hook is not None:
            result.update(self.info_hook(self, result, self.info_count))
        return result


def test_productive_turn_with_progress_survives_past_inactivity_timeout(db: Path, store):
    identity = _identity("task-productive")
    _admit(store, identity)
    started = [None]
    completed = [False]

    def on_info(rpc: _ProgressSessionRPC, _res: dict[str, Any], count: int) -> dict[str, Any]:
        if started[0] is None:
            started[0] = time.monotonic()
        elapsed = time.monotonic() - started[0]
        # Advance progress_at past 2x the inactivity timeout (0.06s), then settle cleanly.
        if elapsed >= 0.14 and not completed[0]:
            completed[0] = True
            rpc.complete(identity.task_id, content="Completed long productive run.")
            return {}
        return {"progress_at": time.time(), "tool": f"tool_{count}"}

    rpc = _ProgressSessionRPC(info_hook=on_info)
    runtime = _runtime(
        store,
        rpc,
        active_poll_interval_seconds=0.015,
        turn_timeout_seconds=0.06,
        max_turn_wall_seconds=1.0,
    )

    runtime.start()
    _wait_for(lambda: state.get_task(store, identity, placement="profile")["status"] == "settled")
    assert runtime.stop(timeout=5.0)

    settled = state.get_task(store, identity, placement="profile")
    assert settled["result"]["text"] == "Completed long productive run."
    assert not [c for c in rpc.calls if c[0] == "interrupt"]


def test_stalled_turn_after_initial_progress_fails_on_inactivity_deadline(db: Path, store):
    identity = _identity("task-stalled")
    _admit(store, identity)
    frozen_progress = time.time()

    def on_info(_rpc: _ProgressSessionRPC, _res: dict[str, Any], _count: int) -> dict[str, Any]:
        # Report the exact same frozen timestamp/tool forever -> turn is wedged.
        return {"progress_at": frozen_progress, "tool": "terminal"}

    rpc = _ProgressSessionRPC(info_hook=on_info)
    runtime = _runtime(
        store,
        rpc,
        active_poll_interval_seconds=0.01,
        turn_timeout_seconds=0.06,
        max_turn_wall_seconds=1.0,
    )

    runtime.start()
    _wait_for(lambda: state.get_task(store, identity, placement="profile")["status"] == "failed")
    assert runtime.stop(timeout=5.0)

    failed = state.get_task(store, identity, placement="profile")
    assert failed["result"]["reason_code"] == "turn_deadline_exceeded"
    assert failed["result"]["timeout_seconds"] == 0.06
    assert "deadline_kind" not in failed["result"]
    assert failed["cancel_id"] == "deadline:1"


def test_endless_tool_loop_is_stopped_by_max_turn_wall_seconds(db: Path, store):
    identity = _identity("task-loop")
    _admit(store, identity)

    def on_info(_rpc: _ProgressSessionRPC, _res: dict[str, Any], count: int) -> dict[str, Any]:
        # Always emits fresh progress so inactivity deadline keeps sliding forward.
        return {"progress_at": time.time(), "tool": f"loop_tool_{count}"}

    rpc = _ProgressSessionRPC(info_hook=on_info)
    runtime = _runtime(
        store,
        rpc,
        active_poll_interval_seconds=0.01,
        turn_timeout_seconds=0.05,
        max_turn_wall_seconds=0.14,
    )

    runtime.start()
    _wait_for(lambda: state.get_task(store, identity, placement="profile")["status"] == "failed")
    assert runtime.stop(timeout=5.0)

    failed = state.get_task(store, identity, placement="profile")
    assert failed["result"]["reason_code"] == "turn_deadline_exceeded"
    assert failed["result"]["deadline_kind"] == "max_wall"
    assert failed["result"]["max_wall_seconds"] == 0.14
    assert failed["cancel_id"] == "deadline:wall:1"


def test_waiting_for_approval_pauses_inactivity_clock_until_approved(db: Path, store):
    identity = _identity("task-approval")
    _admit(store, identity)
    started = [None]
    completed = [False]

    def on_info(rpc: _ProgressSessionRPC, _res: dict[str, Any], _count: int) -> dict[str, Any]:
        if started[0] is None:
            started[0] = time.monotonic()
        elapsed = time.monotonic() - started[0]
        if elapsed < 0.14:
            return {
                "status": "waiting_for_approval",
                "pending_approval": {"request_id": "req-1", "command": "pytest", "choices": ["once", "deny"]},
            }
        if not completed[0]:
            completed[0] = True
            rpc.complete(identity.task_id, content="Approved and finished.")
        return {"progress_at": time.time()}

    rpc = _ProgressSessionRPC(info_hook=on_info)
    runtime = _runtime(
        store,
        rpc,
        active_poll_interval_seconds=0.015,
        turn_timeout_seconds=0.06,
        max_turn_wall_seconds=1.0,
    )

    runtime.start()
    _wait_for(lambda: state.get_task(store, identity, placement="profile")["status"] == "settled")
    assert runtime.stop(timeout=5.0)

    settled = state.get_task(store, identity, placement="profile")
    assert settled["result"]["text"] == "Approved and finished."


def test_legacy_peer_without_progress_at_keeps_fixed_turn_timeout(db: Path, store):
    identity = _identity("task-legacy")
    _admit(store, identity)
    rpc = FakeSessionRPC(auto_complete=False)
    runtime = _runtime(
        store,
        rpc,
        active_poll_interval_seconds=0.01,
        turn_timeout_seconds=0.05,
        max_turn_wall_seconds=1.0,
    )

    runtime.start()
    _wait_for(lambda: state.get_task(store, identity, placement="profile")["status"] == "failed")
    assert runtime.stop(timeout=5.0)

    failed = state.get_task(store, identity, placement="profile")
    assert failed["result"]["reason_code"] == "turn_deadline_exceeded"
    assert failed["cancel_id"] == "deadline:1"


def test_service_reads_hosted_rooms_timeouts_and_guards_clamping(tmp_path: Path, monkeypatch, store):
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "0")
    service_zero = HostedRoomService(
        SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock()),
        store=store,
        placement="profile",
    )
    assert service_zero.runtime.turn_timeout_seconds == 1830.0
    assert service_zero.runtime.max_turn_wall_seconds == 14400.0

    (tmp_path / "config.yaml").write_text(
        "hosted_rooms:\n"
        "  turn_inactivity_timeout_seconds: 900\n"
        "  turn_max_wall_seconds: 300\n",
        encoding="utf-8",
    )
    service_clamped = HostedRoomService(
        SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock()),
        store=store,
        placement="profile",
    )
    assert service_clamped.runtime.turn_timeout_seconds == 900.0
    # max_wall is clamped up to inactivity timeout so it never contradicts it.
    assert service_clamped.runtime.max_turn_wall_seconds == 900.0

    (tmp_path / "config.yaml").write_text(
        "hosted_rooms:\n"
        "  turn_inactivity_timeout_seconds: 600\n"
        "  turn_max_wall_seconds: 10800\n",
        encoding="utf-8",
    )
    service_custom = HostedRoomService(
        SimpleNamespace(_methods={}, _sessions={}, _sessions_lock=threading.Lock()),
        store=store,
        placement="profile",
    )
    assert service_custom.runtime.turn_timeout_seconds == 600.0
    assert service_custom.runtime.max_turn_wall_seconds == 10800.0


def test_past_execution_deadline_respects_recent_activity_and_max_wall(db: Path, store):
    now = [100.0]
    identity = _identity("task-recovery")
    task = {
        "identity": identity,
        "execution_generation": 1,
        "started_at": 100.0,
    }
    runtime = _runtime(
        store,
        FakeSessionRPC(),
        clock=lambda: now[0],
        turn_timeout_seconds=60.0,
        max_turn_wall_seconds=180.0,
    )

    now[0] = 170.0
    # Without activity, past started_at + 60s -> expired.
    assert runtime._past_execution_deadline(task) is True
    # With recent activity at t=150, 170 < 150 + 60 -> still alive.
    assert runtime._past_execution_deadline(task, last_activity_at=150.0) is False

    now[0] = 280.0
    # Even with very recent activity at t=275, started_at + 180s wall cap is hit.
    assert runtime._past_execution_deadline(task, last_activity_at=275.0) is True
    assert runtime._wall_deadline_exceeded(task) is True


def test_server_rpc_info_exposes_progress_at_from_session_record(tmp_path: Path):
    lock = threading.Lock()
    server = SimpleNamespace(
        _sessions={
            "s1": {
                "session_key": "sess-1",
                "running": True,
                "history_lock": lock,
                "_hosted_room_task": {"task_id": "t-1"},
                "progress_at": 1234.5,
            }
        },
        _sessions_lock=threading.Lock(),
    )
    rpc = HostedRoomServerRPC(server, db_path=tmp_path / "state.db", root=tmp_path, placement="profile")
    info = rpc.info(profile="ops", session_id="sess-1", source="bot_room")
    assert info["active"] is True
    assert info["task_id"] == "t-1"
    assert info["progress_at"] == 1234.5
