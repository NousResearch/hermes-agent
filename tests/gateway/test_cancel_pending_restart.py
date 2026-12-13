"""Behavior tests for cancel_update_pause and waiting-prompt annotation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway.restart_when_idle import cancel_update_pause, request_service_restart
from gateway.session_runtime_workers import annotate_waiting_prompts


class _DummyRunner:
    def __init__(self, *, active: int = 1) -> None:
        self._active = active
        self._restart_task_started = False
        self._restart_requested = False
        self._restart_detached = False
        self._restart_via_service = False
        self._restart_task = None
        self._restart_force_event = None
        self._stop_task = None
        self._draining = False
        self._external_drain_active = False
        self._restart_after_turn_timeout = 1800.0
        self._restart_drain_timeout = 30.0
        self._cron_drain_timeout = 30.0
        self.status_writes: list[str] = []
        self.stop_calls: int = 0
        self.config = SimpleNamespace(multiplex_profiles=False)
        self.session_ticket_store = None
        self.session_authorities = SimpleNamespace()

    def served_profile_names(self) -> list[str]:
        return ["default"]

    def session_runtime_descriptor(self) -> dict:
        return {"state": "running", "capabilities": []}

    def _awaitable_work_count(self) -> int:
        return self._active

    def _describe_active_work(self) -> list[dict]:
        return [{"kind": "chat", "session": "agent:default:local:dm:local-1"}] if self._active else []

    def _serving_state(self) -> str:
        return "running"

    def _scale_to_zero_status(self, state: str, _err_msg: str) -> None:
        self.status_writes.append(state)

    async def stop(self, **_kwargs) -> None:
        self.stop_calls += 1


@pytest.mark.asyncio
async def test_cancel_pending_restart_clears_wait_and_allows_future_restart() -> None:
    runner = _DummyRunner(active=1)
    assert request_service_restart(runner) is True
    await asyncio.sleep(0)
    assert runner._restart_requested is True
    assert runner._restart_task is not None

    assert cancel_update_pause(runner) == {"cancelled": True, "plan_restored": False}
    await asyncio.sleep(0)
    assert runner._restart_requested is False
    assert runner._restart_task_started is False
    assert runner._restart_task is None
    assert runner.status_writes[-1] == "running"
    assert runner.stop_calls == 0

    # Subsequent cancellation is a clean no-op, and a new restart request works.
    assert cancel_update_pause(runner) == {"cancelled": False, "plan_restored": False}
    assert request_service_restart(runner) is True
    assert cancel_update_pause(runner) == {"cancelled": True, "plan_restored": False}
    await asyncio.sleep(0)


def test_cancel_pending_restart_refuses_once_draining_or_stopping() -> None:
    draining = _DummyRunner(active=1)
    draining._restart_requested = True
    draining._draining = True
    assert cancel_update_pause(draining) == {"cancelled": False, "plan_restored": False}

    stopping = _DummyRunner(active=1)
    stopping._restart_requested = True
    stopping._stop_task = object()
    assert cancel_update_pause(stopping) == {"cancelled": False, "plan_restored": False}


def test_annotate_waiting_prompts_marks_only_sessions_with_open_prompts() -> None:
    prompted_live = SimpleNamespace(
        route="agent:dev:local:dm:local-parked",
        controls=SimpleNamespace(waiting_kinds=lambda: ["approval"]),
    )
    busy_live = SimpleNamespace(
        route="agent:dev:local:dm:local-running",
        controls=SimpleNamespace(waiting_kinds=list),
    )
    authority = SimpleNamespace(
        sessions={
            "local-parked": prompted_live,
            "local-running": busy_live,
        }
    )
    runner = SimpleNamespace(session_authorities=[authority])
    units = [
        {"kind": "chat", "session": "agent:dev:local:dm:local-parked"},
        {"kind": "chat", "session": "agent:dev:local:dm:local-running"},
        {"kind": "cron", "job_id": "nightly"},
    ]

    annotated = annotate_waiting_prompts(runner, units)
    assert annotated[0].get("waiting_for_user") is True
    assert not annotated[1].get("waiting_for_user")
    assert not annotated[2].get("waiting_for_user")


@pytest.mark.asyncio
async def test_control_socket_dispatches_cancel_update_pause_and_only_if_draining(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real GatewayControlServer socket dispatcher for A1 & A6."""
    from gateway.control_socket import cancel_gateway_update_pause, pause_gateway_for_update
    from gateway.run_bootstrap import _start_gateway_start_control_socket

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    runner = _DummyRunner(active=1)

    server = await _start_gateway_start_control_socket(runner)
    assert server is not None
    try:
        # A6: only_if_draining=True must NOT force-stop a gateway that is not draining.
        not_draining = await asyncio.to_thread(
            pause_gateway_for_update, tmp_path, force=True, only_if_draining=True, timeout=3.0,
        )
        assert isinstance(not_draining, dict)
        assert not_draining.get("not_draining") is True
        assert not_draining.get("pausing") is False
        assert runner._restart_requested is False

        # Start a drain wait over the real control socket.
        paused = await asyncio.to_thread(pause_gateway_for_update, tmp_path, timeout=3.0)
        assert isinstance(paused, dict)
        assert paused.get("pausing") is True
        assert runner._restart_requested is True

        # A1: cancel-update-pause must dispatch cleanly through GatewayControlServer (0-arg handler).
        cancelled = await asyncio.to_thread(cancel_gateway_update_pause, tmp_path, timeout=3.0)
        assert isinstance(cancelled, dict)
        assert cancelled.get("cancelled") is True
        assert runner._restart_requested is False

        # A6: adopting a pre-existing user `/restart` reports adopted_existing=True and cancelling
        # the update pause restores the user's prior detached plan instead of erasing `/restart`.
        from gateway.restart_when_idle import request_restart
        assert request_restart(runner, detached=True, via_service=False) is True
        await asyncio.sleep(0)
        adopted = await asyncio.to_thread(pause_gateway_for_update, tmp_path, timeout=3.0)
        assert isinstance(adopted, dict)
        assert adopted.get("pausing") is True
        assert adopted.get("adopted_existing") is True
        assert runner._restart_detached is False
        assert runner._restart_via_service is True

        restored = await asyncio.to_thread(cancel_gateway_update_pause, tmp_path, timeout=3.0)
        assert isinstance(restored, dict)
        assert restored.get("cancelled") is False
        assert restored.get("plan_restored") is True
        assert runner._restart_requested is True
        assert runner._restart_detached is True
        assert runner._restart_via_service is False
        # Clean up the pending restart task before stopping the loop.
        assert cancel_update_pause(runner) == {"cancelled": True, "plan_restored": False}
        await asyncio.sleep(0)
    finally:
        server.stop()
