"""Behavior tests for cancel_pending_restart and waiting-prompt annotation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway.restart_when_idle import cancel_pending_restart, request_service_restart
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

    assert cancel_pending_restart(runner) is True
    await asyncio.sleep(0)
    assert runner._restart_requested is False
    assert runner._restart_task_started is False
    assert runner._restart_task is None
    assert runner.status_writes[-1] == "running"
    assert runner.stop_calls == 0

    # Subsequent cancellation is a clean no-op, and a new restart request works.
    assert cancel_pending_restart(runner) is False
    assert request_service_restart(runner) is True
    assert cancel_pending_restart(runner) is True
    await asyncio.sleep(0)


def test_cancel_pending_restart_refuses_once_draining_or_stopping() -> None:
    draining = _DummyRunner(active=1)
    draining._restart_requested = True
    draining._draining = True
    assert cancel_pending_restart(draining) is False

    stopping = _DummyRunner(active=1)
    stopping._restart_requested = True
    stopping._stop_task = object()
    assert cancel_pending_restart(stopping) is False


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
