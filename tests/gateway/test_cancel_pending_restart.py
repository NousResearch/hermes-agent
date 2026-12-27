"""Behavior tests for cancel_update_pause and waiting-prompt annotation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from gateway.restart_when_idle import cancel_update_pause, request_restart, request_service_restart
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


@pytest.mark.asyncio
async def test_a_held_plugin_reload_runs_only_once_no_restart_is_left() -> None:
    """A cancelled pause and a restart that failed before its stop both leave the gateway serving, so the
    reload held for them runs once. A restored ``/restart`` is still pending and keeps holding it."""
    runner = _DummyRunner(active=1)
    replays: list[tuple] = []
    runner._schedule_platform_reconcile = lambda *args: replays.append((*args, runner._restart_requested))

    assert request_restart(runner, detached=True, via_service=False) is True
    assert request_service_restart(runner) is True  # the update pause adopts the /restart
    runner._deferred_plugin_reload = True
    assert cancel_update_pause(runner) == {"cancelled": False, "plan_restored": True}
    assert replays == [] and runner._deferred_plugin_reload is True
    assert cancel_update_pause(runner) == {"cancelled": True, "plan_restored": False}
    assert replays == [(None, "plugin-reloaded", False)] and runner._deferred_plugin_reload is False

    def probe_fails() -> int:
        raise RuntimeError("idle probe failed")

    runner._awaitable_work_count = probe_fails
    runner._deferred_plugin_reload = True
    assert request_restart(runner, detached=False, via_service=True) is True
    await asyncio.wait_for(runner._restart_task, 5.0)
    assert replays == [(None, "plugin-reloaded", False)] * 2 and runner._deferred_plugin_reload is False
    assert runner.stop_calls == 0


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
@pytest.mark.parametrize("delivered", [True, False])
async def test_store_cancel_undoes_only_its_own_pause_when_the_reply_is_lost(tmp_path, monkeypatch, delivered):
    import os

    import gateway.control_socket as control
    import hermes_cli.gateway
    from gateway.restart_when_idle import request_restart
    from gateway.run_bootstrap import _start_gateway_start_control_socket
    from hermes_cli import update_lock, windows_package_update_gateways as release

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(update_lock, "update_marker_path", lambda: tmp_path / "marker")
    monkeypatch.setattr(release, "package_full_name", lambda *args: "Hermes")
    monkeypatch.setattr(release, "_wait_for_release", lambda *args: [{"pid": os.getpid()}])
    monkeypatch.setattr(hermes_cli.gateway, "find_profile_gateway_processes",
                        lambda: [SimpleNamespace(pid=os.getpid(), profile="default", path=tmp_path)])
    query = control.query_gateway_control_checked
    pending = {}

    def drop_reply(home, verb, **kwargs):
        if verb == "pause-for-update":
            pending.update(kwargs)
            if delivered:
                query(home, verb, **kwargs)
            return None, True
        return query(home, verb, **kwargs)

    monkeypatch.setattr(control, "query_gateway_control_checked", drop_reply)
    runner = _DummyRunner(active=1)
    server = await _start_gateway_start_control_socket(runner)
    assert server is not None
    record = tmp_path / "pause.json"
    try:
        if not delivered:
            assert request_restart(runner, detached=True, via_service=False)
        result = await asyncio.to_thread(release.pause, os.getpid(), record, wait_seconds=1)
        assert runner._restart_requested and not result["all_exited"]
        assert not result["gateways"][0]["paused"]  # no ACK for the relaunch waiter
        await asyncio.to_thread(release.cancel, record)
        assert not record.exists()
        assert runner._restart_requested is not delivered
        # Even a request still queued at rollback must not start or adopt a restart later.
        late, _ = await asyncio.to_thread(query, tmp_path, "pause-for-update", **pending)
        assert late and not late["pausing"]
        assert runner._restart_detached is not delivered
    finally:
        cancel_update_pause(runner)
        server.stop()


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

        # A1: cancel-update-pause must dispatch cleanly through GatewayControlServer without params.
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
