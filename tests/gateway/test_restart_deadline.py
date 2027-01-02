import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.gateway.restart_test_helpers import make_restart_runner


def _deadline_runner(max_wait):
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._launch_detached_restart_command = AsyncMock()
    if max_wait is not None:
        runner._restart_idle_max_wait_s = max_wait
    runner._restart_drain_timeout = runner._cron_drain_timeout = 30.0
    return runner


def _record_call_later(monkeypatch, delays):
    loop = asyncio.get_running_loop()
    call_later = loop.call_later

    def record(delay, callback, *args):
        handle = call_later(delay, callback, *args)
        if getattr(callback, "__name__", "") == "expire":
            delays.append((delay, handle))
        return handle

    monkeypatch.setattr(loop, "call_later", record)


def test_restart_idle_deadline_is_off_by_default():
    from gateway.restart import DEFAULT_GATEWAY_RESTART_IDLE_MAX_WAIT

    assert DEFAULT_GATEWAY_RESTART_IDLE_MAX_WAIT == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("max_wait", [None, 0.0])
async def test_default_restart_waits_for_idle_without_deadline(monkeypatch, caplog, max_wait):
    runner = _deadline_runner(max_wait)
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()
    delays = []
    _record_call_later(monkeypatch, delays)

    assert runner.request_restart(detached=False, via_service=True)
    await asyncio.sleep(0.35)  # health: allow HX013 -- asserts that nothing happens; there is no signal to wait for
    assert not delays
    assert not runner._restart_task.done()
    assert not runner._restart_force_event.is_set()
    runner.stop.assert_not_awaited()

    runner._running_agents.clear()
    await asyncio.wait_for(runner._restart_task, timeout=0.75)
    assert runner._restart_drain_timeout == runner._cron_drain_timeout == 30.0
    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    assert "Restart idle deadline reached" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("blocker", ["chat", "delegation"])
async def test_configured_deadline_uses_force_stop_and_preserves_relaunch_plan(monkeypatch, caplog, blocker):
    runner = _deadline_runner(0.1)
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()
    delegations = []
    monkeypatch.setattr("agent.subagents.background.list_async_delegations", lambda: delegations)

    assert runner.request_restart(detached=True, via_service=False)
    await asyncio.sleep(0)
    assert not runner._draining
    if blocker == "delegation":
        runner._running_agents.clear()
        delegations.append({"status": "running", "delegation_id": "new-delegation"})
    assert not runner.request_restart(detached=False, via_service=True)
    await asyncio.wait_for(runner._restart_task, timeout=0.75)

    assert runner._draining
    assert runner._restart_drain_timeout == runner._cron_drain_timeout == 0.0
    runner._launch_detached_restart_command.assert_awaited_once_with()
    runner.stop.assert_awaited_once_with(restart=True, detached_restart=True, service_restart=False)
    assert "Restart idle deadline reached" in caplog.text
    assert blocker in caplog.text


@pytest.mark.asyncio
async def test_process_watcher_holds_default_restart_until_deadline_is_configured(monkeypatch, caplog):
    runner = _deadline_runner(None)
    runner._live_process_watchers = {"watched-process"}
    assert runner.request_restart(via_service=True)
    await asyncio.sleep(0.35)  # health: allow HX013 -- asserts that nothing happens; there is no signal to wait for
    assert not runner._restart_task.done()
    runner.stop.assert_not_awaited()
    runner._restart_task.cancel()
    await asyncio.gather(runner._restart_task, return_exceptions=True)

    runner = _deadline_runner(0.1)
    runner._live_process_watchers = {"watched-process"}
    assert runner.request_restart(via_service=True)
    await asyncio.wait_for(runner._restart_task, timeout=0.75)
    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    assert "watched-process" in caplog.text
    assert "will be stopped" in caplog.text


@pytest.mark.asyncio
async def test_cancelled_restart_task_cancels_idle_deadline(monkeypatch):
    runner = _deadline_runner(900.0)
    delays = []
    _record_call_later(monkeypatch, delays)
    assert runner.request_restart(via_service=True)
    runner._restart_task.cancel()
    await asyncio.gather(runner._restart_task, return_exceptions=True)

    scheduled = [handle for delay, handle in delays if delay == 900.0]
    assert scheduled and scheduled[0].cancelled()


@pytest.mark.parametrize(("raw", "expected"), [(None, 0.0), ("inf", 0.0), ("nan", 0.0), (-5, 0.0), (0, 0.0), (37, 37.0)])
def test_restart_idle_deadline_is_shared_by_gateway_and_cli(monkeypatch, raw, expected):
    from gateway import run
    from gateway.restart import resolve_restart_exit_wait_budget
    from hermes_cli import gateway as cli

    config = {"agent": {"restart_idle_max_wait_s": raw, "restart_after_turn_timeout": 2}}
    monkeypatch.setattr(run, "_load_gateway_config", lambda: config)
    monkeypatch.setattr(cli, "read_raw_config", lambda: config)
    for key in ("HERMES_RESTART_IDLE_MAX_WAIT_S", "HERMES_RESTART_AFTER_TURN_TIMEOUT",
                "HERMES_RESTART_DRAIN_TIMEOUT", "HERMES_CRON_DRAIN_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    assert run.GatewayRunner._load_restart_idle_max_wait() == expected
    # No deadline: the CLI keeps budgeting on the warn interval, exactly as before.
    assert cli._get_restart_exit_wait_budget() == resolve_restart_exit_wait_budget(
        cli._get_restart_drain_timeout(), expected or 2.0, cli._get_cron_drain_timeout(),
    )
    monkeypatch.setenv("HERMES_RESTART_IDLE_MAX_WAIT_S", "12")
    assert run.GatewayRunner._load_restart_idle_max_wait() == 12.0
    assert cli._get_restart_exit_wait_budget() == resolve_restart_exit_wait_budget(
        cli._get_restart_drain_timeout(), 12.0, cli._get_cron_drain_timeout(),
    )
