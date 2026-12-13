"""Restart-when-idle must not prolong a platform outage by waiting on background delegations (#168535)."""
from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform
from gateway.restart_when_idle import unavailable_platforms
from tests.gateway.restart_test_helpers import make_restart_runner


@pytest.mark.asyncio
async def test_restart_wait_skips_background_delegations_when_platform_has_no_adapter(monkeypatch, caplog):
    """When an enabled platform has no adapter in _failed_platforms, restart-when-idle logs a WARNING
    immediately and does not wait on background delegations (#168535)."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_after_turn_timeout = 1800.0
    runner._restart_drain_timeout = 60.0
    runner._failed_platforms = {
        Platform.TELEGRAM: {"adapter": None, "config": runner.config.platforms[Platform.TELEGRAM], "attempts": 1},
    }

    delegation = [{"kind": "delegation", "delegation_id": "deleg_1", "session": "s1", "pid": 123}]
    monkeypatch.setattr("gateway.restart_when_idle.background_units", lambda _r: delegation)

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.wait_for(runner._restart_task, timeout=2.0)

    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    assert any(
        "prolong a platform outage" in r.getMessage() and "telegram" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_restart_wait_caps_foreground_turn_at_drain_timeout_during_platform_outage(monkeypatch, caplog):
    """During a platform outage (adapter_unavailable/fatal), active foreground turns drain up to
    agent.restart_drain_timeout and then restart proceeds instead of waiting indefinitely (#168535)."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_after_turn_timeout = 1800.0
    runner._restart_drain_timeout = 0.05
    runner._running_agents["agent:main:telegram:dm:1"] = MagicMock()
    monkeypatch.setattr("gateway.run._write_runtime_status_quiet", lambda **_kw: None)
    runner._update_platform_runtime_status(
        "telegram", platform_state="fatal", error_code="adapter_unavailable",
    )
    assert unavailable_platforms(runner) == ["telegram"]

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.wait_for(runner._restart_task, timeout=2.0)

    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    messages = [r.getMessage() for r in caplog.records]
    assert any("prolonging a platform outage" in m and "telegram" in m for m in messages)
    assert any("outage wait cap" in m and "telegram" in m for m in messages)


@pytest.mark.asyncio
async def test_restart_wait_still_waits_for_background_delegation_when_all_platforms_healthy(monkeypatch):
    """Healthy gateways (including a platform that recovered to connected) keep waiting on background
    delegations until they finish."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_after_turn_timeout = 1800.0
    runner._restart_drain_timeout = 0.05
    monkeypatch.setattr("gateway.run._write_runtime_status_quiet", lambda **_kw: None)
    runner._update_platform_runtime_status(
        "telegram", platform_state="retrying", error_code="adapter_unavailable",
    )
    runner._update_platform_runtime_status("telegram", platform_state="connected")
    assert unavailable_platforms(runner) == []

    units = [{"kind": "delegation", "delegation_id": "deleg_2", "session": "s2", "pid": 456}]
    monkeypatch.setattr("gateway.restart_when_idle.background_units", lambda _r: list(units))

    assert runner.request_restart(detached=False, via_service=True) is True
    await asyncio.sleep(0.15)
    assert not runner._restart_task.done(), "healthy gateway must keep waiting on background delegation"

    units.clear()
    await asyncio.wait_for(runner._restart_task, timeout=2.0)
    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)


@pytest.mark.asyncio
async def test_restart_wait_short_circuits_if_platform_becomes_unavailable_mid_wait(monkeypatch, caplog):
    """If a platform loses its adapter while restart-when-idle is already waiting on a background
    delegation, the wait warns and stops waiting for the delegation immediately (#168535)."""
    runner, _adapter = make_restart_runner()
    runner.stop = AsyncMock()
    runner._scale_to_zero_status = MagicMock()
    runner._restart_after_turn_timeout = 1800.0
    runner._restart_drain_timeout = 60.0
    monkeypatch.setattr("gateway.run._write_runtime_status_quiet", lambda **_kw: None)

    delegation = [{"kind": "delegation", "delegation_id": "deleg_3", "session": "s3", "pid": 789}]
    monkeypatch.setattr("gateway.restart_when_idle.background_units", lambda _r: delegation)

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        assert runner.request_restart(detached=False, via_service=True) is True
        await asyncio.sleep(0.15)
        assert not runner._restart_task.done()

        runner._update_platform_runtime_status(
            "telegram", platform_state="retrying", error_code="adapter_unavailable",
        )
        await asyncio.wait_for(runner._restart_task, timeout=2.0)

    runner.stop.assert_awaited_once_with(restart=True, detached_restart=False, service_restart=True)
    assert any(
        "prolonging a platform outage" in r.getMessage() and "telegram" in r.getMessage()
        for r in caplog.records
    )
