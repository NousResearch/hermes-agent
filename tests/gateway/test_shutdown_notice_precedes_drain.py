"""Regression for #166920: the shutdown goodbye must leave before the drain.

A host shutdown SIGKILLs the gateway when the supervisor's stop budget runs out (Ubuntu's
user manager sets ``TimeoutStopSec=5``). The drain, the hosted-room-worker stop and the
systemd-watchdog stop can each spend seconds, so a notice sent after them is lost, and with
it the planned-restart marker that owes the next boot's "Gateway online". The notice and
the marker must therefore be on the wire before the first of those awaits.
"""

import pytest

import gateway.run as gw_mod
from gateway import restart_notice
from gateway.run_shutdown_home_notice import HOME_NOTICE_SENT
from tests.gateway.test_shutdown_executor_quiesce import _FakeGateway


@pytest.mark.asyncio
async def test_shutdown_notice_and_restart_marker_precede_the_drain(monkeypatch):
    """A stop cut short by the supervisor during the drain has already said goodbye."""
    events = []
    gw = _FakeGateway(events)
    gw._home_shutdown_notice = None

    async def _notify():
        events.append("notify")
        # What the real broadcast records once a home channel received the goodbye.
        gw._home_shutdown_notice = HOME_NOTICE_SENT

    gw._notify_active_sessions_of_shutdown = _notify

    def _record_marker(**_kwargs):
        events.append("restart_marker")

    monkeypatch.setattr(restart_notice, "write_planned_restart_marker", _record_marker)

    def _drain_cut_short(_runner):
        events.append("drain")
        raise RuntimeError("supervisor killed the stop inside the drain")

    monkeypatch.setattr("gateway.run_runtime.drain_gateway_runtime", _drain_cut_short)

    with pytest.raises(RuntimeError, match="killed the stop inside the drain"):
        await gw_mod.GatewayRunner.stop(gw)

    assert events == ["notify", "restart_marker", "drain"], (
        f"the goodbye and its matching online marker must precede the drain: {events}"
    )
