"""Multiplex boot: secondary-profile adapters start concurrently with the primary connects.

Before, the primary adapters finished connecting (email/Telegram handshakes) and only then
did the secondary profiles begin theirs, so each profile's network wait added to the boot.
The primary adapters' credential/listener claims are seeded from the prepared (not yet
connected) adapters so a secondary cannot claim the same bot or listener meanwhile.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import gateway.run as gateway_run
from gateway.config import Platform


def test_prepared_primary_claims_include_credential_and_listener_but_not_non_exclusive() -> None:
    runner = object.__new__(gateway_run.GatewayRunner)
    runner._primary_profile_name = "default"
    cred_adapter = SimpleNamespace(token="tok-1")
    listener_platform = SimpleNamespace(value="photon")
    listener_adapter = SimpleNamespace(_sidecar_bind="127.0.0.1", _sidecar_port=9001)
    shared_adapter = SimpleNamespace(token="tok-2", credential_exclusive=False)

    claims = runner._prepared_primary_claims([
        (Platform.TELEGRAM, None, cred_adapter),
        (listener_platform, None, listener_adapter),
        (Platform.DISCORD, None, shared_adapter),
    ])

    expected_cred = (
        Platform.TELEGRAM,
        gateway_run.GatewayRunner._adapter_credential_fingerprint(cred_adapter),
    )
    assert claims == {
        expected_cred: "default",
        ("listener", "photon", "127.0.0.1", 9001): "default",
    }


@pytest.mark.asyncio
async def test_start_impl_overlaps_primary_connect_with_secondary_profiles(monkeypatch) -> None:
    monkeypatch.setattr(
        "hermes_cli.observability.shared_metrics_startup.record_process_ready",
        lambda *a, **k: None,
    )
    runner = object.__new__(gateway_run.GatewayRunner)
    events: list[str] = []
    secondary_kwargs: dict = {}

    async def secondary(connected_count, skipped, *, reset_lock_takeover=True):
        secondary_kwargs.update(connected_count=connected_count, skipped=skipped,
                                reset=reset_lock_takeover)
        events.append("secondary_start")
        await asyncio.sleep(0.05)
        events.append("secondary_end")
        return False, 2

    async def connect_pending(pending):
        events.append("primary_start")
        await asyncio.sleep(0.05)
        events.append("primary_end")
        return [("raw",)]

    runner._note_boot_platform_signature = AsyncMock()
    runner._start_install_faulthandler = Mock()
    runner._start_log_startup_environment = AsyncMock()
    runner._abort_startup_if_shutdown_requested = AsyncMock(return_value=False)
    runner._start_check_access_policy = Mock(return_value=False)
    runner._start_recover_previous_run = AsyncMock()
    runner._start_startup_warmup = Mock()
    runner._start_prefilter_platforms = AsyncMock(return_value=(False, 1, [], [("p", None, object())]))
    runner._multiplex_on = Mock(return_value=True)
    runner._prepared_primary_claims = Mock(return_value={("claim",): "default"})
    runner._start_secondary_profiles = AsyncMock(side_effect=secondary)
    runner._start_connect_pending = AsyncMock(side_effect=connect_pending)
    runner._start_aggregate_connect_results = AsyncMock(return_value=1)
    runner._start_handle_no_connections = Mock(return_value=False)
    runner._start_finish_wiring = AsyncMock()
    runner._start_spawn_background_watchers = Mock()
    runner._install_plugin_message_injector = Mock()
    runner._update_runtime_status = Mock()
    runner._serving_state = Mock(return_value={"state": "running"})
    runner.delivery_router = SimpleNamespace(adapters=None)
    runner.adapters = {}
    runner._platform_lock_takeover_on_start = True

    assert await runner._start_impl() is True

    assert events.index("secondary_start") < events.index("primary_end"), (
        "secondary profile startup must overlap the primary connect, not queue behind it"
    )
    assert secondary_kwargs == {"connected_count": 0, "skipped": [], "reset": False}
    runner._start_finish_wiring.assert_awaited_once_with(3)  # 1 primary + 2 secondary
    assert runner._primary_pending_claims is None
    assert runner._platform_lock_takeover_on_start is False
