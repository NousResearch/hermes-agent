"""Apply a persisted pool claim on the running gateway's event loop, without a restart."""
from __future__ import annotations

import asyncio
import threading
from typing import Any


async def _swap_cron_scheduler(runner: Any) -> None:
    """A slot boots on the built-in ticker (an external scheduler needs a login). Hand its jobs to the
    configured one now, whose fires are what wake a suspended agent. Housekeeping and shutdown read
    the live scheduler and its thread off the runner, so they follow the swap."""
    from cron.scheduler_provider import effective_cron_scheduler
    from gateway.run import _await_thread_exit, _cron_tick_profile_homes
    from gateway.run_bootstrap import _start_cron_ticker
    from tui_gateway.launch_profile_policy import launch_profile_scope_if_multiplexed

    homes = _cron_tick_profile_homes(runner.config)
    with launch_profile_scope_if_multiplexed():
        provider = effective_cron_scheduler(ticked=homes)
    if runner._cron_thread is None or provider.name == runner._cron_provider.name:
        return
    runner._cron_ticker_stop.set()
    if not await _await_thread_exit(runner._cron_thread, timeout=5.0):
        raise RuntimeError("the built-in cron ticker did not stop")  # never two schedulers at once
    runner._cron_provider, runner._cron_ticker_stop = provider, threading.Event()
    runner._cron_thread = _start_cron_ticker(runner, provider, runner._cron_ticker_stop, homes)


async def _connect_relay(runner: Any) -> None:
    """Boot's relay steps (``run_startup``), which an unclaimed slot skipped for want of a login."""
    from gateway.relay import register_relay_adapter, self_provision_relay, send_relay_policy

    def _provision() -> None:
        self_provision_relay()
        if register_relay_adapter():
            send_relay_policy()

    await asyncio.to_thread(_provision)
    runner._on_relay_provisioned()
    await runner.reconcile_profile_platforms(None, reason="pool-claim")
    runner._start_relay_provision_retry()


async def apply_claim(runner: Any, status_report_url: str = "") -> None:
    from gateway.run import _reload_runtime_env_preserving_config_authority

    if status_report_url:
        # A slot boots before it has a public address, so its credential names none. The one that
        # does comes with the claim and is held in memory: the URL is launch-only, so no file may
        # carry it. First, so a refusal leaves the gateway as it was.
        from gateway.status_report.target import STATUS_REPORT_URL_ENV, report_target_from_env
        target = report_target_from_env({STATUS_REPORT_URL_ENV: status_report_url})
        if target is None or runner._status_reporter is None:
            raise RuntimeError("the claim's status report URL cannot be used")
        runner._status_reporter.retarget(target)
    # Reload the persisted owner settings before choosing the scheduler and relay.
    await asyncio.to_thread(_reload_runtime_env_preserving_config_authority)
    await _swap_cron_scheduler(runner)
    # Only now: boot never arms an unclaimed slot, so this is its one sleep watcher.
    if runner._scale_to_zero_should_arm():
        runner._spawn_supervised(runner._scale_to_zero_watcher, "scale_to_zero_watcher")
    # In the background: the claim's answer does not wait on the connector.
    runner._retain_background_task(asyncio.create_task(_connect_relay(runner), name="pool-claim-relay"))
