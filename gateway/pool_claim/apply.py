"""Apply a persisted pool claim on the running gateway's event loop, without a restart."""
from __future__ import annotations

import asyncio
import threading
from typing import Any


async def _swap_cron_scheduler(runner: Any) -> None:
    """The external scheduler needs a login, so slots boot on the built-in ticker."""
    from cron.scheduler_provider import InProcessCronScheduler, effective_cron_scheduler
    from gateway.run import _await_thread_exit, _cron_tick_profile_homes
    from gateway.run_bootstrap import _start_cron_ticker
    from tui_gateway.launch_profile_policy import launch_profile_scope_if_multiplexed

    homes = _cron_tick_profile_homes(runner.config)
    with launch_profile_scope_if_multiplexed():
        provider = effective_cron_scheduler(ticked=homes)
    if runner._cron_thread is None:
        return
    current = runner._cron_provider
    if provider.name == current.name:
        # A claimed multi-profile slot can keep its ticker but gain a wake provider.
        if isinstance(current, InProcessCronScheduler) and isinstance(provider, InProcessCronScheduler):
            current.wake_provider = provider.wake_provider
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


async def apply_claim(runner: Any) -> None:
    """Match signed-in startup in place. Cover new services in test_pool_claim_lifecycle.py."""
    from gateway.run import _reload_runtime_env_preserving_config_authority
    from hermes_cli.cloud_agents import machines
    from hermes_cli.pool_claim import claim_marker

    await asyncio.to_thread(_reload_runtime_env_preserving_config_authority)
    await _swap_cron_scheduler(runner)
    runner._start_owner_watchers()
    claim_marker().touch(mode=0o600, exist_ok=False)
    machines.start_discovery("cloud-list-after-claim")
    runner._retain_background_task(asyncio.create_task(_connect_relay(runner), name="pool-claim-relay"))
