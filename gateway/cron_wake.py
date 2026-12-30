"""Protect the multi-profile fallback ticker when the gateway requests suspend."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cron.ticker_deadline import TickerDeadline

logger = logging.getLogger(__name__)

# Allow a normal ticker interval for startup/resume. Never begin a freeze so
# close to the wake that the callback could arrive while still quiescing.
_WAKE_LEAD = timedelta(seconds=60)
# Covers the broker's 40s request timeout as well as Fly's 15s freeze fence.
_FREEZE_MARGIN = timedelta(seconds=45)


class _TransitionPending(Exception):
    """A profile was added before the gateway switched to the local ticker."""


def _snapshot(runner: Any, provider: Any) -> tuple[Any, TickerDeadline | None]:
    from cron import scheduler_provider
    from cron.ticker_deadline import earliest_deadline
    from gateway.run import _cron_profile_gate, _cron_tick_profile_homes
    from hermes_cli.profiles import profile_is_standalone, profiles_to_serve

    # A profile may appear before the hot-serve rescan switches the scheduler.
    homes = set(_cron_tick_profile_homes(runner.config))
    if not isinstance(provider, scheduler_provider.InProcessCronScheduler):
        if scheduler_provider.cron_registry_profile_count(homes) > 1:
            raise _TransitionPending
        return provider, None
    # Suspension freezes every local gateway. A separate live owner makes a sibling's
    # deadline relevant here even though this process must never tick its store.
    parked = (getattr(runner, "session_runtime_descriptor", None) or {}).get("parked_profiles", {})
    for name, home in profiles_to_serve(multiplex=True, include_standalone=True):
        if (name, home) in homes:
            continue
        # Preserve coverage for new shared profiles awaiting the next rescan. Parked
        # or standalone homes count only if a second local gateway actually ticks them.
        if (name not in parked and not profile_is_standalone(home)) or not _cron_profile_gate(name, home):
            homes.add((name, home))
    return provider.wake_provider, earliest_deadline(sorted(homes))


def _enough_time(deadline: datetime) -> bool:
    return deadline - datetime.now(UTC) > _WAKE_LEAD + _FREEZE_MARGIN


class CronWakeGuard:
    """One watcher, one replaceable host wake. Never arm or claim a profile's job."""

    def __init__(self, interval: float = 30.0) -> None:
        self._hold_gap = 3 * interval
        self._last_hold = None
        self._armed_by = None
        self._checked_provider = None
        self._enabled = False
        self._reset_backoff()
        self._prepared = None
        self._last_reason = None
        self._held_since = None

    def _hold(self, reason: str) -> bool:
        now = time.monotonic()
        # The watcher skips our check while the gateway is busy.
        if self._last_reason != reason or self._last_hold is None or now - self._last_hold > self._hold_gap:
            logger.info("scale-to-zero: %s, staying awake", reason)
            self._last_reason = reason
            self._held_since = now
        elif self._held_since is not None and now - self._held_since >= 300:
            logger.warning("scale-to-zero: %s has kept the gateway awake for five minutes", reason)
            self._held_since = None
        self._last_hold = now
        return False

    def _cancel_stale_wake(self) -> None:
        if self._armed_by is None:
            return
        try:
            self._armed_by.unregister_ticker_wake()
        # health: allow BLE001 -- plugin-specific cancellation errors cannot dispatch a job or veto sleep
        except Exception as exc:
            # No runnable jobs remain. A stale callback can only wake us once.
            logger.info("scale-to-zero: could not clear stale cron wake (%s)", type(exc).__name__)
        self._armed_by = None

    def _reset_backoff(self) -> None:
        self._failures = 0
        self._retry_at = 0.0
        self._retry_reason = None

    def _register(self, backend: Any, fire_at: str) -> bool:
        from gateway.scale_to_zero import REFUSED, next_suspend_wait
        from hermes_cli.config_backend import ConfigBackendUnavailable

        # Backoff is part of the same outage. Keep its safe diagnostic so skipped
        # attempts cannot restart the five-minute hold timer.
        if self._retry_reason and time.monotonic() < self._retry_at:
            return self._hold(self._retry_reason)
        reason = "no confirmed wake for local cron"
        try:
            if backend.register_ticker_wake(fire_at) is True:
                self._reset_backoff()
                return True
        except ConfigBackendUnavailable:
            reason = "could not read cron configuration"
        # health: allow BLE001 -- a plugin may raise arbitrary errors containing credentials
        except Exception as exc:
            reason = f"{reason} ({type(exc).__name__})"
        self._failures, delay = next_suspend_wait(self._failures, REFUSED)
        self._retry_at = time.monotonic() + delay
        self._retry_reason = reason
        return self._hold(reason)

    def _prepare(self, snapshot: tuple[Any, TickerDeadline | None]) -> bool:
        backend, upcoming = snapshot
        if upcoming is None:
            self._reset_backoff()
            self._cancel_stale_wake()
        else:
            deadline = upcoming.at
            due_reason = f"local cron due soon or overdue (profile {upcoming.profile!r}, job {upcoming.job_id!r})"
            if not _enough_time(deadline):
                return self._hold(due_reason)
            fire_at = (deadline - _WAKE_LEAD).isoformat()
            if not self._register(backend, fire_at):
                return False
            self._armed_by = backend
            if not _enough_time(deadline):
                return self._hold(due_reason)
        self._prepared = snapshot
        self._last_reason = None
        return True

    def _check_scoped(self, runner: Any, provider: Any, recheck: bool) -> bool:
        from cron.scheduler_provider import InProcessCronScheduler, provider_supports_ticker_wake
        from tui_gateway.launch_profile_policy import launch_body, launch_profile_scope_if_multiplexed

        with launch_body(), launch_profile_scope_if_multiplexed():
            # A third-party provider may live behind a synchronous plugin-host proxy.
            if not isinstance(provider, InProcessCronScheduler):
                # The capability is stable. Avoid repeated RPCs into an isolated provider.
                if self._checked_provider is not provider:
                    self._enabled = provider_supports_ticker_wake(provider)
                    self._checked_provider = provider
                if not self._enabled:
                    return self._unprotected(recheck)
            from cron.ticker_deadline import InvalidDeadline

            try:
                snapshot = _snapshot(runner, provider)
            except _TransitionPending:
                return self._hold("scheduler transition pending")
            except InvalidDeadline as exc:
                return self._hold(str(exc))
            if not recheck:
                return self._prepare(snapshot)
            _, upcoming = snapshot
            if snapshot != self._prepared or (upcoming is not None and not _enough_time(upcoming.at)):
                return self._hold("local cron changed or due soon during quiesce")
            return True

    def _unprotected(self, recheck: bool) -> bool:
        # Opted-out gateways keep their normal idle policy. A handoff between
        # checks must start a fresh attempt instead of using the previous alarm.
        if not recheck:
            self._reset_backoff()
        return self._prepared is None

    async def allows_suspend(self, runner: Any, *, recheck: bool = False) -> bool:
        """Do disk and network I/O off-loop. A failed recheck must release the relay hold."""
        from cron.scheduler_provider import InProcessCronScheduler
        from hermes_cli.config_backend import ConfigBackendUnavailable

        if not recheck:
            self._prepared = None
        provider = getattr(runner, "_cron_provider", None)
        # A warm claim can change the ticker's wake provider in place.
        backend = provider.wake_provider if isinstance(provider, InProcessCronScheduler) else provider
        if backend is None:
            return self._unprotected(recheck)
        try:
            ok = await asyncio.to_thread(self._check_scoped, runner, provider, recheck)
            if getattr(runner, "_cron_provider", None) is not provider or (
                isinstance(provider, InProcessCronScheduler) and provider.wake_provider is not backend
            ):
                return self._hold("scheduler changed during idle check")
            return ok and runner._running and not getattr(runner, "_draining", False) and (
                recheck or runner._scale_to_zero_is_idle())
        except ConfigBackendUnavailable:
            # Like the idle store probe, contain this SystemExit at the suspend boundary.
            return self._hold("could not read cron configuration")
        # health: allow BLE001 -- any plugin error must veto sleep and release the relay without logging credentials
        except Exception as exc:
            return self._hold(f"could not protect local cron ({type(exc).__name__})")
