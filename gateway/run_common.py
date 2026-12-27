"""Leaf constants shared by ``gateway/run.py`` and its ``run_*`` mixin modules.

Kept import-cycle free (imports nothing from ``gateway.run``) because these values
are used as default-argument sentinels, which must resolve at ``def`` time.
"""

from __future__ import annotations

import asyncio
from typing import Any

# Sentinel for "caller did not pass metadata" vs "caller passed None".
_UNSET = object()


def _csv_or_list_to_set(raw: Any) -> set[str]:
    """Normalize a config list or comma-separated scalar into a string set."""
    if raw is None:
        return set()
    if isinstance(raw, list):
        return {str(part).strip() for part in raw if str(part).strip()}
    return {part.strip() for part in str(raw).split(",") if part.strip()}


async def interruptible_sleep(runner: Any, seconds: float) -> None:
    """Sleep the whole interval on one timer; ``stop()`` ends it early (:func:`wake_sleeping_watchers`)."""
    if not runner._running:
        return
    naps = vars(runner).setdefault("_watcher_naps", set())
    nap = asyncio.ensure_future(asyncio.sleep(seconds))
    naps.add(nap)
    try:
        await asyncio.wait({nap})
    finally:
        naps.discard(nap)
        nap.cancel()


def wake_sleeping_watchers(runner: Any) -> None:
    """End every :func:`interruptible_sleep` now, so its watcher sees that ``_running`` flipped."""
    for nap in vars(runner).get("_watcher_naps", ()):
        nap.cancel()


def startup_should_abort(runner: Any) -> bool:
    """Single predicate for whether shutdown, drain, or restart must abort startup.

    A restart that is only *pending* (requested, still waiting for idle) aborts boot, but not a
    platform start on a gateway that is already serving: the hot reconcile reuses this boot path,
    and treating the pending restart as a stop there called ``stop()`` at once, skipping the idle
    wait and interrupting live turns. Once the wait ends it sets ``_draining`` (and ``stop()`` sets
    ``_stop_task``), so a real stop still aborts.
    """
    shutdown_event = getattr(runner, "_shutdown_event", None)
    serving = bool(getattr(runner, "_running", False))
    return bool(
        getattr(runner, "_stop_task", None) is not None
        or (getattr(runner, "_restart_requested", False) and not serving)
        or getattr(runner, "_draining", False)
        or getattr(runner, "_stop_requested_by_signal", False)
        or getattr(runner, "_planned_takeover_shutdown", False)
        or (isinstance(shutdown_event, asyncio.Event) and shutdown_event.is_set())
    )


async def abort_startup_if_shutdown_requested(runner: Any, *, check: bool = True) -> bool:
    """Await any active stop task or invoke ``runner.stop`` when startup must abort."""
    if check and not startup_should_abort(runner):
        return False
    stop_task = getattr(runner, "_stop_task", None)
    if stop_task is not None and stop_task is not asyncio.current_task():
        await asyncio.shield(stop_task)
        return True
    shutdown_event = getattr(runner, "_shutdown_event", None)
    if isinstance(shutdown_event, asyncio.Event) and shutdown_event.is_set():
        return True
    stop = getattr(runner, "stop", None)
    if callable(stop):
        await stop(
            restart=bool(getattr(runner, "_restart_requested", False)),
            detached_restart=bool(getattr(runner, "_restart_detached", False)),
            service_restart=bool(getattr(runner, "_restart_via_service", False)),
        )
    return True
