"""Keep ``gateway_state.json`` ``active_agents`` synchronized with live gateway work.

``GatewayRunner._active_work_count()`` sums six work sources: messaging turns, session-authority
work, cron jobs, API-server runs, deferred agent workers, and async background delegations.
This module wires non-chat work sources to ``runner._persist_active_agents()`` and makes the
60-second housekeeping ``Runtime heartbeat`` chore reconcile the persisted count on the gateway
event loop so ``gateway_state.json`` self-heals even if a transition is missed.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger("gateway.run")

_HEARTBEAT_LOOP_TIMEOUT_S = 2.0


def attach_work_listeners(runner: Any) -> None:
    """Weakly bind ``runner._persist_active_agents`` to process-global work registries."""
    persist = getattr(runner, "_persist_active_agents", None)
    if not callable(persist):
        return
    try:
        from cron.scheduler import add_running_jobs_listener
        add_running_jobs_listener(persist)
    except Exception:
        logger.debug("Could not attach cron running-job listener", exc_info=True)
    try:
        from agent.subagents.background import add_live_work_listener
        add_live_work_listener(persist)
    except Exception:
        logger.debug("Could not attach async-delegation work listener", exc_info=True)


def notify_api_work_changed(adapter: Any) -> None:
    """Re-persist ``active_agents`` when an API-server work counter changes."""
    persist = getattr(getattr(adapter, "gateway_runner", None), "_persist_active_agents", None)
    if callable(persist):
        try:
            persist()
        except Exception:
            logger.debug("API-server active_agents persist failed", exc_info=True)


def _read_active_work_count(runner: Any, loop: Any) -> int | None:
    """Read ``runner._active_work_count()`` on ``loop`` when live, else inline (tests)."""
    if loop is not None and getattr(loop, "is_running", lambda: False)():
        box: list[int] = []
        done = threading.Event()

        def _collect() -> None:
            try:
                box.append(int(runner._active_work_count()))
            except Exception:
                logger.debug("Runtime heartbeat: active work count failed on loop", exc_info=True)
            finally:
                done.set()

        try:
            loop.call_soon_threadsafe(_collect)
        except Exception:
            logger.debug("Runtime heartbeat: loop dispatch failed", exc_info=True)
            return None
        return box[0] if done.wait(timeout=_HEARTBEAT_LOOP_TIMEOUT_S) and box else None
    try:
        return int(runner._active_work_count())
    except Exception:
        logger.debug("Runtime heartbeat: active work count unavailable", exc_info=True)
        return None


def runtime_heartbeat(runner: Any, loop: Any = None) -> None:
    """Re-stamp ``updated_at`` in ``gateway_state.json`` and refresh ``active_agents``.

    A loop timeout or read failure still stamps ``updated_at`` (the wedge detector in
    ``gateway.status`` reads its age) and leaves the previous ``active_agents`` untouched.
    """
    from gateway.run import _write_runtime_status_quiet

    fields: dict[str, Any] = {}
    if runner is not None:
        count = _read_active_work_count(runner, loop)
        if count is not None:
            fields["active_agents"] = count
    _write_runtime_status_quiet(**fields)
