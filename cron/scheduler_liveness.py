"""Liveness side of a running cron job: the inactivity watchdog loop and the execution-ledger
progress stamps.

Both read the same signal (the agent's idle time) and act on opposite edges of it. The
watchdog interrupts the run once idle time crosses the configured limit. The stamper refreshes
``progress_at`` while idle time stays short, so the live-owner stale-claim sweep (#115692)
measures silence since the last stamp rather than run length: a busy multi-hour job keeps
stamping and is never reclaimed under a healthy owner, while a wedged worker reports growing
idle time, stops stamping, and is still released once the derived bound passes.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from typing import Callable, Optional

from agent.interrupt_compat import request_hard_interrupt
from agent.session_activity import AwakeIdleMeter
from cron.executions import touch_execution_progress

logger = logging.getLogger(__name__)

# execution id -> wall time of the stamper's last progress verdict. A canonical cron run executes in
# the gateway owner, but its ledger row belongs to the firer (an external worker), so the owner's own
# stamp is fenced off it; ``cron.status`` reports this and the firer stamps its row itself.
owner_progress: dict[str, float] = {}


def _inactivity_watchdog_loop(
    *, get_idle_seconds: Callable[[], float], limit_s: float, poll_s: float, stop: threading.Event,
    future_done: Callable[[], bool], meter: Optional[AwakeIdleMeter] = None,
    trip_sample: Optional[dict] = None,
) -> bool:
    """Poll idle time until limit (-> True), stop, or the future completes (-> False). Uses
    ``threading.Event.wait``, not asyncio, so a blocked event loop cannot disable the watchdog.

    Driven by ``threading.Event.wait`` (a kernel timeout), not asyncio, so a blocked event-loop /
    ``run_job`` thread cannot disable this watchdog the way ``asyncio.sleep`` / ``wait_for`` would (family A
    of #94285 — the 4118s-idle-on-a-600s-limit cron hang). Returns True when *limit_s* of inactivity was
    observed.

    When *trip_sample* is a dict, the sample that crossed the limit is written into it
    (``idle_s`` = the meter-adjusted value compared against *limit_s*, ``raw_idle_s`` = the value
    ``get_idle_seconds`` returned), so the raise reports the figure that caused the kill.
    """
    # A sleeping host freezes the job with it, so time asleep never counts as inactivity.
    if meter is None:
        meter = AwakeIdleMeter()
    while not stop.wait(poll_s):
        if future_done():
            return False
        try:
            idle = float(get_idle_seconds() or 0.0)
        except Exception:
            idle = 0.0
        measured = meter.measure(idle)
        if measured >= limit_s:
            if trip_sample is not None:
                trip_sample["idle_s"] = measured
                trip_sample["raw_idle_s"] = idle
            return True
    return False


def _finite_activity_stamp(agent) -> Optional[float]:
    stamp = getattr(agent, "_last_activity_ts", None)
    if isinstance(stamp, (int, float)) and not isinstance(stamp, bool) and math.isfinite(stamp):
        return float(stamp)
    return None


def agent_idle_seconds(agent, *, now: Optional[float] = None) -> float:
    """Seconds since the agent's last activity stamp; falls back to diagnostics only when absent."""
    # AIAgent._touch_activity stamps this same clock; a diagnostic serializer
    # that raises or blocks must never reset the watchdog's idle sample to zero.
    stamp = _finite_activity_stamp(agent)
    if stamp is not None:
        return max(0.0, (time.time() if now is None else now) - stamp)
    if not hasattr(agent, "get_activity_summary"):
        return 0.0
    try:
        activity = agent.get_activity_summary()
        return float(activity.get("seconds_since_activity", 0.0) or 0.0)
    except Exception:
        logger.debug("agent_idle_seconds: get_activity_summary failed", exc_info=True)
        return 0.0


def raise_inactivity_timeout(
    agent, job_name: str, limit_s: float, tripped_idle: Optional[float] = None, *, now: Optional[float] = None,
) -> None:
    """Log the agent's last activity, hard-interrupt it and raise TimeoutError.

    *tripped_idle* is the idle sample the watchdog crossed *limit_s* on. The activity summary is
    re-read here only for the context fields: a run that re-stamped between the trip and this raise
    (a stream resuming after a host sleep) would otherwise be reported as "idle for 1s (limit 600s)",
    a figure that cannot explain its own kill.
    """
    # Sample the agent's activity clock directly. Diagnostics are not a liveness
    # dependency: a blocked/raising get_activity_summary must not hold cleanup here.
    stamp = _finite_activity_stamp(agent)
    _activity = {}
    if stamp is not None:
        _activity = {
            "seconds_since_activity": max(0.0, (time.time() if now is None else now) - stamp),
            "last_activity_desc": getattr(agent, "_last_activity_desc", None) or "unknown",
            "api_call_count": getattr(agent, "_api_call_count", 0),
            "max_iterations": getattr(agent, "max_iterations", 0),
            "current_tool": getattr(agent, "_current_tool", None),
        }
    elif hasattr(agent, "get_activity_summary"):
        with contextlib.suppress(Exception):
            _activity = agent.get_activity_summary()
    _last_desc = _activity.get("last_activity_desc", "unknown")
    # None when the run was killed before its first activity stamp: the message must still build.
    _secs_ago = float(_activity.get("seconds_since_activity") or 0.0)
    _reported = _secs_ago if tripped_idle is None else float(tripped_idle)
    logger.error(
        "Job '%s' idle for %.0fs (inactivity limit %.0fs; activity re-read at raise: %.0fs) "
        "| last_activity=%s | iteration=%s/%s | tool=%s",
        job_name, _reported, limit_s, _secs_ago,
        _last_desc, _activity.get("api_call_count", 0), _activity.get("max_iterations", 0),
        _activity.get("current_tool") or "none")
    request_hard_interrupt(agent, "Cron job timed out (inactivity)", tool_reason="cron inactivity watchdog")
    # Rounded like the log line above: the trip sample is wall idle minus the meter's sleep credit,
    # so clock jitter lands it at 699.9999s and int() would report a figure under the one logged.
    raise TimeoutError(
        f"Cron job '{job_name}' idle for "
        f"{_reported:.0f}s (limit {limit_s:.0f}s) "
        f"— last activity: {_last_desc}")


class ExecutionProgressStamper:
    def __init__(
        self, execution_id: str, job_name: str, *, idle_seconds: Callable[[], float],
        every_seconds: float,
    ):
        self._execution_id = execution_id
        self._job_name = job_name
        self._idle_seconds = idle_seconds
        self._every = every_seconds
        self._last = time.monotonic()

    def tick(self) -> None:
        if not self._execution_id:
            return
        now = time.monotonic()
        if now - self._last < self._every:
            return
        # Idle past the cadence means the agent itself stopped: no stamp, so the ledger goes
        # quiet exactly when the watchdog would.
        if self._idle_seconds() >= self._every:
            return
        self._last = now
        owner_progress[self._execution_id] = time.time()
        try:
            touch_execution_progress(self._execution_id)
        except Exception:
            logger.debug("Job '%s': execution progress stamp failed", self._job_name, exc_info=True)
