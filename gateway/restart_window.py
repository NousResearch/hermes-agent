"""Optional restart window: hold a non-urgent gateway restart until ``gateway.restart_window``.

Hermes restarts whenever it is idle (``gateway.restart_when_idle``). That is right for a service
supervisor, but a restart still costs every connected surface a reconnect, so an operator may want
in-band restarts to land inside a quiet window instead — the same reason Desktop users ask for
"restart at night, never mid-afternoon".

``gateway.restart_window: "03:00-06:00"`` (local wall clock, ``gateway.restart_window_tz``,
default ``Asia/Seoul``) makes a *deferred* restart request wait for the window before it starts
draining; a window that wraps midnight (``"23:00-02:00"``) is supported. Absent or unparsable config
means **no window**: every request restarts at the first idle moment, exactly as before, so this is
opt-in and changes nothing for existing installs.

Only callers that opt in (the chat ``/restart`` command) defer, and a forced restart
(``force_restart`` / ``{"force": true}``) never waits: an emergency or an update pause must be able
to restart the gateway now. The drain is unchanged — the window delays *when* the restart-when-idle
wait begins, and the restart still waits for in-flight work after the window opens.
"""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta

logger = logging.getLogger("gateway.run")

DEFAULT_TZ = "Asia/Seoul"
# How often a held restart re-reads the clock. A window is hours wide; a coasting minute is enough
# and keeps a long hold off the event loop's radar.
POLL_S = 30.0

_WINDOW_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")


def parse_window(raw: object) -> tuple[int, int] | None:
    """``"HH:MM-HH:MM"`` -> (start, end) minutes after local midnight; None when unset or invalid."""
    if raw is None or raw == "":
        return None
    match = _WINDOW_RE.match(str(raw))
    if match is None:
        logger.warning("Invalid gateway.restart_window %r (want 'HH:MM-HH:MM'); restarting whenever idle", raw)
        return None
    h1, m1, h2, m2 = (int(g) for g in match.groups())
    if h1 > 23 or h2 > 23 or m1 > 59 or m2 > 59:
        logger.warning("Invalid gateway.restart_window %r (hour/minute out of range); restarting whenever idle", raw)
        return None
    start, end = h1 * 60 + m1, h2 * 60 + m2
    if start == end:
        logger.warning("Invalid gateway.restart_window %r (empty window); restarting whenever idle", raw)
        return None
    return start, end


def window_from_config() -> tuple[int, int] | None:
    """The configured window as (start, end) minutes, or None when the key is absent."""
    try:
        from gateway.run import _load_gateway_config
        from hermes_cli.config import cfg_get

        cfg = _load_gateway_config()
        return parse_window(cfg_get(cfg, "gateway", "restart_window", default=None))
    except Exception:  # a broken config must never hold a restart hostage
        logger.warning("Could not read gateway.restart_window", exc_info=True)
        return None


def window_tz() -> str:
    try:
        from gateway.run import _load_gateway_config
        from hermes_cli.config import cfg_get

        cfg = _load_gateway_config()
        return str(cfg_get(cfg, "gateway", "restart_window_tz", default="") or DEFAULT_TZ)
    except Exception:
        # A broken config only costs the zone: hold under the default one, and say why.
        logger.warning("Could not read gateway.restart_window_tz; using %s", DEFAULT_TZ, exc_info=True)
        return DEFAULT_TZ


def _zone(tzname: str):
    from zoneinfo import ZoneInfo

    try:
        return ZoneInfo(tzname)
    except (ValueError, KeyError, OSError):
        # ZoneInfoNotFoundError is a KeyError; an unreadable tzdata raises OSError.
        logger.warning("Unknown gateway.restart_window_tz %r; using %s", tzname, DEFAULT_TZ)
        return ZoneInfo(DEFAULT_TZ)


def in_window(window: tuple[int, int], minutes: int) -> bool:
    start, end = window
    if start < end:
        return start <= minutes < end
    return minutes >= start or minutes < end  # wraps midnight


def seconds_until_window(window: tuple[int, int], now: datetime) -> float:
    """Seconds from ``now`` until the window opens (0.0 when it is already open)."""
    minutes = now.hour * 60 + now.minute
    if in_window(window, minutes):
        return 0.0
    start = window[0]
    delta_min = (start - minutes) % (24 * 60)
    until = now.replace(hour=start // 60, minute=start % 60, second=0, microsecond=0)
    if until <= now:
        until += timedelta(days=1)
    # Round up a partial minute so the wait never lands one tick before the boundary.
    return max(until.timestamp() - now.timestamp(), float(delta_min * 60))


def hold_note() -> str | None:
    """One-line description of the configured hold, or None when no window applies now."""
    window = window_from_config()
    if window is None:
        return None
    tzname = window_tz()
    now = datetime.now(_zone(tzname))
    if seconds_until_window(window, now) == 0.0:
        return None
    return (f"next restart window {window[0] // 60:02d}:{window[0] % 60:02d}-"
            f"{window[1] // 60:02d}:{window[1] % 60:02d} {tzname}")


async def await_window(runner) -> bool:
    """Wait until the configured window opens. True to proceed, False when a force interrupted it.

    A request that opted in holds here, serving normally (admission stays open: only ``stop()``
    closes it), and re-reads the clock every :data:`POLL_S`. No configured window returns at once.
    """
    window = window_from_config()
    if window is None:
        return True
    tzname = window_tz()
    zone = _zone(tzname)
    force = getattr(runner, "_restart_force_event", None)
    if force is None:
        force = runner._restart_force_event = asyncio.Event()
    wait = seconds_until_window(window, datetime.now(zone))
    if wait <= 0.0:
        return True
    logger.info(
        "Restart held for gateway.restart_window %02d:%02d-%02d:%02d %s (%.0f min); serving normally",
        window[0] // 60, window[0] % 60, window[1] // 60, window[1] % 60, tzname, wait / 60.0)
    while wait > 0.0:
        try:
            await asyncio.wait_for(force.wait(), timeout=min(wait, POLL_S))
        except TimeoutError:
            wait = seconds_until_window(window, datetime.now(zone))
            continue
        logger.warning("Forced restart while held for gateway.restart_window; restarting now")
        return False
    logger.info("gateway.restart_window is open; starting the restart-when-idle wait")
    return True
