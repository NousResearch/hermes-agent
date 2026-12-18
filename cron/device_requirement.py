"""Jobs that need the user's own computer: checked before every fire, never run elsewhere.

A job may declare ``requires_device`` (the device id or host name a Hermes Desktop app reports for
its computer, see Execution on this computer). Server-only jobs (no declaration) are untouched.

Before a declaring job is dispatched, the firing process asks the device bridge whether that
computer is connected right now (``gateway.user_device_bridge.device_presence``). When it is not
(Desktop closed, the laptop asleep, Execution on this computer turned Off, or a scheduler process
with no bridge at all), the fire is refused as ``blocked_config`` with the reason, the agent never
runs, and nothing is retried on this server or any other host. The result of every check
(``device_check``: when, online or not, when the computer last connected) is kept on the job so
``hermes cron list`` can show how fresh it is.
"""

from __future__ import annotations

import contextlib
import logging
from datetime import UTC, datetime
from typing import Any, Optional

logger = logging.getLogger("cron.scheduler")


def required_device(job: dict) -> Optional[str]:
    value = job.get("requires_device")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _iso(epoch: Optional[float]) -> Optional[str]:
    return datetime.fromtimestamp(epoch, UTC).isoformat() if epoch else None


def _presence(name: str) -> dict[str, Any]:
    try:
        from gateway.session_controls import _profile_label
        from gateway.user_device_bridge import device_presence
        from hermes_constants import get_hermes_home
    except Exception:  # no bridge in this process: nothing can reach the computer from here
        logger.debug("device bridge unavailable; treating '%s' as offline", name, exc_info=True)
        return {"online": False, "last_seen": None}
    # The firing profile's agent: a computer with Execution on this computer Off for it counts as away.
    return device_presence(name, _profile_label(str(get_hermes_home())))


def offline_reason(job: dict) -> Optional[str]:
    """``None`` when *job* may fire here (server-only, or its computer is connected); otherwise
    why it is refused. Records the check on the job either way."""
    name = required_device(job)
    if name is None:
        return None
    presence = _presence(name)
    check = {"checked_at": _iso(datetime.now(UTC).timestamp()),
             "online": bool(presence["online"]), "last_seen": _iso(presence.get("last_seen"))}
    with contextlib.suppress(Exception):  # the gate itself must not depend on a writable store
        from cron.jobs import update_job
        update_job(job["id"], {"device_check": check})
    job["device_check"] = check
    if check["online"]:
        return None
    seen = f"last connected {check['last_seen']}" if check["last_seen"] else "not connected since this Hermes started"
    return (f"needs the computer '{name}', which is not connected to Hermes ({seen}). "
            "It did not run here or on any other machine; it fires again at its next scheduled time.")


def hold(job: dict) -> Optional[str]:
    """Judge *job* in the firing process (the one holding the device bridge) before any worker or
    agent starts; a refusal rides on the job (``_device_offline``) to :func:`blocked_outcome`."""
    job["_device_offline"] = reason = offline_reason(job)
    return reason


def blocked_outcome(job: dict) -> Optional[tuple]:
    """The run outcome of a fire :func:`hold` refused (``blocked_config``, alerted once per outage,
    cleared by the next healthy run), or ``None`` to run the job."""
    reason = job.pop("_device_offline", None)
    if not reason:
        return None
    from cron.scheduler_preflight import BLOCKED_CONFIG_MARKER, BLOCKED_CONFIG_SILENT_MARKER

    already = False
    with contextlib.suppress(Exception):
        from cron.jobs import mark_preflight_alerted
        already = mark_preflight_alerted(job["id"])
    name = str(job.get("name") or job["id"])
    logger.warning("Job '%s' (ID: %s): not dispatched: %s", name, job["id"], reason)
    doc = (f"# Cron Job: {name}\n\n**Job ID:** {job['id']}\n**Status:** BLOCKED (device offline)\n\n"
           f"This routine {reason}\n\nNothing was charged. This alert is not repeated until the computer "
           "has been back for a run. Server-only routines keep running as scheduled.")
    marker = BLOCKED_CONFIG_SILENT_MARKER if already else BLOCKED_CONFIG_MARKER
    return False, doc, "", f"{marker} This routine {reason}"
