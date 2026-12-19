"""Pre-fire device gate: a routine that needs the user's computer fires only while it is connected.

A job declares the dependency with ``requires_device``: ``"user"`` (the computer its chat runs on,
read from that chat's sticky device, ``gateway/user_device_bridge.py``) or a device id (a computer
that declared itself to this backend). Every other job is server-only and this gate never touches it.

Before the run starts, the device's liveness is read from the device bridge in THIS process (the
gateway that owns the profile). Missing or disconnected -> the run is refused through the
``blocked_config`` path (recorded, alerted once, nothing charged); it is never moved to another host
and nothing falls back to running on the agent's machine. Each check is stamped on the job as
``device_probe`` (``checked_at``, ``last_seen_at``) so Routines can show how fresh the answer is.
``cron.preflight: false`` does not turn this off: running anyway is exactly the fallback it forbids.
"""
from __future__ import annotations

import logging
import re
import sys
from typing import Any, Optional

logger = logging.getLogger("cron.scheduler")

USER_DEVICE = "user"
_DEVICE_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")  # ``UserDeviceDescriptor.device_id``


def required_device(job: dict) -> Optional[str]:
    """The job's declared device (``"user"`` or a device id), else None (a server-only job)."""
    value = job.get("requires_device")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _origin_chat(job: dict) -> Optional[str]:
    origin = job.get("origin")
    chat = origin.get("chat_id") if isinstance(origin, dict) else None
    return str(chat) if chat else None


def _owner_authority(home) -> Any:
    """The session authority owning *home* in this process; None when no gateway here serves it.
    Never imports the gateway into a process that has not loaded it (a CLI tick has no devices)."""
    if "gateway.session_cron" not in sys.modules:
        return None
    from gateway.session_cron import owner_for_home
    owner = owner_for_home(home)
    return owner[0] if owner is not None else None


def probe_device(job: dict, home) -> Optional[dict[str, Any]]:
    """``{required, device_id, hostname, connected, source}`` for a device-dependent job, else None."""
    required = required_device(job)
    if required is None:
        return None
    probe: dict[str, Any] = {"required": required, "device_id": None if required == USER_DEVICE else required,
                             "hostname": "", "connected": False}
    authority = _owner_authority(home)
    if authority is None:
        probe["source"] = "no_gateway"
        return probe
    from gateway.user_device_bridge import device_presence
    if required == USER_DEVICE:
        chat = _origin_chat(job)
        seen = device_presence(authority, session_id=chat) if chat else None
    else:
        seen = device_presence(authority, device_id=required)
    probe["source"] = "bridge" if seen is not None else "never_seen"
    if seen is not None:
        probe.update(seen)
    return probe


def normalize_requires_device(value: Any) -> Optional[str]:
    """``requires_device`` as stored: ``"user"``, a device id, or None (``""``/``False`` clear it)."""
    if value in (None, "", False):
        return None
    text = value.strip() if isinstance(value, str) else ""
    if text == USER_DEVICE or _DEVICE_ID.fullmatch(text):
        return text
    raise ValueError("requires_device must be 'user' or a device id (8-64 letters, digits, '-' or '_')")


def _record(job_id: str, probe: dict[str, Any]) -> Optional[str]:
    """Stamp the check on the job as ``device_probe``; returns when the device was last seen connected."""
    from cron.jobs import _with_job, save_jobs
    from hermes_time import now as _now

    def apply(jobs, _i, job):
        at = _now().isoformat()
        previous = job.get("device_probe") if isinstance(job.get("device_probe"), dict) else {}
        last_seen = at if probe["connected"] else previous.get("last_seen_at")
        job["device_probe"] = {"device_id": probe.get("device_id"), "hostname": probe.get("hostname") or "",
                               "connected": bool(probe["connected"]), "checked_at": at, "last_seen_at": last_seen}
        save_jobs(jobs)
        return last_seen

    try:
        return _with_job(job_id, apply)
    except Exception:
        logger.debug("Job '%s': could not record device probe", job_id, exc_info=True)
        return None


def device_block_reason(job: dict, home) -> Optional[str]:
    """Why a device-dependent job must not fire now, or None (connected, or server-only)."""
    probe = probe_device(job, home)
    if probe is None:
        return None
    last_seen = _record(str(job.get("id")), probe)
    if probe["connected"]:
        return None
    # Only the chat's computer is "the user's computer"; an explicit id names a computer, not a role.
    hostname = probe.get("hostname") or ""
    if probe["required"] == USER_DEVICE:
        name = f"{hostname} (the user's computer)" if hostname else "the user's computer"
    else:
        name = hostname or probe["required"]
    if probe["source"] == "no_gateway":
        why = "no Hermes gateway in this process connects to it"
    elif probe["source"] == "never_seen":
        why = ("its chat has no computer attached" if probe["required"] == USER_DEVICE
               else "it has not connected to this Hermes since it started")
    else:
        why = "the Hermes Desktop app on it is not connected (closed, asleep or the setting is Off)"
    seen = f"last seen connected {last_seen}" if last_seen else "never seen connected by this routine"
    return (f"needs {name}, but {why}; {seen}. It did not run here or on any other "
            "machine and tries again at its next scheduled time.")


def device_gate(job: dict, job_id: str, job_name: str) -> Optional[tuple]:
    """``run_job``'s pre-fire check, where the job runs (this process, or the gateway that admitted
    it): the ``blocked_config`` failure tuple when its device is missing, else None."""
    from hermes_constants import get_hermes_home
    reason = device_block_reason(job, get_hermes_home())
    if not reason:
        return None
    from cron.scheduler import _blocked_config_result
    return _blocked_config_result(job_id, job_name, reason, opt_out=False)
