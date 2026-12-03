"""What a status report says: contract v1, with ``status`` cut down to the fields a receiver grades."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Literal, Mapping

from gateway.status import get_process_start_time, read_runtime_status
from gateway.status_report.public import public_exit_reason, public_platform_entry
from hermes_cli.auth import get_nous_session_validity

logger = logging.getLogger(__name__)

REPORT_VERSION = 1
ReportKind = Literal["beat", "goodbye"]

_LIFECYCLE_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PLATFORM_KEY_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}(?::[a-z0-9][a-z0-9_-]{0,63})?")
_PLATFORM_FIELDS = ("state", "error_code")
_SESSION_VALIDITY = frozenset({"valid", "terminal", "unknown"})
# What a stop writes to the runtime record as it begins, a moment after it has cleared the flag
# the reporter watches: read then, the record can still say ``running``.
_STOPPING_STATE = "draining"


def read_status_source() -> dict[str, Any]:
    """This gateway's own state from what ``/api/status`` reads for it: the runtime record the
    gateway writes (``gateway_state.json``) and the local auth store, both under the bound home.
    Blocking: call it off the event loop."""
    runtime = read_runtime_status() or {}
    source: dict[str, Any] = {
        "gateway_running": True,
        "gateway_state": runtime.get("gateway_state"),
        "gateway_exit_reason": runtime.get("exit_reason"),
        "gateway_platforms": _own_platforms(runtime.get("platforms")),
    }
    try:
        source["nous_session_valid"] = get_nous_session_validity()
    except Exception:
        logger.debug("status report: session validity unavailable", exc_info=True)
    return source


def _own_platforms(platforms: Any) -> dict[str, Any]:
    """The entries this gateway process stamped. A restart keeps the previous process's entries in
    the record, so a platform since removed would otherwise be reported as failing for good."""
    if not isinstance(platforms, dict):
        return {}
    pid = os.getpid()
    started = get_process_start_time(pid)
    return {key: value for key, value in platforms.items()
            if isinstance(value, dict) and value.get("writer_pid") == pid
            and value.get("writer_start_time") == started}


def allowlisted_status(source: Mapping[str, Any]) -> dict[str, Any]:
    """The ``status`` of a report: only the keys below, each in the form an unverified
    ``/api/status`` caller gets. Whatever else *source* carries (install id, profile names, error
    text, counts, paths) is not copied, and a value of the wrong shape is dropped, never passed on."""
    state, platforms = source.get("gateway_state"), source.get("gateway_platforms")
    state = state if isinstance(state, str) and _LIFECYCLE_CODE_RE.fullmatch(state) else None
    entries = {
        key: public_platform_entry(value) for key, value in platforms.items()
        if isinstance(key, str) and _PLATFORM_KEY_RE.fullmatch(key) and isinstance(value, dict)
    } if isinstance(platforms, dict) else {}
    status: dict[str, Any] = {
        "gateway_running": source.get("gateway_running") is True,
        "gateway_state": state,
        "gateway_exit_reason": public_exit_reason(source.get("gateway_exit_reason"), state=state),
        "gateway_platforms": {
            key: {name: entry[name] for name in _PLATFORM_FIELDS if name in entry} for key, entry in entries.items()
        },
    }
    if source.get("nous_session_valid") in _SESSION_VALIDITY:
        status["nous_session_valid"] = source["nous_session_valid"]
    return status


def build_report(kind: ReportKind, *, seq: int, boot_id: str, source: Mapping[str, Any],
                 running: bool = True) -> bytes:
    """The JSON body of one report. *running* is False only in the last report of a gateway that
    is stopping, which then says so whatever the record read."""
    status = allowlisted_status(source)
    if not running:
        status.update(gateway_running=False, gateway_state=_STOPPING_STATE)
    return json.dumps(
        {"v": REPORT_VERSION, "kind": kind, "seq": seq, "boot_id": boot_id, "status": status},
        separators=(",", ":")).encode("utf-8")
