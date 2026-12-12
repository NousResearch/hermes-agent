"""What a status report says: contract v1, with ``status`` cut down to the fields a receiver acts on."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Literal, Mapping

from gateway.disk_status import collect_disk_status
from gateway.memory_status import collect_memory_status
from gateway.status import get_process_start_time, read_runtime_status
from gateway.status_report.public import public_exit_reason, public_platform_entry
from hermes_cli.auth import get_nous_session_validity
from hermes_cli.version_info import get_version_info
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

REPORT_VERSION = 1
ReportKind = Literal["beat", "goodbye"]

_LIFECYCLE_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PLATFORM_KEY_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}(?::[a-z0-9][a-z0-9_-]{0,63})?")
_PLATFORM_FIELDS = ("state", "error_code")
_SESSION_VALIDITY = frozenset({"valid", "terminal", "unknown"})
_PRESSURE = frozenset({"ok", "elevated", "critical", "unknown"})
_VERSION_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+_-]{0,63}")
# The start time of this gateway life as the lifecycle record writes it (an ISO timestamp).
_MEMORY_BOOT_ID_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z.:+_-]{0,63}")
_MEMORY_MB_FIELDS = ("system_total_mb", "system_available_mb")
# What a stop writes to the runtime record as it begins, a moment after it has cleared the flag
# the reporter watches: read then, the record can still say ``running``.
_STOPPING_STATE = "draining"


def read_status_source() -> dict[str, Any]:
    """This gateway's own state from what ``/api/status`` reads for it: the runtime record the
    gateway writes (``gateway_state.json``) and the local auth store, both under the bound home,
    the version this process booted from, and the memory and disk readouts of that home.
    Blocking: call it off the event loop."""
    runtime = read_runtime_status() or {}
    source: dict[str, Any] = {
        "gateway_running": True,
        "gateway_state": runtime.get("gateway_state"),
        "gateway_exit_reason": runtime.get("exit_reason"),
        "gateway_platforms": _own_platforms(runtime.get("platforms")),
    }
    home = get_hermes_home()
    readers: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("nous_session_valid", get_nous_session_validity),
        ("version", lambda: get_version_info().base_version),
        ("memory", lambda: collect_memory_status(home)),
        ("disk", lambda: collect_disk_status(home)),
    )
    for key, read in readers:
        try:
            source[key] = read()
        except Exception:
            # A field that cannot be read is left out alone; the others still go.
            logger.debug("status report: %s unavailable", key, exc_info=True)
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
    version = source.get("version")
    if isinstance(version, str) and _VERSION_RE.fullmatch(version):
        status["version"] = version
    memory, disk = _pressure_block(source.get("memory")), _pressure_block(source.get("disk"))
    if memory is not None:
        boot_id = memory.get("boot_id")
        status["memory"] = {
            "pressure": memory["pressure"],
            **{name: _megabytes(memory.get(name)) for name in _MEMORY_MB_FIELDS},
            "last_boot_suspected_oom": memory.get("last_boot_suspected_oom") is True,
            "boot_id": boot_id if isinstance(boot_id, str) and _MEMORY_BOOT_ID_RE.fullmatch(boot_id) else None,
        }
    if disk is not None:
        status["disk"] = {"pressure": disk["pressure"]}
    return status


def _pressure_block(block: Any) -> Mapping[str, Any] | None:
    """A ``memory`` or ``disk`` readout whose level is one of the four ``/api/status`` shows, else None."""
    if isinstance(block, Mapping) and isinstance(block.get("pressure"), str) and block["pressure"] in _PRESSURE:
        return block
    return None


def _megabytes(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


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
