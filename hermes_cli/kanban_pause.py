"""Kanban dispatcher pause lease and dispatcher status files.

Pausing the kanban dispatcher used to mean writing ``kanban.max_spawn: 0``
(and putting it back afterwards). That is persistent shared config with no
expiry and no owner: a script that crashes between pause and resume leaves
the ready queue frozen until somebody notices.

A *pause lease* is scoped to the dispatcher, carries an owner, a reason and
an expiry, and never mutates config. The dispatcher treats an active lease as
"spawn nothing this tick" and an expired lease as unpaused (deleting it). Any
caller that needs the queue to stand still (restart windows, maintenance)
takes a lease for the time it needs and releases it in a ``finally``; a crash
simply lets the lease expire.

Both files sit next to the dispatcher singleton lock, shared by every board:

* ``<kanban_home>/kanban/dispatcher_pause.json``  — the pause lease
* ``<kanban_home>/kanban/dispatcher_status.json`` — last tick telemetry
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

DEFAULT_PAUSE_TTL_SECONDS = 900
# A lease longer than this is almost certainly a typo (or a script trying to
# make a pause permanent); the writer clamps to it.
MAX_PAUSE_TTL_SECONDS = 6 * 3600

PAUSE_FILENAME = "dispatcher_pause.json"
STATUS_FILENAME = "dispatcher_status.json"

# Used only when the dispatcher has never seen a positive ``kanban.max_spawn``
# (nothing recorded) and the setting is found at 0: a modest fan-out cap is
# safer than leaving the queue frozen, and the user can change it back.
DEFAULT_RECOVERED_MAX_SPAWN = 4


def _kanban_dir() -> Path:
    """Directory holding the dispatcher's machine-shared state (lock, lease, status)."""
    from hermes_cli.kanban_db import kanban_home

    return kanban_home() / "kanban"


def pause_path() -> Path:
    return _kanban_dir() / PAUSE_FILENAME


def status_path() -> Path:
    return _kanban_dir() / STATUS_FILENAME


def _now() -> float:
    return time.time()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# --- pause lease -----------------------------------------------------------

def read_lease() -> Optional[dict]:
    """The raw lease document, or None when absent/unreadable."""
    return _read_json(pause_path())


def lease_state(now: Optional[float] = None) -> dict:
    """Describe the lease: present, active (not expired), expiry and remaining time.

    A missing or corrupt file is reported as not paused: an unreadable lease
    must never freeze the queue forever.
    """
    now = _now() if now is None else now
    raw = read_lease()
    if raw is None:
        return {"present": False, "active": False, "expired": False,
                "until": None, "reason": "", "by": "", "remaining_seconds": 0}
    try:
        until = float(raw.get("until"))
    except (TypeError, ValueError):
        return {"present": True, "active": False, "expired": True, "corrupt": True,
                "until": None, "reason": "", "by": "", "remaining_seconds": 0}
    remaining = until - now
    return {
        "present": True,
        "active": remaining > 0,
        "expired": remaining <= 0,
        "until": until,
        "reason": str(raw.get("reason") or ""),
        "by": str(raw.get("by") or ""),
        "acquired_at": raw.get("acquired_at"),
        "remaining_seconds": max(0, int(remaining)),
    }


def active_lease(now: Optional[float] = None) -> Optional[dict]:
    """The lease when it is present and unexpired, else None."""
    state = lease_state(now)
    if state.get("active"):
        return {"until": state["until"], "reason": state["reason"], "by": state["by"],
                "acquired_at": state.get("acquired_at"), "remaining_seconds": state["remaining_seconds"]}
    return None


def acquire_lease(*, reason: str, ttl_seconds: float = DEFAULT_PAUSE_TTL_SECONDS,
                  by: Optional[str] = None, now: Optional[float] = None) -> dict:
    """Write a pause lease for *ttl_seconds* (clamped to MAX_PAUSE_TTL_SECONDS)."""
    now = _now() if now is None else now
    ttl = max(1.0, min(float(ttl_seconds), float(MAX_PAUSE_TTL_SECONDS)))
    if by is None:
        by = os.environ.get("HERMES_PROFILE") or os.environ.get("USERNAME") or os.environ.get("USER") or "unknown"
    lease = {
        "until": now + ttl,
        "reason": str(reason or ""),
        "by": str(by),
        "acquired_at": now,
        "ttl_seconds": ttl,
    }
    _atomic_write_json(pause_path(), lease)
    return lease


def release_lease() -> bool:
    """Remove the pause lease; True when one was present."""
    try:
        pause_path().unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


# --- dispatcher status telemetry ------------------------------------------

def read_status() -> dict:
    """Last telemetry the embedded dispatcher wrote (empty dict when none)."""
    return _read_json(status_path()) or {}


def write_status(**fields: Any) -> None:
    """Merge *fields* into the status file with a fresh ``updated_at`` (best effort)."""
    current = read_status()
    current.update(fields)
    current["updated_at"] = _now()
    try:
        _atomic_write_json(status_path(), current)
    except OSError:
        pass


def status_age_seconds(now: Optional[float] = None) -> Optional[float]:
    status = read_status()
    try:
        return max(0.0, (_now() if now is None else now) - float(status["updated_at"]))
    except (KeyError, TypeError, ValueError):
        return None


# --- config self-heal ------------------------------------------------------

def set_max_spawn(value: Optional[int]) -> str:
    """Rewrite ``kanban.max_spawn`` in config.yaml without the CLI's prints/SystemExit.

    ``None`` removes the override so the setting returns to its default
    meaning. Returns a short human-readable result for the log line.
    """
    from hermes_cli.config import _write_user_config, get_config_path, user_config_edit
    from hermes_cli.config_backend import pinning_keys

    path = get_config_path()
    with user_config_edit(path) as doc:
        if value is None:
            kanban = doc.get("kanban")
            if isinstance(kanban, dict):
                kanban.pop("max_spawn", None)
            _write_user_config(path, doc)
            return "kanban.max_spawn unset (back to default)"
        if not isinstance(doc.get("kanban"), dict):
            doc["kanban"] = {}
        doc["kanban"]["max_spawn"] = int(value)
        with pinning_keys("kanban.max_spawn"):
            _write_user_config(path, doc)
        return f"kanban.max_spawn = {int(value)}"


def recover_max_spawn(last_good: Optional[int] = None) -> str:
    """Restore a frozen ``kanban.max_spawn: 0`` to the last good value (or unset it)."""
    target = int(last_good) if isinstance(last_good, int) and not isinstance(last_good, bool) and last_good > 0 else None
    if target is None:
        target = DEFAULT_RECOVERED_MAX_SPAWN
    return set_max_spawn(target)
