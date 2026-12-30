"""Attribution audit log for the kanban dashboard DELETE route.

Item 87: a dashboard ``DELETE /tasks/{task_id}`` emits no access log (the dashboard
uvicorn listeners run with ``log_level="warning"``/``log_config=None`` — see
``hermes_cli.web_server_lifecycle._uvicorn_console_logging``), so nothing about the
caller survives a deletion made through the API. A companion DB-level ``AFTER DELETE``
trigger (``audit_deleted_tasks`` / ``audit_deleted_events``, installed per-board)
already records WHAT was deleted and WHEN; it cannot record WHO asked, since a raw
``sqlite3`` ``DELETE`` never reaches this module. This is the WHO half, for the
in-Hermes dashboard path only.

Location/rotation mirrors ``hermes_cli.dashboard_auth.audit``
(``$HERMES_HOME/logs/kanban-delete.log``, one JSON object per line, 5MB/3-backup
rotation); kept as a separate small module rather than a shared import because that
module is deliberately import-light for early-loading auth middleware, which this
route is not.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import threading
from pathlib import Path
from typing import Optional

from fastapi import Request

log = logging.getLogger(__name__)
_write_lock = threading.Lock()
_MAX_FIELD_LENGTH = 256
_TRUNCATION_MARKER = "...[truncated]"

# Same rotation convention as dashboard-auth.log / agent.log (maxBytes=5MB, backupCount=3).
_MAX_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 3


def _log_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "logs" / "kanban-delete.log"


def _bounded(value: str) -> str:
    if len(value) > _MAX_FIELD_LENGTH:
        return value[:_MAX_FIELD_LENGTH - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
    return value


def _rotate_if_needed(path: Path, pending_bytes: int) -> None:
    """Mirrors stdlib ``RotatingFileHandler`` naming; must be called with ``_write_lock`` held."""
    try:
        if path.stat().st_size + pending_bytes < _MAX_BYTES:
            return
    except OSError:
        return  # missing/vanished mid-check; the append itself surfaces real errors
    try:
        for i in range(_BACKUP_COUNT - 1, 0, -1):
            src = path.with_name(f"{path.name}.{i}")
            if src.exists():
                os.replace(src, path.with_name(f"{path.name}.{i + 1}"))
        os.replace(path, path.with_name(f"{path.name}.1"))
    except OSError:
        pass  # a log that cannot be rotated is still a working (if overlong) log


def log_delete_task(request: Request, *, task_id: str, board: Optional[str], principal: str) -> None:
    """Append one DELETE audit line: ts, task_id, board, client address, User-Agent,
    the resolved authenticated principal, and this server process's pid.

    Never raises — a broken audit log must not break the DELETE route; write failures
    are logged at WARNING only, same contract as ``dashboard_auth.audit.audit_log``.
    """
    try:
        entry = {
            "ts": _dt.datetime.now(_dt.UTC).isoformat(),
            "event": "dashboard_delete_task",
            "task_id": task_id,
            "board": board or "",
            "client": request.client.host if request.client else "",
            "user_agent": _bounded(request.headers.get("user-agent", "")),
            "principal": principal,
            "pid": os.getpid(),
        }
        line = json.dumps(entry, separators=(",", ":")) + "\n"
        line_bytes = line.encode("utf-8")
        path = _log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock:
            _rotate_if_needed(path, len(line_bytes))
            with open(path, "ab") as f:
                f.write(line_bytes)
    except Exception as e:  # health: allow BLE001 -- audit write is a deliberate fail-open boundary; logged, never raised
        log.warning("kanban-delete audit log write failed: %s", e)
