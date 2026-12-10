"""Best-effort per-invocation usage telemetry.

This module owns the JSONL append primitive shared by conversation and cron writers.
Telemetry is observational: persistence failures must never affect a provider response or cron fire.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - unavailable on Windows
    fcntl = None

try:
    import msvcrt
except ImportError:  # pragma: no cover - unavailable on Unix
    msvcrt = None

from hermes_constants import get_hermes_home

logger = logging.getLogger("agent.turn_usage")


def _usage_audit_path() -> Path:
    """Profile-scoped JSONL location for best-effort usage telemetry."""
    return get_hermes_home() / "cron" / "usage_audit.jsonl"


def _utcnow_iso_ms() -> str:
    """RFC3339 UTC timestamp with millisecond precision and ``Z`` suffix."""
    now = datetime.now(UTC)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def _write_all(fd: int, data: bytes) -> None:
    """Write *all* bytes while the shared interprocess lock is held."""
    offset = 0
    while offset < len(data):
        written = os.write(fd, data[offset:])
        if written <= 0:
            raise OSError("short usage_audit write")
        offset += written


def _set_owner_only_mode(fd: int) -> None:
    """Apply Unix owner-only permissions when the platform exposes ``fchmod``."""
    fchmod = getattr(os, "fchmod", None)
    if fchmod is not None:
        fchmod(fd, 0o600)


def _lock_usage_audit(lock_fd: int) -> None:
    """Acquire the one-byte interprocess lock or raise without permitting a write.

    ``flock`` and ``msvcrt.locking`` are intentionally selected at import time so tests
    can emulate either platform.  If neither primitive exists, telemetry fails closed:
    a JSONL append without an interprocess lock would corrupt concurrent records.
    """
    if fcntl is not None:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        return
    if msvcrt is not None:
        # ``msvcrt.locking`` locks a byte range from the current file position.  A lock
        # file can be empty on first use, so establish the byte before asking Windows to
        # lock it. Concurrent initial writes only create the same sentinel byte.
        if os.fstat(lock_fd).st_size == 0:
            os.write(lock_fd, b"\0")
        os.lseek(lock_fd, 0, os.SEEK_SET)
        msvcrt.locking(lock_fd, msvcrt.LK_LOCK, 1)
        return
    raise RuntimeError("usage_audit interprocess locking is unavailable")


def _unlock_usage_audit(lock_fd: int) -> None:
    """Release a lock previously acquired by :func:`_lock_usage_audit`."""
    if fcntl is not None:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    elif msvcrt is not None:
        os.lseek(lock_fd, 0, os.SEEK_SET)
        msvcrt.locking(lock_fd, msvcrt.LK_UNLCK, 1)


def append_usage_audit(path: Path, record: dict) -> None:
    """Append one complete JSONL record under the common process-wide file lock.

    The file is created and repaired to mode 0600. A separate lock file serializes every
    invocation, fire-summary and suppression writer before one full ``os.write`` append.
    """
    try:
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = path.with_name(path.name + ".lock")
        lock_fd = os.open(lock_path, os.O_WRONLY | os.O_CREAT, 0o600)
        locked = False
        try:
            _set_owner_only_mode(lock_fd)
            _lock_usage_audit(lock_fd)
            locked = True
            audit_fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                _set_owner_only_mode(audit_fd)
                _write_all(audit_fd, line)
            finally:
                os.close(audit_fd)
        finally:
            if locked:
                _unlock_usage_audit(lock_fd)
            os.close(lock_fd)
    except Exception as exc:  # telemetry must not affect a completed provider response
        logger.warning("usage_audit write failed: %s", exc, exc_info=True)


def write_usage_audit(record: dict) -> None:
    """Append one profile-scoped JSONL record; failures are deliberately non-fatal."""
    append_usage_audit(_usage_audit_path(), record)


def _audit_id(value: Any, fallback: str | None = "unknown") -> str | None:
    text = str(value or "").strip()
    return text if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", text) else fallback


def _safe_provider(value: Any) -> str:
    text = str(value or "").strip().casefold()
    allowed = {
        "openai-codex", "anthropic", "claude-oauth", "openai",
        "deepseek", "openrouter", "local", "nous",
    }
    return text if text in allowed else "unknown"


def write_invocation_audit(
    agent: Any, *, prompt_tokens: int | None, completion_tokens: int | None, total_tokens: int | None,
    non_attributable_moa_aggregate: bool = False,
) -> None:
    """Best-effort attribution for a completed provider invocation.

    A folded MoA total includes advisor routes and is explicitly non-attributable rather
    than falsely assigned to the virtual aggregator provider/model.
    """
    try:
        pool = getattr(agent, "_credential_pool", None)
        credential_id = getattr(agent, "_credential_pool_entry_id", None)
        try:
            entries = pool.entries() if pool is not None and callable(getattr(pool, "entries", None)) else []
            entry = next((candidate for candidate in entries if candidate.id == credential_id), None)
        except Exception as exc:
            logger.warning(
                "usage_audit credential lookup failed: %s", type(exc).__name__, exc_info=True
            )
            entry = None
        credential_label = (
            "credential-" + uuid.uuid5(uuid.NAMESPACE_URL, str(credential_id)).hex[:12]
            if credential_id else "unavailable"
        )
        auth_type = str(
            getattr(entry, "auth_type", "")
            or getattr(entry, "auth_mode", "")
            or getattr(agent, "auth_mode", "")
        ).casefold()
        auth_mode = "oauth" if "oauth" in auth_type else ("api_key" if auth_type else "unknown")
        fallback_used = bool(getattr(agent, "_fallback_activated", False))
        primary = getattr(agent, "_primary_runtime", None) or {}
        write_usage_audit({
            "ts": _utcnow_iso_ms(),
            "entry_type": "invocation",
            "invocation_id": uuid.uuid4().hex,
            "job_id": _audit_id(getattr(agent, "_usage_audit_job_id", None)),
            "fire_id": _audit_id(getattr(agent, "_usage_audit_fire_id", None), None),
            "attribution": "non_attributable_moa_aggregate" if non_attributable_moa_aggregate else "route",
            "provider": None if non_attributable_moa_aggregate else _safe_provider(getattr(agent, "provider", None)),
            "auth_mode": auth_mode,
            "model": None if non_attributable_moa_aggregate else _audit_id(getattr(agent, "model", None)),
            "credential_label": credential_label,
            "routing_step": "fallback" if fallback_used else "primary",
            "fallback_from": _safe_provider(primary.get("provider")) if fallback_used else None,
            "fallback_route": _safe_provider(getattr(agent, "provider", None)) if fallback_used else None,
            "decision": "executed",
            "decision_reason": "provider_fallback" if fallback_used else "primary_route",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "outcome": "success",
        })
    except Exception as exc:  # telemetry must not affect a completed provider response
        logger.warning("usage_audit invocation failed: %s", exc, exc_info=True)
