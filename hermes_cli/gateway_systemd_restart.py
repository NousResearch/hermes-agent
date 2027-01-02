"""Pure systemd restart state helpers shared by ``hermes_cli.gateway``."""

from __future__ import annotations

import subprocess
from datetime import datetime


def positive_pid(value: object) -> int | None:
    """``int(value)`` when it parses and is > 0, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        pid = int(value)
    except ValueError:
        return None
    return pid if pid > 0 else None


def systemd_main_pid_from_props(props: dict[str, str]) -> int | None:
    return positive_pid(props.get("MainPID", "0") or "0")


def runtime_state_pid(state: dict | None) -> int:
    """``pid`` recorded in a runtime-status dict; 0 when absent, unparsable, or non-positive."""
    return positive_pid((state or {}).get("pid", 0)) or 0


def systemd_cli_bits(system: bool) -> tuple[str, str, str]:
    """``(sudo_prefix, scope_flag, user_flag)`` for printed hints: ``("sudo ", " --system", "")`` in
    system scope, ``("", "", "--user ")`` in user scope."""
    return ("sudo ", " --system", "") if system else ("", "", "--user ")


def runtime_state_signature(state: dict | None) -> tuple[int, object, object, object, object] | None:
    if not isinstance(state, dict):
        return None
    pid = positive_pid(state.get("pid", 0)) or 0
    if pid <= 0:
        return None
    return (
        pid,
        state.get("gateway_state"),
        state.get("updated_at"),
        state.get("start_time"),
        state.get("exit_reason"),
    )


def runtime_status_evidences_replacement(
    state: dict | None,
    *,
    previous_pid: int,
    prior_signature: tuple[int, object, object, object, object] | None,
    not_before: datetime | None,
    wait_started_at: datetime,
) -> bool:
    """True when ``gateway_state.json`` reflects a replacement written for this restart, not a
    stale or pre-existing record left on disk before the handoff."""
    if not isinstance(state, dict):
        return False
    runtime_pid = positive_pid(state.get("pid", 0)) or 0
    if runtime_pid <= 0 or runtime_pid == previous_pid:
        return False
    if prior_signature is not None and runtime_state_signature(state) == prior_signature:
        return False

    raw_updated_at = state.get("updated_at")
    gateway_state = state.get("gateway_state")
    if raw_updated_at is not None:
        from gateway.status import normalize_updated_at, runtime_status_is_stale

        normalized = normalize_updated_at(raw_updated_at)
        if not normalized:
            return False
        updated_at = datetime.fromisoformat(normalized)
        if not_before is not None:
            return updated_at >= not_before
        if updated_at >= wait_started_at:
            return True
        if gateway_state == "startup_failed":
            return not runtime_status_is_stale({"updated_at": normalized})
        return False

    # Synthetic or legacy records without ``updated_at`` only count when they explicitly report a
    # short-lived replacement's startup failure.
    return gateway_state == "startup_failed"


def systemd_unit_is_start_limited(props: dict[str, str]) -> bool:
    return "start-limit-hit" in (props.get("Result", "").lower(), props.get("SubState", "").lower())


def systemd_error_indicates_start_limit(exc: subprocess.CalledProcessError) -> bool:
    parts: list[str] = []
    for attr in ("stderr", "stdout", "output"):
        value = getattr(exc, attr, None)
        if value:
            parts.append(value.decode(errors="replace") if isinstance(value, bytes) else str(value))
    text = "\n".join(parts).lower()
    return "start-limit-hit" in text or "start request repeated too quickly" in text or "start-limit" in text
