"""What any caller may read of a gateway's status: platform entries cut to bounded values, and the
exit reason as a code (#90700).

One projection for the two readers that get no more than that: an unverified ``/api/status``
caller (``hermes_cli.web_routers.status_public``) and the deployment a status report goes to
(``gateway.status_report.payload``).
"""
from __future__ import annotations

import re
from typing import Any

from gateway.status import normalize_updated_at


# What an unverified caller may read of a platform entry: lifecycle enum, the source-controlled
# error code, the attention flag and timestamps. ``error_message`` is adapter exception text (endpoint
# URLs, response bodies, credential names) and any other key is whatever an adapter chose to write,
# so the anonymous projection is an allowlist, never a denylist (#90700).
_PUBLIC_PLATFORM_STATES = frozenset({
    "connected", "connecting", "disabled", "disconnected", "fatal", "paused", "retrying", "running", "ok"})
# Source-controlled codes (``telegram_polling_conflict``, ``loop_liveness_watchdog``) are snake_case
# identifiers; anything else (spaces, URLs, quotes, ``=``) is prose and does not pass.
_PUBLIC_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
# Platform segment mirrors the Platform enum's normalized values: built-in members plus plugin
# directory names (lowercased), which allow hyphens as well as underscores (``reviewer:foo-bar``).
_STATUS_KEY_PLATFORM_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# Per-entry writer-identity stamps (added by gateway.status.write_runtime_status for the
# aggregation ownership check) are process recon — the same class of detail as the
# auth-gated top-level ``gateway_pid`` — and must not project onto public status endpoints. The writer's
# config schema stays private with them.
_PRIVATE_PLATFORM_ENTRY_KEYS = frozenset({"writer_pid", "writer_start_time", "config_version"})


def is_profile_platform_status_key(key: object) -> bool:
    """Accept only the runner's public ``<profile>:<platform>`` key grammar."""
    from hermes_constants import PROFILE_ID_RE

    if not isinstance(key, str):
        return False
    profile, sep, platform = key.partition(":")
    return bool(sep and PROFILE_ID_RE.fullmatch(profile) and _STATUS_KEY_PLATFORM_RE.fullmatch(platform))


def status_platform_key_allowed(key: object, configured: set[str] | None) -> bool:
    """Whether a runtime-status platform key may appear publicly: namespaced
    ``<profile>:<platform>`` keys are validated against the grammar *unconditionally* (a
    failed config-set load must not fail open into projecting arbitrary keys from a
    process-local JSON file); plain keys are checked against the configured set when it
    loaded, passed through when it did not."""
    if not isinstance(key, str):
        return False
    if ":" in key:
        return is_profile_platform_status_key(key)
    return configured is None or key in configured


def strip_private_platform_entry_keys(value: Any) -> Any:
    """Strip writer-identity stamps from a platform entry before projection."""
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if k not in _PRIVATE_PLATFORM_ENTRY_KEYS}


def merge_profile_gateway_platforms(
    gateway_platforms: dict, profile_platforms: dict, *, active: str | None = None,
) -> dict:
    """Merge independent per-profile gateway platform states: hosts running separate gateway
    services per profile (``gateway_mode == "multiple"``) persist each profile's platform
    failures in its own ``gateway_state.json``, invisible to the machine-level probe unless
    folded in under the validated ``<profile>:<platform>`` grammar. The active profile's own
    map is skipped (already present); existing keys are never overwritten."""
    if active is None:
        try:
            from hermes_cli.profiles import get_active_profile_name
            active = get_active_profile_name()
        except (ImportError, OSError, RuntimeError, ValueError):
            active = "default"
    merged = dict(gateway_platforms)
    for prof, plats in (profile_platforms or {}).items():
        if prof == active or not isinstance(plats, dict):
            continue
        for key, value in plats.items():
            if not isinstance(key, str) or ":" in key or not isinstance(value, dict):
                continue
            namespaced = f"{prof}:{key}"
            if not is_profile_platform_status_key(namespaced):
                continue
            merged.setdefault(namespaced, strip_private_platform_entry_keys(value))
    return merged


def project_gateway_platforms(
    gateway_platforms: dict, configured: set[str] | None, gateway_running: bool, gateway_state: Any,
) -> dict:
    """Public projection of a runtime's platform map (see ``status_platform_key_allowed``
    for the key rules). A cleanly stopped gateway's platform states are stale noise and are
    cleared so a dead process can't report "connected"; a startup_failed gateway's FATAL
    entries are the diagnosis (credential collisions, auth failures) that the single
    exit_reason string can't express, so they are kept — upstream writer-identity/freshness
    filtering already dropped other processes' entries."""
    platforms = {key: strip_private_platform_entry_keys(value) for key, value in gateway_platforms.items()
                 if status_platform_key_allowed(key, configured)}
    if gateway_running:
        return platforms
    if gateway_state == "startup_failed":
        return {key: value for key, value in platforms.items()
                if isinstance(value, dict) and value.get("state") == "fatal"}
    return {}


def public_platform_entry(value: Any) -> dict[str, Any]:
    """Allowlisted, value-validated view of one platform entry for an unverified caller."""
    if not isinstance(value, dict):
        return {}
    entry: dict[str, Any] = {}
    state = value.get("state")
    if state is not None:
        entry["state"] = state if isinstance(state, str) and state in _PUBLIC_PLATFORM_STATES else "unknown"
    code = value.get("error_code")
    if isinstance(code, str) and _PUBLIC_CODE_RE.fullmatch(code):
        entry["error_code"] = code
    if isinstance(value.get("needs_attention"), bool):
        entry["needs_attention"] = value["needs_attention"]
    for key in ("retrying_since", "updated_at"):
        stamp = normalize_updated_at(value.get(key)) if isinstance(value.get(key), str) else None
        if stamp is not None:
            entry[key] = stamp
    return entry


def public_exit_reason(reason: Any, *, state: Any) -> Any:
    """*reason* when it is None or already a bounded code, else the code its free text classifies as."""
    if reason is None or (isinstance(reason, str) and _PUBLIC_CODE_RE.fullmatch(reason)):
        return reason
    from agent.monitoring.gateway_health import classify_exit_reason
    return classify_exit_reason(reason, state=state, restart_requested=False)
