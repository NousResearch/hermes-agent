"""Classic CLI tracker and notice formatters for ``provider.auth.changed`` events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ProviderAuthNoticeTrack:
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_checked_at: dict[str, float] = field(default_factory=dict)


def provider_auth_entry_key(provider: str, profile: Optional[str] = None) -> str:
    return f"{str(profile or '').strip()}\0{provider}"


def provider_auth_notice_key(provider: str, profile: Optional[str] = None) -> str:
    prof = str(profile or "").strip()
    return f"provider.auth.{prof}.{provider}" if prof else f"provider.auth.{provider}"


def apply_provider_auth_event(
    track: ProviderAuthNoticeTrack, payload: Any
) -> tuple[bool, Optional[dict[str, Any]]]:
    """Apply one ``provider.auth.changed`` payload; returns ``(changed, restored_entry)``."""
    if not isinstance(payload, dict):
        return False, None
    provider = str(payload.get("provider") or "").strip().lower()
    status = str(payload.get("status") or "").strip().lower()
    if not provider or status not in ("healthy", "stale", "absent"):
        return False, None
    profile = payload.get("profile") if isinstance(payload.get("profile"), str) else None
    entry_key = provider_auth_entry_key(provider, profile)
    checked_at = payload.get("checked_at")
    ts = float(checked_at) if isinstance(checked_at, (int, float)) else 0.0
    if ts and ts < track.last_checked_at.get(entry_key, 0.0):
        return False, None
    if ts:
        track.last_checked_at[entry_key] = ts

    prev = track.entries.get(entry_key)
    restored = payload if (prev and prev.get("status") == "stale" and status == "healthy") else None

    if status == "absent":
        if entry_key not in track.entries:
            return False, None
        track.entries.pop(entry_key, None)
        return True, None

    if (
        prev is not None
        and prev.get("status") == status
        and prev.get("reason") == payload.get("reason")
        and prev.get("detail") == payload.get("detail")
    ):
        track.entries[entry_key] = dict(payload)
        return False, None

    track.entries[entry_key] = dict(payload)
    return True, restored


def format_stale_cli_notice(entry: dict[str, Any]) -> str:
    label = str(entry.get("provider_label") or entry.get("provider") or "Provider")
    cmd = str(entry.get("cli_command") or "").strip()
    detail = str(entry.get("detail") or "").strip()
    suffix = f" ({detail})" if detail else ""
    if str(entry.get("reason") or "").strip().lower() == "probe_unreachable":
        return f"⚠ {label} verification unavailable{suffix}. Retry Refresh when back online."
    action = f"Run `{cmd}` to reconnect automatically." if cmd else "Sign in again to reconnect."
    return f"⚠ {label} OAuth expired{suffix}. {action}"


def format_restored_cli_notice(entry: dict[str, Any]) -> str:
    label = str(entry.get("provider_label") or entry.get("provider") or "Provider")
    return f"✓ {label} OAuth reconnected."
