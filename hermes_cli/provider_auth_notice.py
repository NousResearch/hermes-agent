"""Classic CLI Python twin of ``apps/shared/src/provider-auth-health.ts``.

Keep the two in step: tracks ``provider.auth.changed`` events, computes session-scoped
dismissal keys, and formats concise out-of-band CLI notices for stale/restored OAuth grants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ProviderAuthNoticeTrack:
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    dismissed_keys: set[str] = field(default_factory=set)


def provider_auth_entry_key(provider: str, profile: Optional[str] = None) -> str:
    prof = str(profile or "").strip()
    return f"{prof}\0{provider}"


def provider_auth_notice_key(provider: str, profile: Optional[str] = None) -> str:
    prof = str(profile or "").strip()
    return f"provider.auth.{prof}.{provider}" if prof else f"provider.auth.{provider}"


def provider_auth_banner_key(entry: Optional[dict[str, Any]]) -> Optional[str]:
    if not isinstance(entry, dict) or entry.get("status") != "stale":
        return None
    return "\0".join([
        str(entry.get("profile") or ""),
        str(entry.get("provider") or ""),
        str(entry.get("status") or ""),
        str(entry.get("reason") or ""),
        str(entry.get("detail") or ""),
    ])


def _clear_dismissals(dismissed: set[str], provider: str, profile: Optional[str]) -> None:
    prefix = f"{str(profile or '').strip()}\0{provider}\0"
    for key in [k for k in dismissed if k.startswith(prefix)]:
        dismissed.discard(key)


def apply_provider_auth_event(
    track: ProviderAuthNoticeTrack, payload: Any
) -> tuple[bool, Optional[dict[str, Any]]]:
    """Apply one ``provider.auth.changed`` payload; returns ``(changed, restored_entry)``."""
    if not isinstance(payload, dict):
        return False, None
    provider = str(payload.get("provider") or "").strip().lower()
    status = str(payload.get("status") or "").strip().lower()
    if not provider or status not in ("healthy", "refreshing", "stale", "absent"):
        return False, None
    profile = payload.get("profile") if isinstance(payload.get("profile"), str) else None
    entry_key = provider_auth_entry_key(provider, profile)

    prev = track.entries.get(entry_key)
    restored = payload if (prev and prev.get("status") == "stale" and status == "healthy") else None

    if status == "absent":
        if entry_key not in track.entries:
            return False, None
        track.entries.pop(entry_key, None)
        _clear_dismissals(track.dismissed_keys, provider, profile)
        return True, None

    if status == "healthy":
        _clear_dismissals(track.dismissed_keys, provider, profile)
    track.entries[entry_key] = dict(payload)
    return True, restored


def dismiss_provider_auth_banner(track: ProviderAuthNoticeTrack, entry: Optional[dict[str, Any]]) -> bool:
    key = provider_auth_banner_key(entry)
    if not key or key in track.dismissed_keys:
        return False
    track.dismissed_keys.add(key)
    return True


def visible_stale_providers(track: ProviderAuthNoticeTrack) -> list[dict[str, Any]]:
    items = []
    for entry in track.entries.values():
        key = provider_auth_banner_key(entry)
        if key is not None and key not in track.dismissed_keys:
            items.append(entry)
    items.sort(key=lambda e: (str(e.get("profile") or ""), str(e.get("provider") or "")))
    return items


def format_stale_cli_notice(entry: dict[str, Any]) -> str:
    label = str(entry.get("provider_label") or entry.get("provider") or "Provider")
    cmd = str(entry.get("cli_command") or "").strip()
    detail = str(entry.get("detail") or "").strip()
    if str(entry.get("reason") or "").strip().lower() == "probe_unreachable":
        suffix = f" ({detail})" if detail else ""
        return f"⚠ {label} verification unavailable{suffix}. Retry Refresh when back online."
    suffix = f" ({detail})" if detail else ""
    action = f"Run `{cmd}` to reconnect automatically." if cmd else "Sign in again to reconnect."
    return f"⚠ {label} OAuth expired{suffix}. {action}"


def format_restored_cli_notice(entry: dict[str, Any]) -> str:
    label = str(entry.get("provider_label") or entry.get("provider") or "Provider")
    return f"✓ {label} OAuth reconnected."
