"""Shared profile identity helpers for syncing avatar and display name to platform accounts."""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

AVATAR_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")
DEFAULT_STATE_FILENAME = ".profile_identity_sync_state.json"


@dataclass(frozen=True)
class ProfileIdentity:
    """Snapshot of a profile's local display name and avatar asset."""

    profile_name: str
    profile_dir: Path
    display_name: Optional[str]
    avatar_path: Optional[Path]
    display_name_hash: Optional[str]
    avatar_hash: Optional[str]


@dataclass(frozen=True)
class SyncPlan:
    """Computed delta between current profile identity and last synced state."""

    sync_display_name: bool
    sync_avatar: bool
    display_name: Optional[str]
    avatar_path: Optional[Path]
    next_display_name_hash: Optional[str]
    next_avatar_hash: Optional[str]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_display_name(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.strip().split())
    return cleaned or None


def extract_display_name(data: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Extract a normalized display name from profile/bot metadata if present."""
    if not isinstance(data, Mapping):
        return None

    # Check nested bot_mode / bot / identity blocks first, then top-level keys.
    nested_candidates: list[Any] = []
    for container_key in ("bot_mode", "bot", "identity", "profile"):
        container = data.get(container_key)
        if isinstance(container, Mapping):
            for field in ("display_name", "title", "name"):
                nested_candidates.append(container.get(field))

    for candidate in nested_candidates:
        normalized = _normalize_display_name(candidate)
        if normalized:
            return normalized

    for field in ("display_name", "title", "name"):
        normalized = _normalize_display_name(data.get(field))
        if normalized:
            return normalized

    return None


def find_profile_avatar(profile_dir: Path) -> Optional[Path]:
    """Find ``<profile_dir>/assets/avatar.<ext>`` in deterministic extension order."""
    assets_dir = Path(profile_dir) / "assets"
    if not assets_dir.is_dir():
        return None

    for ext in AVATAR_EXTENSIONS:
        candidate = assets_dir / f"avatar{ext}"
        if candidate.is_file():
            return candidate
    return None


def load_profile_identity(
    profile_dir: Path,
    *,
    profile_name: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> ProfileIdentity:
    """Load local identity (display name and avatar path/hash) for a single profile directory."""
    resolved_dir = Path(profile_dir)
    resolved_name = (profile_name or resolved_dir.name or "default").strip() or "default"

    display_name = extract_display_name(metadata)
    display_name_hash = (
        _sha256_bytes(display_name.encode("utf-8")) if display_name is not None else None
    )

    avatar_path = find_profile_avatar(resolved_dir)
    avatar_hash: Optional[str] = None
    if avatar_path is not None:
        try:
            avatar_bytes = avatar_path.read_bytes()
            if avatar_bytes:
                avatar_hash = _sha256_bytes(avatar_bytes)
            else:
                avatar_path = None
        except OSError as exc:
            logger.warning(
                "[profile-identity-sync] Failed reading avatar for profile '%s' at %s: %s",
                resolved_name,
                avatar_path,
                exc,
            )
            avatar_path = None

    return ProfileIdentity(
        profile_name=resolved_name,
        profile_dir=resolved_dir,
        display_name=display_name,
        avatar_path=avatar_path,
        display_name_hash=display_name_hash,
        avatar_hash=avatar_hash,
    )


def default_state_path(profile_dir: Path) -> Path:
    """Return per-profile sync state path inside *profile_dir* to avoid cross-profile collisions."""
    return Path(profile_dir) / DEFAULT_STATE_FILENAME


def load_sync_state(state_path: Path) -> dict[str, Any]:
    """Load persisted sync hashes safely; returns empty dict on missing or corrupt state."""
    path = Path(state_path)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError) as exc:
        logger.warning(
            "[profile-identity-sync] Ignoring unreadable sync state at %s: %s",
            path,
            exc,
        )
        return {}


def save_sync_state(state_path: Path, state: Mapping[str, Any]) -> None:
    """Persist per-platform sync hashes to *state_path*."""
    path = Path(state_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(state), indent=2, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        logger.warning(
            "[profile-identity-sync] Failed writing sync state at %s: %s",
            path,
            exc,
        )


def plan_identity_sync(
    identity: ProfileIdentity,
    state: Mapping[str, Any],
    platform_key: str,
    *,
    force: bool = False,
) -> SyncPlan:
    """Decide whether display name or avatar needs syncing for *platform_key*."""
    platform_state = state.get(platform_key)
    last_name_hash = (
        platform_state.get("display_name_hash")
        if isinstance(platform_state, Mapping)
        else None
    )
    last_avatar_hash = (
        platform_state.get("avatar_hash")
        if isinstance(platform_state, Mapping)
        else None
    )

    has_name = identity.display_name is not None and identity.display_name_hash is not None
    has_avatar = identity.avatar_path is not None and identity.avatar_hash is not None

    sync_name = has_name and (force or identity.display_name_hash != last_name_hash)
    sync_avatar = has_avatar and (force or identity.avatar_hash != last_avatar_hash)

    return SyncPlan(
        sync_display_name=sync_name,
        sync_avatar=sync_avatar,
        display_name=identity.display_name if has_name else None,
        avatar_path=identity.avatar_path if has_avatar else None,
        next_display_name_hash=identity.display_name_hash if has_name else last_name_hash,
        next_avatar_hash=identity.avatar_hash if has_avatar else last_avatar_hash,
    )


def is_profile_identity_sync_enabled(config=None) -> bool:
    from collections.abc import Mapping
    if not isinstance(config, Mapping):
        return False
    for section_key in ("profile_identity_sync", "profile_sync", "identity_sync", "gateway"):
        sec = config.get(section_key)
        if isinstance(sec, Mapping):
            for flag in ("sync_profile_identity", "profile_identity_sync", "enabled"):
                if flag in sec:
                    return bool(sec[flag])
    for top_flag in ("sync_profile_identity", "profile_identity_sync"):
        if top_flag in config:
            return bool(config[top_flag])
    return False


async def sync_profile_identity_now(
    profile_dir,
    platform_handlers,
    *,
    config=None,
    allow_disabled=False,
    force=True,
    profile_name=None,
    metadata=None,
):
    from collections.abc import Mapping
    effective = bool(allow_disabled or is_profile_identity_sync_enabled(config))
    out = {}
    if not effective:
        for k in platform_handlers:
            out[k] = {
                "enabled": False,
                "display_name_synced": False,
                "avatar_synced": False,
                "errors": [],
            }
        return out
    for k, h in platform_handlers.items():
        try:
            r = h(
                profile_dir,
                enabled=True,
                force=force,
                profile_name=profile_name,
                metadata=metadata,
            )
            if inspect.isawaitable(r):
                r = await r
            out[k] = (
                dict(r)
                if isinstance(r, Mapping)
                else {
                    "enabled": True,
                    "display_name_synced": False,
                    "avatar_synced": False,
                    "errors": [],
                }
            )
        except Exception as exc:
            logger.warning("[profile-identity-sync] Manual sync failed on %s: %s", k, exc)
            out[k] = {
                "enabled": True,
                "display_name_synced": False,
                "avatar_synced": False,
                "errors": [f"handler:{type(exc).__name__}"],
            }
    return out
