"""Matrix account-level profile identity sync helpers (display name and avatar)."""
from __future__ import annotations

import inspect
import logging
import mimetypes
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import quote

from gateway.profile_identity_sync import (
    ProfileIdentity,
    default_state_path,
    load_profile_identity,
    load_sync_state,
    plan_identity_sync,
    save_sync_state,
)

logger = logging.getLogger(__name__)

_MIME_BY_EXT: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


def _guess_mime_type(avatar_path: Path) -> str:
    ext = avatar_path.suffix.lower()
    if ext in _MIME_BY_EXT:
        return _MIME_BY_EXT[ext]
    guessed, _ = mimetypes.guess_type(str(avatar_path))
    return guessed or "application/octet-stream"


def _resolve_user_id(client: Any) -> Optional[str]:
    for attr in ("mxid", "user_id", "sender"):
        val = getattr(client, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_mxc_uri(upload_result: Any) -> Optional[str]:
    if isinstance(upload_result, str) and upload_result.startswith("mxc://"):
        return upload_result
    if isinstance(upload_result, Mapping):
        uri = upload_result.get("content_uri") or upload_result.get("mxc_uri")
        if isinstance(uri, str) and uri.startswith("mxc://"):
            return uri
    for attr in ("content_uri", "mxc_uri"):
        uri = getattr(upload_result, attr, None)
        if isinstance(uri, str) and uri.startswith("mxc://"):
            return uri
    return None


async def _push_matrix_display_name(client: Any, display_name: str) -> bool:
    """Update account-level display name only (never room-level state)."""
    set_displayname = getattr(client, "set_displayname", None)
    if callable(set_displayname):
        await _maybe_await(set_displayname(display_name))
        return True

    user_id = _resolve_user_id(client)
    api = getattr(client, "api", None)
    request = getattr(api, "request", None)
    if user_id and callable(request):
        encoded_user = quote(user_id, safe="")
        await _maybe_await(
            request("PUT", f"/_matrix/client/v3/profile/{encoded_user}/displayname", content={"displayname": display_name})
        )
        return True

    logger.debug("[matrix-identity-sync] Matrix client does not expose set_displayname or api.request")
    return False


async def _push_matrix_avatar(client: Any, avatar_path: Path) -> bool:
    """Upload avatar to content repository and set account-level avatar_url only."""
    data = avatar_path.read_bytes()
    mime_type = _guess_mime_type(avatar_path)

    upload_fn = getattr(client, "upload_media", None)
    if not callable(upload_fn):
        api = getattr(client, "api", None)
        upload_fn = getattr(api, "upload_media", None)
    if not callable(upload_fn):
        logger.debug("[matrix-identity-sync] Matrix client does not expose upload_media")
        return False

    try:
        uploaded = await _maybe_await(upload_fn(data, mime_type=mime_type, filename=avatar_path.name))
    except TypeError:
        uploaded = await _maybe_await(upload_fn(data, mime_type))

    mxc_uri = _extract_mxc_uri(uploaded)
    if not mxc_uri:
        raise ValueError("Matrix media upload did not return a valid mxc:// URI")

    set_avatar_url = getattr(client, "set_avatar_url", None)
    if callable(set_avatar_url):
        await _maybe_await(set_avatar_url(mxc_uri))
        return True

    user_id = _resolve_user_id(client)
    api = getattr(client, "api", None)
    request = getattr(api, "request", None)
    if user_id and callable(request):
        encoded_user = quote(user_id, safe="")
        await _maybe_await(
            request("PUT", f"/_matrix/client/v3/profile/{encoded_user}/avatar_url", content={"avatar_url": mxc_uri})
        )
        return True

    logger.debug("[matrix-identity-sync] Matrix client does not expose set_avatar_url or api.request")
    return False


async def sync_matrix_profile_identity(
    client: Any,
    profile_dir: Path,
    *,
    enabled: bool = False,
    force: bool = False,
    profile_name: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    state_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Sync local profile identity to Matrix account-level profile when explicitly enabled.

    Never touches room-level avatars and never raises to caller.
    """
    summary: dict[str, Any] = {
        "enabled": bool(enabled),
        "display_name_synced": False,
        "avatar_synced": False,
        "errors": [],
    }
    if not enabled:
        return summary

    if client is None:
        summary["errors"].append("missing_client")
        return summary

    try:
        identity: ProfileIdentity = load_profile_identity(
            profile_dir,
            profile_name=profile_name,
            metadata=metadata,
        )
        resolved_state_path = Path(state_path) if state_path else default_state_path(profile_dir)
        state = load_sync_state(resolved_state_path)
        plan = plan_identity_sync(identity, state, "matrix", force=force)

        platform_state = dict(state.get("matrix") or {})

        if plan.sync_display_name and plan.display_name is not None:
            try:
                if await _push_matrix_display_name(client, plan.display_name):
                    platform_state["display_name_hash"] = plan.next_display_name_hash
                    summary["display_name_synced"] = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[matrix-identity-sync] Failed syncing display name for profile '%s': %s",
                    identity.profile_name,
                    exc,
                )
                summary["errors"].append(f"display_name:{type(exc).__name__}")

        if plan.sync_avatar and plan.avatar_path is not None:
            try:
                if await _push_matrix_avatar(client, plan.avatar_path):
                    platform_state["avatar_hash"] = plan.next_avatar_hash
                    summary["avatar_synced"] = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[matrix-identity-sync] Failed syncing avatar for profile '%s': %s",
                    identity.profile_name,
                    exc,
                )
                summary["errors"].append(f"avatar:{type(exc).__name__}")

        if summary["display_name_synced"] or summary["avatar_synced"]:
            state["matrix"] = platform_state
            save_sync_state(resolved_state_path, state)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[matrix-identity-sync] Unexpected error while syncing profile '%s': %s",
            profile_dir,
            exc,
        )
        summary["errors"].append(f"unexpected:{type(exc).__name__}")

    return summary
