"""Telegram bot profile identity sync helpers (display name and profile photo)."""
from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any, Mapping, Optional

from gateway.profile_identity_sync import (
    ProfileIdentity,
    default_state_path,
    load_profile_identity,
    load_sync_state,
    plan_identity_sync,
    save_sync_state,
)

logger = logging.getLogger(__name__)


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


async def _push_telegram_display_name(bot: Any, display_name: str) -> bool:
    """Update bot display name via python-telegram-bot or raw Bot API fallback."""
    set_my_name = getattr(bot, "set_my_name", None)
    if callable(set_my_name):
        await _maybe_await(set_my_name(name=display_name))
        return True

    do_api_request = getattr(bot, "do_api_request", None)
    if callable(do_api_request):
        await _maybe_await(do_api_request("setMyName", api_kwargs={"name": display_name}))
        return True

    logger.debug("[telegram-identity-sync] Bot object does not expose set_my_name or do_api_request")
    return False


async def _push_telegram_photo(bot: Any, avatar_path: Path) -> bool:
    """Update bot profile photo via python-telegram-bot or raw Bot API fallback."""
    set_my_profile_photo = getattr(bot, "set_my_profile_photo", None)
    if callable(set_my_profile_photo):
        with avatar_path.open("rb") as photo_file:
            await _maybe_await(set_my_profile_photo(photo=photo_file))
        return True

    do_api_request = getattr(bot, "do_api_request", None)
    if callable(do_api_request):
        photo_bytes = avatar_path.read_bytes()
        await _maybe_await(
            do_api_request(
                "setMyPhoto",
                api_kwargs={"photo": {"type": "static", "media": photo_bytes}},
            )
        )
        return True

    logger.debug(
        "[telegram-identity-sync] Bot object does not expose set_my_profile_photo or do_api_request"
    )
    return False


async def sync_telegram_profile_identity(
    bot: Any,
    profile_dir: Path,
    *,
    enabled: bool = False,
    force: bool = False,
    profile_name: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    state_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Sync local profile identity to Telegram bot account when explicitly enabled.

    Never raises; logs failures and preserves prior state for any failed field.
    """
    summary: dict[str, Any] = {
        "enabled": bool(enabled),
        "display_name_synced": False,
        "avatar_synced": False,
        "errors": [],
    }
    if not enabled:
        return summary

    if bot is None:
        summary["errors"].append("missing_bot")
        return summary

    try:
        identity: ProfileIdentity = load_profile_identity(
            profile_dir,
            profile_name=profile_name,
            metadata=metadata,
        )
        resolved_state_path = Path(state_path) if state_path else default_state_path(profile_dir)
        state = load_sync_state(resolved_state_path)
        plan = plan_identity_sync(identity, state, "telegram", force=force)

        platform_state = dict(state.get("telegram") or {})

        if plan.sync_display_name and plan.display_name is not None:
            try:
                if await _push_telegram_display_name(bot, plan.display_name):
                    platform_state["display_name_hash"] = plan.next_display_name_hash
                    summary["display_name_synced"] = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[telegram-identity-sync] Failed syncing display name for profile '%s': %s",
                    identity.profile_name,
                    exc,
                )
                summary["errors"].append(f"display_name:{type(exc).__name__}")

        if plan.sync_avatar and plan.avatar_path is not None:
            try:
                if await _push_telegram_photo(bot, plan.avatar_path):
                    platform_state["avatar_hash"] = plan.next_avatar_hash
                    summary["avatar_synced"] = True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "[telegram-identity-sync] Failed syncing avatar for profile '%s': %s",
                    identity.profile_name,
                    exc,
                )
                summary["errors"].append(f"avatar:{type(exc).__name__}")

        if summary["display_name_synced"] or summary["avatar_synced"]:
            state["telegram"] = platform_state
            save_sync_state(resolved_state_path, state)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[telegram-identity-sync] Unexpected error while syncing profile '%s': %s",
            profile_dir,
            exc,
        )
        summary["errors"].append(f"unexpected:{type(exc).__name__}")

    return summary
