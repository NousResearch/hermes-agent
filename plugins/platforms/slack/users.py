"""Slack directory data: display hints can be cached; membership decisions cannot."""

import asyncio
import logging

logger = logging.getLogger(__name__)


def members_only(extra: dict) -> bool:
    value = extra.get("workspace_members_only", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError("platforms.slack.extra.workspace_members_only must be true or false")


def _lookup_errors() -> tuple[type[Exception], ...]:
    # The SDK can be installed after plugin discovery. Never log Slack error payloads.
    try:
        from aiohttp import ClientError
        from slack_sdk.errors import SlackClientError
    except ImportError:
        return (OSError, ValueError)
    return (OSError, ValueError, ClientError, SlackClientError)


def explicit_bot_post(event: dict) -> bool:
    # An app_id on its own can also come from a Web API *user* token.
    return bool(event.get("bot_id") or event.get("bot_profile") or event.get("subtype") == "bot_message")


def _full_member(user: dict, team_id: str) -> bool:
    if user.get("team_id") != team_id or user.get("id") == "USLACKBOT":
        return False
    # Slack omits deleted on some active users and is_invited_user after sign-in.
    if any(user.get(key, False) is not False for key in (
            "deleted", "is_invited_user", "is_stranger", "is_workflow_bot")):
        return False
    if not all(user.get(key) is False for key in ("is_bot", "is_restricted", "is_ultra_restricted")):
        return False
    profile = user.get("profile", {})
    return isinstance(profile, dict) and not profile.get("bot_id")


async def verified_identity(client, user_id: str, team_id: str, *, bot: bool, unpack) -> tuple[str, bool] | None:
    """Verify the actor with the receiving install. Never promote a human to the peer-bot path."""
    try:
        payload = unpack(await asyncio.wait_for(client.users_info(user=user_id), timeout=2.0))
    except _lookup_errors() as exc:
        logger.warning("[Slack] Membership lookup failed (%s); refusing sender", type(exc).__name__)
        return None
    user = payload.get("user")
    if payload.get("ok") is not True or not isinstance(user, dict) or user.get("id") != user_id:
        return None
    if bot:
        if user.get("is_bot") is not True and user.get("is_workflow_bot") is not True:
            return None
    elif not _full_member(user, team_id):
        return None
    return display_identity(payload, user_id)


def display_identity(payload: dict, user_id: str) -> tuple[str, bool]:
    """``(display name, is_bot)`` from a users.info payload; name prefers display → real → id."""
    user = payload.get("user", {})
    profile = user.get("profile") or {}
    if not isinstance(profile, dict):
        profile = {}
    is_bot = bool(
        user.get("is_bot")
        or user.get("is_workflow_bot")
        or profile.get("bot_id"))
    name = (
        profile.get("display_name")
        or profile.get("real_name")
        or user.get("real_name")
        or user.get("name")
        or user_id)
    return name, is_bot
