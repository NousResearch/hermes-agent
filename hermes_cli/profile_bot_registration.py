"""Register an existing Hermes profile using the native Bot Mode lifecycle."""

from __future__ import annotations

import asyncio
import os
import time

_BOT_KEY = "hermes-bots"
_BOT_CHAT = "Bot Chat"


class BotRegistrationError(ValueError):
    """Registration is refused or cannot be verified."""


def validate_registration(name: str, title: str | None) -> tuple[str, str]:
    from hermes_cli.profiles import normalize_profile_name, validate_profile_name

    try:
        name = normalize_profile_name(name)
        validate_profile_name(name)
    except ValueError as exc:
        raise BotRegistrationError("Choose an existing named profile, not default.") from exc
    if name == "default":
        raise BotRegistrationError("Choose an existing named profile, not default.")
    title = name if title is None else title.strip()
    if not title or len(title) > 80 or not title.isprintable():
        raise BotRegistrationError("Bot title must be 1 to 80 printable characters.")
    return name, title


async def _find_profile(client, name):
    roster = await client.rpc("profiles.list", include_sessions=True)
    for row in roster.get("profiles", ()):
        if row.get("name") == name and not row.get("is_default"):
            return row
    raise BotRegistrationError(f"Profile {name!r} is not on this gateway's roster.")


def _canonical_id(row):
    session = row.get("canonical_session") or {}
    return session.get("id") if session.get("root_title") == _BOT_CHAT else None


async def register_bot(client, name: str, title: str) -> tuple[str, bool]:
    """Write only a new Bot Mode roster entry and ensure its canonical chat.

    Use the same gateway CAS write as Desktop. On retry, a matching entry is
    reused and a different title is never overwritten. A partial registration
    can be resumed without re-installing the profile or creating a second chat.
    """
    name, title = validate_registration(name, title)
    row = await _find_profile(client, name)
    metadata = row.get("ui_meta") or {}
    revisions = row.get("ui_meta_revisions")
    if not isinstance(revisions, dict):
        raise BotRegistrationError("This gateway does not support revision-checked Bot Mode registration.")
    if _BOT_KEY in metadata:
        entry = metadata[_BOT_KEY]
        if not isinstance(entry, dict) or entry.get("title") != title:
            raise BotRegistrationError(f"Profile {name!r} already has different Bot Mode settings.")
    else:
        result = await client.rpc(
            "profiles.configure", name=name, profile=name,
            ui_meta={_BOT_KEY: {
                "title": title,
                "description": row.get("description") or "",
                "created": time.time_ns() // 1_000_000,
            }},
            ui_meta_expected_revisions={_BOT_KEY: revisions.get(_BOT_KEY, 0)},
        )
        if not result.get("ok") or result.get("applied", {}).get("ui_meta") is not True:
            raise BotRegistrationError("Gateway did not register the bot. Check the roster before retrying.")
    registered = _BOT_KEY not in metadata
    sid = _canonical_id(row)
    if not sid:
        # The authority atomically adopts or creates the titled session.
        # This is a GUI Bot Chat, not a CLI conversation or an intro model turn.
        await client.rpc(
            "session.create", profile=name, title=_BOT_CHAT, source="gui",
            hidden=True, follow_profile_config=True,
        )
    verified = await _find_profile(client, name)
    if ((verified.get("ui_meta") or {}).get(_BOT_KEY) or {}).get("title") != title:
        raise BotRegistrationError("The roster did not confirm this bot's registration.")
    verified_sid = _canonical_id(verified)
    if not verified_sid:
        raise BotRegistrationError("Bot Mode identity exists, but no canonical chat was confirmed. Retry registration.")
    return verified_sid, registered


def register_local_bot(name: str, title: str) -> tuple[str, bool]:
    """Use only a discoverable local owner; do not start or switch gateways."""
    from hermes_cli.gateway_client import connect_gateway
    from hermes_cli.sessions_owner import live_owner
    from hermes_cli.profiles import get_profile_dir, profile_is_parked, profile_is_standalone
    from agent.runtime_scope import bind_profile_scope
    from hermes_constants import get_default_hermes_root

    if os.environ.get("HERMES_TUI_GATEWAY_URL", "").strip():
        raise BotRegistrationError("Run this on the host that owns the profile, not through a remote gateway override.")
    name, title = validate_registration(name, title)
    try:
        target = get_profile_dir(name)
    except ValueError as exc:
        raise BotRegistrationError(f"Profile {name!r} does not exist on this host.") from exc
    if not target.is_dir():
        raise BotRegistrationError(f"Profile {name!r} does not exist on this host.")
    # An authenticated CLI ticket is profile-bound. Discover and dial as the
    # target, never route a write for it through the caller's default ticket.
    with bind_profile_scope(target, hydrate_secrets=False, defer_terminal=True):
        endpoint = live_owner()
        if endpoint is None and not profile_is_parked(target) and not profile_is_standalone(target):
            # A just-installed profile may not be served until the next scan.
            # Ask the existing host to admit only this profile, without restart.
            from hermes_cli.gateway_profile_lifecycle import serve_profile_hot
            root = get_default_hermes_root(home=target)
            serve_profile_hot(root, name)
            endpoint = live_owner()
        if endpoint is None:
            raise BotRegistrationError("No running local Hermes gateway serves this profile.")

        async def run():
            async with connect_gateway(endpoint) as client:
                return await register_bot(client, name, title)

        return asyncio.run(run())
