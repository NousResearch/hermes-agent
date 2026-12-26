"""What a cron fire takes from its persisted job origin: relay egress discriminators, and the
origin thread an explicit ``platform:chat`` target adopts unless it asks for the top level."""

from __future__ import annotations

from typing import Any, Callable, Optional

# Cron-only deliver-token suffix that selects a chat's top level instead of the origin thread.
TOP_LEVEL_SUFFIX = ":none"


def stamp_origin_discriminators(t: Any, route_metadata: dict, media_metadata: dict) -> None:
    """Stamp the origin's ``scope_id`` / ``user_id`` onto a live send's metadata.

    Relay egress is fail-closed on a discriminator and the RelayAdapter's caches are cold after every
    boot, so the persisted origin supplies them. Origin targets only (a fan-out target's recipient is not
    the origin's author); ``setdefault`` never overrides router or home stamping; ``user_id`` is read by
    relay transports only.
    """
    discriminators = (
        ("scope_id", t.origin.get("scope_id") if t.origin_target else None),
        ("user_id", t.origin_user_id if t.is_relay else None),
    )
    for key, value in discriminators:
        if value:
            route_metadata.setdefault(key, str(value))
            media_metadata.setdefault(key, str(value))


def split_top_level(rest: str) -> tuple[str, bool]:
    """``<chat>:none`` -> ``(<chat>, True)``: the job pins the chat's top level and never inherits the
    origin thread (#148033). Stripped before the platform parser, so no adapter knows the suffix."""
    if rest.lower().endswith(TOP_LEVEL_SUFFIX) and len(rest) > len(TOP_LEVEL_SUFFIX):
        return rest[:-len(TOP_LEVEL_SUFFIX)], True
    return rest, False


def top_level_error(platform_key: str, thread_id: Any, top_level: bool) -> Optional[str]:
    """A ``:none`` target that also names a thread contradicts itself: refused, and the job's run
    result says why (a log line alone leaves its owner with nothing delivered and no reason)."""
    if top_level and thread_id is not None:
        return f"':none' cannot follow a thread; write '{platform_key}:<chat>:none'"
    return None


def adopt_origin_thread(origin: Optional[dict], platform_key: str, chat_id: Any, thread_id: Any,
                        top_level: bool, is_stale: Callable[[dict], bool]) -> Any:
    """Thread for an explicit target. A chat-only target on the origin chat adopts the origin lane where
    it is a durable place (Telegram topic, Slack thread); Matrix/Mattermost threads are per-message
    ids, so those stay top-level. ``top_level`` (the ``:none`` suffix) opts out."""
    if top_level or thread_id is not None or platform_key not in ("telegram", "slack") or not origin:
        return thread_id
    if (str(origin.get("platform") or "").lower() == platform_key and str(origin.get("chat_id")) == str(chat_id)
            and origin.get("thread_id") and not is_stale(origin)):
        return origin.get("thread_id")
    return thread_id
