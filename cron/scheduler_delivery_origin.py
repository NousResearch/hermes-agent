"""What a cron fire takes from its persisted job origin: the DM shape, relay egress discriminators,
and the origin thread an explicit ``platform:chat`` target adopts unless it asks for the top level."""

from __future__ import annotations

import contextlib
from typing import Any, Callable, Optional

# Cron-only deliver-token suffix that selects a chat's top level instead of the origin thread.
TOP_LEVEL_SUFFIX = ":none"


def _is_origin_chat(origin: dict, platform_name: str, chat_id) -> bool:
    return (str(origin.get("platform", "")).lower() == str(platform_name).lower()
            and str(origin.get("chat_id", "")) == str(chat_id))


def target_is_dm(origin: dict, platform_name: str, chat_id) -> bool:
    """Whether a delivery target is a DM, for the seed's chat_type and the in_channel gate. The
    origin's chat_type decides when the target is the origin's chat (any thread in it); any other
    target, and every target of an origin-less job (a manifest-defined or explicitly targeted
    one), reads its own id: Slack DM ids start with "D", and a Telegram private chat's id is the
    user's, always positive (groups and channels are negative). A wrong answer seeds a row the
    reply never resolves to: ``group`` for a DM-topic reply, ``dm`` for a group-topic one."""
    from gateway.delivery import looks_like_telegram_private_chat_id
    origin = origin or {}
    origin_chat_type = str(origin.get("chat_type") or "").lower()
    if origin_chat_type and _is_origin_chat(origin, platform_name, chat_id):
        return origin_chat_type == "dm"
    if str(chat_id).startswith("D"):
        return True
    return (str(platform_name).lower() == "telegram"
            and looks_like_telegram_private_chat_id(str(chat_id)))


def inchannel_seed_allowed(*, is_dm: bool, user_id: Optional[str]) -> bool:
    """Whether the flat in_channel seed may run. Group keys are user-isolated
    (``…:group:<chat_id>:<user_id>``): seeding without a real user_id creates an orphan session no
    reply resolves to — worse than no seed. DM keys omit user_id, so DMs are always seedable."""
    return bool(is_dm or user_id)


def flat_dm_seedable(origin: dict, chat_id) -> bool:
    """Whether a DM that is not the job's origin may get the ``in_channel`` flat seed. The seed takes
    its workspace from the origin and replaces a stopped session, so a job from a group leaves
    another chat's DM to the plain mirror; so does an id that does not say it is a Slack DM."""
    origin_chat_type = str(origin.get("chat_type") or "").lower()
    return origin_chat_type == "dm" or (not origin_chat_type and str(chat_id).startswith("D"))


def _reply_scope_id(t: Any) -> Optional[str]:
    """Workspace id a reply in the target chat carries; None when unknown or claimed by several.
    The origin's own id says nothing about another chat."""
    scope = t.origin.get("scope_id") if _is_origin_chat(t.origin, t.platform_name, t.chat_id) else None
    resolver = getattr(t.runtime_adapter, "scope_id_for_chat", None)
    if not scope and callable(resolver):
        with contextlib.suppress(Exception):
            scope = resolver(str(t.chat_id))
    return scope if isinstance(scope, str) and scope else None


def _per_user_threads(t: Any) -> bool:
    """``thread_sessions_per_user`` as the session store keys it. On a gateway serving several
    profiles that is the launch profile's value, not the job profile's."""
    store_config = getattr(getattr(t.runtime_adapter, "_session_store", None), "config", None)
    value = getattr(store_config, "thread_sessions_per_user", None)
    if isinstance(value, bool):
        return value
    extra = getattr(t.pconfig, "extra", None) or {}
    # The top-level setting reaches platform extras only on adapters the runner starts, not on this config.
    return bool(extra.get("thread_sessions_per_user") or getattr(t.config, "thread_sessions_per_user", False))


def named_thread_seed_kwargs(t: Any, seed_kwargs: dict) -> Optional[dict]:
    """Seed arguments that key a named thread/topic target exactly like its reply, or None to leave
    the brief to the plain mirror, which only appends and so loses it when the thread has no session
    yet (#157965): when the reply's key cannot be known, and when the mirror already
    finds the thread's session (it appends without touching it). Known are Telegram, Slack and
    Discord threads, and a Matrix room only through an origin that names its type (a room id does
    not). Per-user threads key on the replier, so the seed carries the scheduling user."""
    platform = str(t.platform_name).lower()
    if platform == "matrix":
        if (not _is_origin_chat(t.origin, platform, t.chat_id)
                or str(t.origin.get("chat_type") or "").lower() not in ("dm", "group")):
            return None
    elif platform not in ("telegram", "slack", "discord"):
        return None
    kwargs = {**seed_kwargs, "scope_id": _reply_scope_id(t), "keep_existing": True}
    if platform == "slack" and not kwargs["scope_id"]:
        return None
    if platform == "telegram":
        if not str(t.chat_id).lstrip("-").isdigit():
            return None  # an @name target: its replies key on the numeric id
        if t.is_dm_target:
            kwargs["user_id"] = str(t.chat_id)  # a private chat's id is its user's; /topic mode is stored per user
    if not t.is_dm_target and _per_user_threads(t):
        if not t.origin_user_id:
            return None
        kwargs["user_id"] = str(t.origin_user_id)
        return kwargs  # the mirror would settle for another member's session here
    from gateway.mirror import _find_session_id
    if _find_session_id(platform, str(t.chat_id), thread_id=str(t.thread_id), user_id=t.origin_user_id):
        return None
    return kwargs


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
    if _is_origin_chat(origin, platform_key, chat_id) and origin.get("thread_id") and not is_stale(origin):
        return origin.get("thread_id")
    return thread_id
