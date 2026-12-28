"""What a cron fire reads from its persisted job origin: the DM shape and relay egress discriminators."""

from __future__ import annotations

import contextlib
from typing import Any, Optional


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
    same_chat = (str(origin.get("platform", "")).lower() == str(platform_name).lower()
                 and str(origin.get("chat_id", "")) == str(chat_id))
    if origin_chat_type and same_chat:
        return origin_chat_type == "dm"
    if str(chat_id).startswith("D"):
        return True
    return (str(platform_name).lower() == "telegram"
            and looks_like_telegram_private_chat_id(str(chat_id)))


def named_thread_seed_kwargs(t: Any, seed_kwargs: dict) -> Optional[dict]:
    """Seed arguments that key an explicitly named thread/topic target like its reply, or None to
    leave it to the plain mirror. Per-user threads (``thread_sessions_per_user``) key on the
    replier, so the seed carries the scheduling user; without one the mirror (which resolves that
    user's existing row) keeps the job. Slack keys carry the workspace id, so an origin-less job
    resolves it from the target chat (as the handoff path does)."""
    kwargs = dict(seed_kwargs)
    extra = getattr(t.pconfig, "extra", None) or {}
    # The top-level setting reaches platform extras only on adapters the runner starts, not on this config.
    per_user = extra.get("thread_sessions_per_user") or getattr(t.config, "thread_sessions_per_user", False)
    if not t.is_dm_target and per_user:
        if not t.origin_user_id:
            return None
        kwargs["user_id"] = str(t.origin_user_id)
    if not kwargs.get("scope_id"):
        resolver = getattr(t.runtime_adapter, "scope_id_for_chat", None)
        with contextlib.suppress(Exception):
            scope = resolver(str(t.chat_id)) if callable(resolver) else None
            kwargs["scope_id"] = scope if isinstance(scope, str) and scope else None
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
