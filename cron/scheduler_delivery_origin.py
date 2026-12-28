"""What a cron delivery reads from its persisted job origin, and from the live chat when the origin is silent."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Platforms whose chat ids do not reveal a DM and whose ``get_chat_info`` applies the inbound handler's own
# rule. Not every adapter qualifies: some answer ``dm`` when the lookup fails.
_LIVE_DM_LOOKUP_PLATFORMS = frozenset({"matrix"})


def live_chat_type(adapter: Any, chat_id: Any, loop: Any, job_id: str) -> str:
    """The live adapter's ``get_chat_info`` type for *chat_id*, lowercased; "" without an answer."""
    # Resolve on the CLASS, not the instance: a MagicMock instance auto-creates a truthy
    # ``get_chat_info``, so an instance-level probe would misclassify test doubles.
    get_chat_info = getattr(type(adapter), "get_chat_info", None)
    if not callable(get_chat_info):
        return ""
    try:
        from agent.async_utils import safe_schedule_threadsafe
        future = safe_schedule_threadsafe(get_chat_info(adapter, str(chat_id)), loop)
        # Metadata-only call, so a shorter bound than the send waits is intentional.
        info = future.result(timeout=10) if future is not None else None
    except Exception:
        logger.debug("Job '%s': get_chat_info probe failed for chat=%s", job_id, chat_id, exc_info=True)
        return ""
    return str(info.get("type") or "").lower() if isinstance(info, dict) else ""


def target_is_dm(origin: dict, platform_name: str, chat_id: Any, *, job_id: str, adapter: Any, loop: Any) -> bool:
    """Whether a delivery target is a DM, so its session is seeded on the key the reply builds.

    The origin's ``chat_type`` decides when recorded. Jobs created before it was, or with no origin at all
    (explicit ``deliver``), fall back to the id (Slack DM ids start with "D"), then to the live chat for the
    platforms where the id says nothing. ``adapter`` None skips that lookup.
    """
    origin_chat_type = str(origin.get("chat_type") or "").lower()
    if origin_chat_type:
        return origin_chat_type == "dm"
    if str(chat_id).startswith("D"):
        return True
    if adapter is None or platform_name.lower() not in _LIVE_DM_LOOKUP_PLATFORMS:
        return False
    return live_chat_type(adapter, chat_id, loop, job_id) == "dm"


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
