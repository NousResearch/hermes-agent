"""Per-chat relay routing metadata shared by outbound lanes."""

from typing import Any, Optional

from gateway.delivery import looks_like_telegram_private_chat_id


def with_cached_scope(
    adapter, chat_id: str, metadata: Optional[dict[str, Any]], platform: Optional[str] = None
) -> dict[str, Any]:
    """Outbound metadata carrying the tenant discriminators (see _capture_scope).
    Both are attached when known and not already set; the connector tries scope_id
    first and only falls back to user_id on a route miss, so carrying both never
    overrides routing-table resolution.

    ``platform`` is the destination platform when the caller names it explicitly
    (scheduled and home deliveries, which have no inbound to warm the cache). A
    Telegram private chat's id IS its user's id, so such a send still carries
    ``user_id`` when the cache is cold (every restart or wake) and no origin
    supplied one. The connector checks that user against this connection as it
    does for a cached one."""
    meta: dict[str, Any] = dict(metadata or {})
    # ``getattr``: relay tests build bare adapters via ``__new__`` without ``__init__``.
    for key, cache in (
        ("scope_id", adapter._scope_by_chat),
        ("user_id", adapter._dm_user_by_chat),
        ("profile", getattr(adapter, "_profile_by_chat", {})),
    ):
        if not meta.get(key):
            value = cache.get(str(chat_id))
            if value:
                meta[key] = value
    if (not meta.get("user_id") and platform == "telegram"
            and looks_like_telegram_private_chat_id(str(chat_id))):
        meta["user_id"] = str(chat_id)
    return meta
