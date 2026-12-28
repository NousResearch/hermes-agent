"""Per-attachment inlining flags shared by inbound media transformations."""
from typing import Any, Optional

from gateway.platforms.event import MessageEvent


def pad_inline_flags(event: MessageEvent) -> list[Optional[bool]]:
    """Represent unspecified legacy flags as None before appending or filtering media."""
    flags = list(getattr(event, "media_text_inlined", []) or [])
    return flags + [None] * (len(event.media_urls) - len(flags))


def honours_as_document(adapter: Any, response: str) -> bool:
    """``[[as_document]]`` in *response*, on a platform that has file messages. Without them the
    attachment goes out the normal way: the base ``send_document`` only posts a failure notice."""
    from gateway.platforms.base import BasePlatformAdapter  # base imports this module
    return "[[as_document]]" in response and (
        getattr(adapter.send_document, "__func__", None) is not BasePlatformAdapter.send_document)
