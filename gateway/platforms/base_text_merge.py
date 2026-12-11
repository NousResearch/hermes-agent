"""Shared text-burst merging for pending and adapter-batched messages."""

from gateway.platform_registry import registered_trait
from gateway.platforms.event import MessageEvent
from gateway.platforms.helpers import append_text


def merge_text_burst(existing: MessageEvent, event: MessageEvent, *, always_absorb_quote: bool = True) -> None:
    """Append a text chunk and let opted-in platforms answer its newest inbound message."""
    if event.text:
        existing.text = append_text(existing.text, event.text)
    existing.absorb_turn_input(event)
    latest_reply = registered_trait(getattr(event.source, "platform", None), "latest_text_reply_anchor", False)
    if always_absorb_quote or latest_reply:
        existing.absorb_reply_context(event)
    if latest_reply and not event.internal and event.message_id:
        existing.message_id = event.message_id
