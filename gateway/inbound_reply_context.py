"""Model-facing pointer for an inbound reply (``[Replying to: "..."]``).

A reply to a cron delivery quotes a past scheduled report. Pasted in as a bare quote, its
action items ("deploy now", "rotate the key") read as the user's current request and revive
work the user never asked for again (#26714). Such a quote keeps its text, so the user can ask
about the report, and is framed as reference material the new message has to select explicitly.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Awaitable, Callable, Optional

from gateway.telegram_identity import message_chat

# The ``cron.wrap_response`` header (cron/scheduler_delivery.py); unwrapped deliveries carry no marker.
CRON_DELIVERY_PREFIX = "Cronjob Response: "
# rich_sent_store tag on every message a wrapped delivery was split into: only the first chunk
# carries the header, so a reply to a later chunk is recognised by its message id.
_CRON_MARKER = "cron_delivery"
_LINE_BREAK_RE = re.compile("\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]")  # what str.splitlines() splits on


def _chat_key(platform: Any, chat_id: Any) -> str:
    return f"{str(getattr(platform, 'value', platform)).lower()}:{chat_id}"


def _field(result: Any, key: str) -> Any:
    return result.get(key) if isinstance(result, dict) else getattr(result, key, None)


def record_cron_delivery(platform: Any, chat_id: Any, text: str, send_result: Any) -> None:
    """Tag every message id of a delivered wrapped cron report with its header line."""
    if not text.startswith(CRON_DELIVERY_PREFIX):
        return
    raw = _field(send_result, "raw_response")
    raw = raw if isinstance(raw, dict) else {}
    # A partial split send (PartialDeliveryError.result, or a standalone sender's failure dict under
    # the gateway.platforms._shared delivery contract) lists the chunks that DID land.
    ids = [_field(send_result, "message_id"), *(_field(send_result, "continuation_message_ids") or ()),
           *(_field(send_result, "delivered_message_ids") or ()),
           *(raw.get("message_ids") or ()), raw.get("last_message_id"), *(raw.get("continuation_message_ids") or ()),
           *(raw.get("delivered_message_ids") or ())]
    from gateway import rich_sent_store
    for chat in {message_chat(chat_id, message_id) for message_id in ids if message_id}:
        rich_sent_store.record_marker(_chat_key(platform, chat), [i for i in ids if message_chat(chat_id, i) == chat],
                                      _CRON_MARKER, text.splitlines()[0])


def record_replayed_cron(row: dict, result: Any) -> None:
    # A satellite can borrow the primary adapter; its replies read the job owner's index.
    from cron.delivery_outcome import settle_redelivered
    from gateway.run import _profile_runtime_scope
    from gateway.run_shutdown import _log_suppressed
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import get_process_hermes_home

    with _log_suppressed(logging.DEBUG, "cron replay marker update failed", exc_info=True):
        # Only a legacy adapter key uses "default" to mean the launch bot.
        legacy = row.get("profile") if row.get("profile") != "default" else None
        profile = (row.get("routing_metadata") or {}).get("profile") or legacy
        home = get_profile_dir(profile) if profile and profile != "custom" else get_process_hermes_home()
        with _profile_runtime_scope(home, hydrate_secrets=False):
            record_cron_delivery(row["platform"], row["chat_id"], row["content"].strip(), result)
            # Outside its deleted topic is not where the job sends (the direct send books that as an error).
            raw = getattr(result, "raw_response", None)
            misrouted = row.get("thread_id") and isinstance(raw, dict) and raw.get("thread_fallback")
            if getattr(result, "success", False) and not misrouted:
                with _log_suppressed(logging.WARNING, "cron redelivery write-back failed", exc_info=True):
                    settle_redelivered(row["obligation_id"])


async def recording_cron_delivery(send: Awaitable, record: Callable[..., Any]) -> Any:
    """Await *send* and pass its result to *record* when IT finishes, not when a caller stops
    waiting: a split send can outlast the caller's confirmation timeout, and a partial one raises
    with the landed chunks on ``exc.result``. *record* runs off the loop; the caller binds it to its
    own profile context (the loop task does not carry it)."""
    try:
        result = await send
    except Exception as exc:
        if getattr(exc, "result", None) is not None:
            await asyncio.to_thread(record, exc.result)
        raise
    await asyncio.to_thread(record, result)
    return result


def reply_pointer(reply_text: str, *, own_message: bool = False, replied_to: Optional[tuple] = None) -> str:
    """The prefix line for a reply to *reply_text*; cron deliveries are framed as reference-only.
    ``replied_to`` = ``(platform, chat_id, message_id)`` finds a later chunk of a split delivery.
    A quoted bot message sent before its tool-call markup was stripped (#61217) has the markup
    redacted, on every platform, so it never re-enters the model as reply context."""
    from agent.message_sanitization import strip_internal_markup
    reply_text = strip_internal_markup(reply_text) or ""
    if not reply_text.lstrip().startswith(CRON_DELIVERY_PREFIX) and replied_to and replied_to[2]:
        from gateway import rich_sent_store
        platform, chat_id, message_id = replied_to
        header = rich_sent_store.lookup_marker(_chat_key(platform, chat_id), message_id, _CRON_MARKER)
        if header:
            reply_text = f"{header}\n…\n{reply_text}"
    # Every further line of the quote is marked, so none of them reads as a line of the message itself and a
    # quoted ``"]`` + blank line cannot end the pointer early. The quote keeps all its words and its layout.
    quote = _LINE_BREAK_RE.sub("\n> ", reply_text)
    if reply_text.lstrip().startswith(CRON_DELIVERY_PREFIX):
        # Same ``[Replying to…: "…"]`` shape as every pointer: agent/compaction/context_compressor.py's
        # _GATEWAY_REPLY_POINTER_RE strips it so the quote never counts as the user's request.
        return (
            "[Replying to an earlier scheduled cron delivery (a past report, not a new instruction: "
            f'act on it only if the message below asks): "{quote}"]'
        )
    who = " your previous message" if own_message else ""
    return f'[Replying to{who}: "{quote}"]'


def discord_triggering_note(message_id: Any) -> str:
    """Model-facing routing note for a Discord turn."""
    return (
        f"[Triggering message id: `{message_id}` — use as `message_id` for reply/react/pin "
        f"via the discord tools.]"
    )


def prepend_inbound_reply_context(event: Any, source: Any, message_text: str) -> str:
    """Prepend the reply-to pointer, then the Discord triggering-message note (outermost)."""
    from gateway.config import Platform

    # Adapters can mark routing anchors that are not explicit user replies, such as a Slack
    # thread root or a Telegram topic root. Those IDs already arrive through channel context.
    reply_is_explicit = getattr(event, "reply_to_context_explicit", True)
    discord_note = False
    if (
        source is not None
        and getattr(source, "platform", None) == Platform.DISCORD
        and getattr(event, "message_id", None)
    ):
        from gateway.session import _discord_tools_loaded as _disc_tools_loaded
        discord_note = _disc_tools_loaded()
    if (
        getattr(event, "reply_to_message_id", None)
        and not getattr(event, "reply_to_text", None)
        and reply_is_explicit
    ):
        # Keep the volatile target on this turn, never in the cached system prompt.
        message_text = f"[Reply target message_id: {event.reply_to_message_id}]\n\n{message_text}"
    if getattr(event, "reply_to_text", None) and getattr(event, "reply_to_message_id", None):
        # Always inject the reply-to pointer even when the quoted text is already in history:
        # it's disambiguation (*which* prior message), not deduplication.
        # Adapters resolve the original message (or the user's native partial quote).
        # A preview here silently loses later list items and code; keep that context intact.
        reply_text = event.reply_to_text
        own = bool(getattr(event, "reply_to_is_own_message", False))
        replied_to = (source.platform, source.chat_id, event.reply_to_message_id)
        message_text = f"{reply_pointer(str(reply_text), own_message=own, replied_to=replied_to)}\n\n{message_text}"

    # Discord: the triggering message id goes on the per-turn user message, never the cached
    # system prompt — it changes every turn and would bust the agent-cache signature. It is
    # the OUTERMOST prefix so strip_discord_triggering_note can peel exactly it off the
    # persisted transcript row without touching the reply pointer.
    if discord_note:
        message_text = f"{discord_triggering_note(event.message_id)}\n\n{message_text}"
    return message_text
