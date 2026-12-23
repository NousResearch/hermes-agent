"""Payloads for Slack replies that outgrow one top-level text field."""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

try:
    from .block_kit import MAX_BLOCKS, MAX_SECTION_TEXT
except ImportError:  # Flat plugin-directory import
    from block_kit import MAX_BLOCKS, MAX_SECTION_TEXT

logger = logging.getLogger(__name__)

# Long top-level text can be rejected on edit or split into multiple posts on send.
# chat.*Stream applies its separate limit to the entire stream, including stopStream.
TEXT_LIMIT = 4000
STREAM_MARKDOWN_LIMIT = 12000
LAYOUT_ERRORS = frozenset({
    "invalid_blocks", "invalid_blocks_format", "msg_too_long", "msg_blocks_too_long", "too_many_blocks"})

# Keep Slack links, mentions, HTML escapes and inline code intact across section boundaries.
_ATOM = re.compile(
    r"<[^<>\n]+>|&(?:amp|lt|gt);|```|`[^`\n]+`"
    r"|(?<!\w)(?:\*[^*\n]+\*|_[^_\n]+_|~[^~\n]+~)(?!\w)")


def mrkdwn_sections(formatted: str) -> list[dict[str, Any]] | None:
    """Represent the *whole* formatted message in sections, or decline. Never clamp a final.

    Keep the same mrkdwn as the short edit path. Prefer line/word breaks. A section is an
    independent formatting context, so close and reopen multiline code at the boundary.
    """
    blocks = []
    start = 0
    fenced = False
    while start < len(formatted):
        if len(blocks) == MAX_BLOCKS:
            return None
        prefix = "```\n" if fenced else ""
        end = start + MAX_SECTION_TEXT - len(prefix)
        if end < len(formatted):
            end -= 4  # room for a closing fence
            line = formatted.rfind("\n", start, end)
            space = formatted.rfind(" ", start, end)
            cut = line if line > start + MAX_SECTION_TEXT // 2 else space
            if cut > start:
                end = cut + 1
            for atom in _ATOM.finditer(formatted, start):
                if atom.start() >= end:
                    break
                if atom.end() > end:
                    end = atom.start()
                    break
        if end <= start:
            return None  # one indivisible link exceeds a whole section
        body = formatted[start:end]
        if body.count("```") % 2:
            fenced = not fenced
        suffix = "\n```" if fenced and end < len(formatted) else ""
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": prefix + body + suffix}})
        start = end
    return blocks or None


def bounded_preview(format_message, content: str) -> tuple[str, int]:
    """Fit one preview and remember how much *source* text the request carries.

    Slicing the formatted result can cut an escape sequence. A lost receipt
    must also leave the unsent part of this frame available for continuation.
    """
    limit = min(len(content), TEXT_LIMIT)
    while limit:
        boundary = max(content.rfind(" ", 0, limit), content.rfind("\n", 0, limit))
        end = boundary if boundary > limit // 2 else limit
        formatted = format_message(content[:end])
        if len(formatted) <= TEXT_LIMIT:
            return formatted, end
        limit = min(end - 1, end * TEXT_LIMIT // len(formatted))
    raise ValueError("No Slack preview fits the text limit")


class UnconfirmedPost(Exception):
    """The post returned without a receipt for the complete chunk."""


def confirmed_ids(response: Any) -> list[str]:
    """Read Slack's mapping-like response, including any server-side split."""
    if response and response.get("ok") is False:
        raise RuntimeError(response.get("error") or "Slack rejected the post")
    if not response or not response.get("ts"):
        raise UnconfirmedPost("Slack post did not return a successful message timestamp")
    warnings = (response.get("response_metadata") or {}).get("warnings") or ()
    if response.get("warning") == "message_truncated" or "message_truncated" in warnings:
        raise UnconfirmedPost("Slack truncated a message")
    return response.get("split_message_timestamps") or [response.get("ts")]


def receipt(response, sent_ids: list[str], bounded: bool):
    """Report every timestamp to preview tracking, preserving normal single-send receipts."""
    if len(sent_ids) == 1 and not bounded:
        return response
    payload = response if isinstance(response, dict) else getattr(response, "data", {})
    return {**payload, "message_ids": sent_ids, "bounded_preview": bool(bounded)}


async def finish_post(adapter, chat_id, metadata, thread_ts, preview_id, sent_ids):
    """Only after every receipt is in hand, perform best-effort cleanup."""
    try:
        if preview_id and preview_id not in sent_ids:
            await adapter.delete_message(chat_id, preview_id, metadata=metadata)
        if thread_ts:
            await adapter._clear_thread_status_quietly(chat_id, metadata)
    except asyncio.CancelledError:
        # The gateway cancels a slow final flush. Losing the receipt here can
        # make its cancellation handler send the entire answer a second time.
        if not (metadata or {}).get("notify"):
            raise
        logger.debug("[Slack] Cleanup cancelled after confirmed final delivery")


async def post_chunks(adapter, chat_id, team_id, content, formatted, thread_ts, unfurls, sent_ids):
    """Post through the usual chunker. Collect receipts as each part lands, before cleanup."""
    chunks = adapter.truncate_message(formatted, adapter.MAX_MESSAGE_LENGTH)
    broadcast = adapter.config.extra.get("reply_broadcast", False)
    rich = adapter._maybe_blocks(content) if len(chunks) == 1 else None
    last_result = None
    for i, chunk in enumerate(chunks):
        # Slack can split even a sub-40k post into ~4k messages based on
        # top-level text. Pack each already formatted part into one block
        # payload and keep the original string off the wire unless needed.
        long_part = len(chunk) > TEXT_LIMIT
        blocks = rich or (mrkdwn_sections(chunk) if long_part else None)
        kwargs = {"channel": chat_id, "mrkdwn": True, **unfurls}
        if not long_part or not blocks:
            kwargs["text"] = chunk
        if blocks:
            kwargs["blocks"] = blocks
        if thread_ts:
            kwargs["thread_ts"] = thread_ts
            if broadcast and i == 0:
                kwargs["reply_broadcast"] = True
        last_result = await adapter._call_with_block_fallback(
            lambda: adapter._get_client(chat_id, team_id=team_id), "chat_postMessage", kwargs, "send",
            fallback_text=chunk)
        ids = confirmed_ids(last_result)
        sent_ids.extend(ids)
        if len(ids) > 1:
            logger.info("[Slack] Server split part %d/%d (%d characters) into %d messages",
                        i + 1, len(chunks), len(chunk), len(ids))
    return last_result
