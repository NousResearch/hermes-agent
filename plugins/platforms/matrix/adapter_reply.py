"""Matrix reply context: the inline ``> quote`` fallback, or the quoted event itself when there is none."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Reply fallback prefix: "> <@alice:example.org> quoted\n> more\n\nactual reply" ("> * <@alice..." for an emote).
_MATRIX_REPLY_FALLBACK_PILL_RE = re.compile(r"^>\s*(?:\*\s*)?<(@[^>]+)>\s*(.*)$")

_LOOKUP_SECONDS = 3
_NO_QUOTE = (None, None, None)


def _has_reply_fallback(body: str) -> bool:
    """A fallback names the quoted sender on its first line; any other leading ``> `` is the user's own text."""
    return body.startswith("> ") and _MATRIX_REPLY_FALLBACK_PILL_RE.match(body.split("\n", 1)[0]) is not None


def _extract_reply_fallback(body: str) -> tuple[Optional[str], Optional[str]]:
    """Return (quoted_text, author_mxid) from the inline reply fallback; author from the first-line pill."""
    if not body or not body.startswith("> "):
        return None, None
    quoted_lines: list[str] = []
    author_id: Optional[str] = None
    for line in body.split("\n"):
        if not (line.startswith("> ") or line == ">"):  # a bare ">" is a blank line inside the quote
            break
        content = line[2:]
        if author_id is None:
            pill_match = _MATRIX_REPLY_FALLBACK_PILL_RE.match(line)
            if pill_match:
                author_id = pill_match.group(1)
                content = pill_match.group(2)  # drop the pill from the visible quote
        quoted_lines.append(content)
    quoted_text = "\n".join(quoted_lines).strip() or None
    return quoted_text, author_id


def _strip_reply_fallback(body: str) -> str:
    """Strip the inline ``> quote\\n\\nreply`` fallback prefix; unchanged if absent."""
    if not body or not body.startswith("> "):
        return body
    stripped = []
    past_fallback = False
    for line in body.split("\n"):
        if not past_fallback:
            if line.startswith("> ") or line == ">":
                continue
            past_fallback = True
            if line == "":
                continue
        stripped.append(line)
    return "\n".join(stripped) if stripped else body


def _split_reply_fallback(body: str) -> tuple[str, str]:
    """Split ``> quote\\n\\nreply`` into ``(quote_block, reply_text)``; ``("", body)`` when absent.

    The two halves always concatenate back to *body* verbatim (``quote + reply == body``), so
    callers can transform one half and rebuild the body without disturbing the other. The blank
    separator line belongs to the quote block. Used to keep the ``> <@user:srv>`` reply pill —
    the only mention text in a reply-to-the-bot — out of whole-body rewrites.
    """
    if not body or not body.startswith("> "):
        return "", body
    lines = body.split("\n")
    idx = 0
    while idx < len(lines) and (lines[idx].startswith("> ") or lines[idx] == ">"):
        idx += 1
    if idx < len(lines) and lines[idx] == "":
        idx += 1  # the blank line separating the quote from the reply belongs to the quote
    head = "\n".join(lines[:idx])
    return (head, "") if idx >= len(lines) else (head + "\n", "\n".join(lines[idx:]))


async def _event_source(client: Any, event: Any) -> dict[str, Any]:
    """The event as plain JSON, decrypted first when it came from an encrypted room."""
    source = event.serialize()
    if source.get("type") == "m.room.encrypted":
        source = (await client.crypto.decrypt_megolm_event(event)).serialize()
    return source


async def _latest_edit(client: Any, source: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Content of the newest edit the homeserver bundled with *source*. A streamed answer is sent as
    its first words and edited to full length, so the original body alone quotes only a fragment."""
    edit = ((source.get("unsigned") or {}).get("m.relations") or {}).get("m.replace")
    if not edit or edit.get("sender") != source.get("sender"):
        return None
    if edit.get("type") == "m.room.encrypted":
        from mautrix.types import EncryptedEvent
        edit = await _event_source(client, EncryptedEvent.deserialize(edit))
    return (edit.get("content") or {}).get("m.new_content")


async def fetch_reply_context(adapter: Any, room_id: str, reply_to: str) -> tuple:
    """Return (quoted_text, author_mxid, author_name) of the event a reply points at."""
    client = adapter._client
    event = await client.get_event(room_id, reply_to)
    unsigned = event.serialize().get("unsigned")
    source = await _event_source(client, event)
    source["unsigned"] = unsigned  # decryption does not carry the bundled edit over
    content = source.get("content") or {}
    body = (await _latest_edit(client, source) or content).get("body")
    if not isinstance(body, str):
        return _NO_QUOTE
    if (content.get("m.relates_to") or {}).get("m.in_reply_to") and _has_reply_fallback(body):
        body = _strip_reply_fallback(body)  # the quoted message's own quote is not its text
    author = source.get("sender")
    return (body, author, await adapter._get_display_name(room_id, author)) if body.strip() else _NO_QUOTE


def _reply_target(relates_to: dict) -> Optional[str]:
    return (relates_to.get("m.in_reply_to") or {}).get("event_id")


def _is_thread_pointer(relates_to: dict) -> bool:
    """The reply pointer thread-unaware apps need: transport context, not a genuine reply."""
    return relates_to.get("rel_type") == "m.thread" and relates_to.get("is_falling_back") is True


def start_quote_lookup(adapter: Any, room_id: str, body: str, relates_to: dict) -> Optional[asyncio.Task]:
    """Fetch the message a quote-less reply points at. The handlers of one sync run concurrently, so any
    other message gets the room's running lookup to wait for: a reply must not fall behind it."""
    earlier = adapter._quote_lookups.get(room_id)
    reply_to = _reply_target(relates_to)
    if not reply_to or _has_reply_fallback(body) or _is_thread_pointer(relates_to) or not adapter._client:
        return earlier

    async def lookup() -> tuple:
        quote = _NO_QUOTE
        try:
            async with asyncio.timeout(_LOOKUP_SECONDS):  # fetch and decrypt; the next sync waits for this
                quote = await fetch_reply_context(adapter, room_id, reply_to)
        except Exception:
            logger.debug("Matrix: failed to fetch reply target %s in %s", reply_to, room_id, exc_info=True)
        if earlier:
            await earlier  # started before this one, so it adds no time beyond its own limit
        if adapter._quote_lookups.get(room_id) is asyncio.current_task():
            del adapter._quote_lookups[room_id]
        return quote

    task = adapter._quote_lookups[room_id] = asyncio.create_task(lookup())
    return task


async def extract_reply_context(
    adapter: Any, room_id: str, body: str, relates_to: dict, lookup: Optional[asyncio.Task] = None):
    """Strip transport quotes and recover genuine reply metadata best-effort."""
    lookup = lookup or start_quote_lookup(adapter, room_id, body, relates_to)
    fetched = await lookup if lookup else _NO_QUOTE
    reply_to = _reply_target(relates_to)
    if _is_thread_pointer(relates_to):
        return _strip_reply_fallback(body) if _has_reply_fallback(body) else body, None, None, None, None
    reply_to_text = reply_to_author_id = reply_to_author_name = None
    if reply_to and _has_reply_fallback(body):
        reply_to_text, reply_to_author_id = _extract_reply_fallback(body)
        body = _strip_reply_fallback(body)
        # Resolve the replied-to author's display name (falls back to localpart).
        if reply_to_author_id:
            reply_to_author_name = await adapter._get_display_name(room_id, reply_to_author_id)
    elif reply_to:
        reply_to_text, reply_to_author_id, reply_to_author_name = fetched
    return body, reply_to, reply_to_text, reply_to_author_id, reply_to_author_name
