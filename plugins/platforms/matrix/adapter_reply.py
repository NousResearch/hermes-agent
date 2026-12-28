"""Matrix reply context: the inline ``> quote`` fallback, or the quoted event itself when there is none."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Reply fallback prefix: "> <@alice:example.org> quoted\n> more\n\nactual reply".
_MATRIX_REPLY_FALLBACK_PILL_RE = re.compile(r"^>\s*<(@[^>]+)>\s*(.*)$")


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


async def fetch_reply_context(client: Any, room_id: str, reply_to: str) -> tuple[Optional[str], Optional[str]]:
    """Return (quoted_text, author_mxid) of the event a reply points at."""
    # A stalled context lookup must not hold up inbound delivery. Use the
    # same budget for fetching and decrypting (keys may be unavailable).
    async with asyncio.timeout(10):
        event = await client.get_event(room_id, reply_to)
        unsigned = event.serialize().get("unsigned")
        source = await _event_source(client, event)
        source["unsigned"] = unsigned  # decryption does not carry the bundled edit over
        content = source.get("content") or {}
        body = (await _latest_edit(client, source) or content).get("body")
    if not isinstance(body, str):
        return None, None
    if (content.get("m.relates_to") or {}).get("m.in_reply_to"):
        body = _strip_reply_fallback(body)  # the quoted message's own quote is not its text
    return (body, source.get("sender")) if body.strip() else (None, None)


async def extract_reply_context(adapter: Any, room_id: str, body: str, relates_to: dict):
    """Strip transport quotes and recover genuine reply metadata best-effort."""
    reply_to = (relates_to.get("m.in_reply_to") or {}).get("event_id")
    if relates_to.get("rel_type") == "m.thread" and relates_to.get("is_falling_back") is True:
        # The fallback is transport context, not user text or a genuine reply.
        return _strip_reply_fallback(body) if reply_to else body, None, None, None, None
    reply_to_text = reply_to_author_id = reply_to_author_name = None
    if reply_to and body.startswith("> "):
        reply_to_text, reply_to_author_id = _extract_reply_fallback(body)
        body = _strip_reply_fallback(body)
    elif reply_to and adapter._client:
        try:
            reply_to_text, reply_to_author_id = await fetch_reply_context(adapter._client, room_id, reply_to)
        except Exception:
            logger.debug("Matrix: failed to fetch reply target %s in %s", reply_to, room_id, exc_info=True)
    # Resolve the replied-to author's display name (falls back to localpart).
    if reply_to_author_id:
        reply_to_author_name = await adapter._get_display_name(room_id, reply_to_author_id)
    return body, reply_to, reply_to_text, reply_to_author_id, reply_to_author_name
