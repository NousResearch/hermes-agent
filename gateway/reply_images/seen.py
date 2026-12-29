"""A reply's picture is fetched only when the session has already seen its address.

``![alt](url)`` and ``<img src=url>`` in a reply make the gateway, or the chat platform, request
``url`` with no tool call and no approval. Text the agent read could therefore have the reply
carry words of the chat to any host, inside a picture address. An address the session has seen
word for word cannot hold such words, so only those are fetched: one in a user message, or one in
a tool result that the model had not written before the tool answered (a tool that repeats its
arguments shows nothing new). Every other tag is delivered as its address in code formatting,
which no platform opens for a preview.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from session_rules.turns import is_compaction_summary_message

logger = logging.getLogger(__name__)

# Image tags ``extract_images`` turns into attachments (the streamed display hides the same tags).
MD_IMAGE_TAG_PATTERN = r'!\[([^\]]*)\]\((https?://[^\s\)]+)\)'
HTML_IMAGE_TAG_PATTERN = r'<img\s+src=["\']?(https?://[^\s"\'<>]+)["\']?\s*/?>\s*(?:</img>)?'
IMAGE_URL_MARKERS = ('.png', '.jpg', '.jpeg', '.gif', '.webp', 'fal.media', 'fal-cdn', 'replicate.delivery')

_TAGS = ((re.compile(MD_IMAGE_TAG_PATTERN), 2), (re.compile(HTML_IMAGE_TAG_PATTERN), 1))
# Where a seen address ends: sentence or markup closers may follow it, more of an address may not
# (a reply must not fetch the first part of a longer address either).
_ADDRESS_END = r"""[.,;:!?)\]}]*(?![^\s<>"'`\\])"""
# The lookup shares two worker slots with the attachment history check, so a busy one is retried.
_LOOKUP_ATTEMPTS, _LOOKUP_PAUSE_SECONDS = 2, 0.25


def _text(value: Any) -> str:
    """Message content as text; structured content as JSON, which leaves an address as written."""
    if isinstance(value, str):
        return value
    return "" if value is None else json.dumps(value, ensure_ascii=False, default=str)


@dataclass(frozen=True)
class SeenText:
    """What a session's users and tools said, in order, next to what its model wrote."""

    rows: tuple[tuple[str, str], ...] = ()  # (who: "user", "tool" or "model", text)

    @classmethod
    def of(cls, messages: Optional[Iterable[dict[str, Any]]]) -> SeenText:
        rows = []
        for message in messages or ():
            role, text = message.get("role"), _text(message.get("content")) + _text(message.get("api_content"))
            if role == "assistant" or is_compaction_summary_message(message):  # a summary is model text
                rows.append(("model", text + _text(message.get("tool_calls"))))
            elif role in ("user", "tool", "function"):
                rows.append(("tool" if role == "function" else role, text))
        return cls(tuple(rows))

    def __contains__(self, url: object) -> bool:
        if not isinstance(url, str):
            return False
        whole, written = re.compile(re.escape(url) + _ADDRESS_END), False
        for who, text in self.rows:
            if who == "model":
                written = written or url in text
            elif (who == "user" or not written) and whole.search(text):
                return True
        return False


def _as_code(alt: str, url: str) -> str:
    code = "`" + url.replace("`", "%60") + "`"  # a backquote would end the code span early
    return f"{alt.strip()}: {code}" if alt.strip() else code


def unseen_as_text(adapter, text: str, seen: SeenText) -> str:
    """``text`` with each picture tag whose address is not in ``seen`` replaced by that address
    in code formatting, so ``extract_images`` finds only the pictures that may be fetched."""
    unseen = {url for url, _ in adapter.extract_images(text)[0] if url not in seen}
    if not unseen:
        return text
    for pattern, url_group in _TAGS:
        text = pattern.sub(
            lambda m, g=url_group: _as_code(m.group(1) if g == 2 else "", m.group(g))
            if m.group(g) in unseen else m.group(0), text)
    return text


async def session_seen(adapter, session_key: Optional[str], reply: str) -> SeenText:
    """What the session behind ``session_key`` has seen, read only for a ``reply`` that can hold a
    picture tag. Nothing when the transcript cannot be read: its pictures then arrive as addresses."""
    store = getattr(adapter, "_session_store", None)
    if not store or not session_key or ("![" not in reply and "<img" not in reply):
        return SeenText()

    def read(key: str) -> SeenText:
        peek = getattr(store, "peek_session_id", None)  # transcripts are keyed by session id
        return SeenText.of(store.load_transcript((peek(key) if callable(peek) else None) or key))

    for attempt in range(_LOOKUP_ATTEMPTS):
        seen = await adapter._bounded_history_media_paths_for_session(
            session_key, read, effect="delivering this reply's pictures as their addresses")
        if isinstance(seen, SeenText):
            return seen
        if attempt + 1 < _LOOKUP_ATTEMPTS:
            await asyncio.sleep(_LOOKUP_PAUSE_SECONDS)
    return SeenText()


async def send_unseen_as_text(adapter, text: str, session_key: Optional[str], chat_id: str,
                              metadata: Optional[dict[str, Any]]) -> list[tuple[str, str]]:
    """For a reply whose text was already streamed: the pictures to attach. The stream hid every
    picture tag, so the ones that are not fetched are sent here, as addresses in code formatting."""
    images, _ = adapter.extract_images(text)
    if not images:
        return images
    seen = await session_seen(adapter, session_key, text)
    unseen = list(dict.fromkeys(_as_code(alt, url) for url, alt in images if url not in seen))
    if unseen:
        try:
            await adapter.send(chat_id, "\n".join(unseen), metadata=metadata)
        except Exception as e:  # health: allow BLE001 -- a failed text send must not drop the reply's attachments
            logger.warning("[%s] Could not send %d picture address(es) as text: %s", adapter.name, len(unseen), e)
    return [image for image in images if image[0] in seen]
