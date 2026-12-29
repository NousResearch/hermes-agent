"""A reply's picture is fetched only when the session has already seen its address.

``![alt](url)`` and ``<img src=url>`` in a reply make the gateway, or the chat platform, request
``url`` with no tool call and no approval. Text the agent read could therefore have the reply
carry words of the chat to any host, inside a picture address. An address the session has seen
word for word cannot hold such words, so only those are fetched: one that stands in a user message
or a tool result which the model had not written before (a tool or a quote that repeats the
model's own text shows nothing new). Every other tag is delivered as its address in code
formatting.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Collection, Iterable, Iterator, Optional

from session_rules.turns import is_compaction_summary_message

logger = logging.getLogger(__name__)

# Image tags ``extract_images`` turns into attachments (the streamed display hides the same tags).
MD_IMAGE_TAG_PATTERN = r'!\[([^\]]*)\]\((https?://[^\s\)]+)\)'
HTML_IMAGE_TAG_PATTERN = r'<img\s+src=["\']?(https?://[^\s"\'<>]+)["\']?\s*/?>\s*(?:</img>)?'
IMAGE_URL_MARKERS = ('.png', '.jpg', '.jpeg', '.gif', '.webp', 'fal.media', 'fal-cdn', 'replicate.delivery')

_TAGS = ((re.compile(MD_IMAGE_TAG_PATTERN), 2), (re.compile(HTML_IMAGE_TAG_PATTERN), 1))
# Where a seen address ends: sentence or markup closers may follow it, more of an address may not
# (a reply must not fetch the first part of a longer address either).
_ADDRESS_END = r"""[.,;:!?)\]}*_|~。，、；：！？）】」』]*(?![^\s<>"'`\\])"""
# The lookup shares two worker slots with the attachment history check, so a busy one is retried.
_LOOKUP_ATTEMPTS, _LOOKUP_PAUSE_SECONDS = 2, 0.25


def _text(value: Any) -> str:
    """Message content as text; structured content as JSON, which leaves an address as written."""
    if isinstance(value, str):
        return value
    return "" if value is None else json.dumps(value, ensure_ascii=False, default=str)


def _strings(value: Any) -> Iterator[str]:
    """Every string inside tool calls. Arguments are JSON text, where a provider may have escaped
    the letters of an address, so a string that holds JSON is read as its strings too."""
    if isinstance(value, str):
        yield value
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return
    for item in value.items() if isinstance(value, dict) else value if isinstance(value, list) else ():
        for part in item if isinstance(item, tuple) else (item,):
            yield from _strings(part)


def seen_addresses(urls: Iterable[str], messages: Optional[Iterable[dict[str, Any]]]) -> frozenset[str]:
    """Those of ``urls`` that stand word for word in a user message or a tool result of
    ``messages`` (oldest first) which the model had not written before; a summary is model text."""
    undecided = {url: re.compile(re.escape(url) + _ADDRESS_END) for url in urls}
    seen = set()
    for message in messages or ():
        role, text = message.get("role"), _text(message.get("content"))
        if role == "assistant" or is_compaction_summary_message(message):
            text += "\n".join(_strings(message.get("tool_calls")))
            found = [url for url in undecided if url in text]
        elif role in ("user", "tool", "function"):
            found = [url for url, whole in undecided.items() if whole.search(text)]
            seen.update(found)
        else:
            continue
        for url in found:
            del undecided[url]
    return frozenset(seen)


def tag_addresses(text: str) -> set[str]:
    """The address of every picture tag in ``text``."""
    return {match.group(group) for pattern, group in _TAGS for match in pattern.finditer(text)}


def _as_code(alt: str, url: str) -> str:
    code = "`" + url.replace("`", "%60") + "`"  # a backquote would end the code span early
    return f"{alt.strip()}: {code}" if alt.strip() else code


def unseen_as_text(adapter, text: str, seen: Collection[str]) -> str:
    """``text`` with each picture tag whose address is not in ``seen`` replaced by that address
    in code formatting, so ``extract_images`` finds only the pictures that may be fetched."""
    # Again until none is left: the text around a replaced tag can close into a new tag.
    while unseen := {url for url, _ in adapter.extract_images(text)[0] if url not in seen}:
        for pattern, url_group in _TAGS:
            text = pattern.sub(
                lambda m, g=url_group: _as_code(m.group(1) if g == 2 else "", m.group(g))
                if m.group(g) in unseen else m.group(0), text)
    return text


async def session_seen(adapter, session_key: Optional[str], reply: str) -> frozenset[str]:
    """The picture addresses of ``reply`` that the session behind ``session_key`` has seen. None
    of them when its transcript cannot be read: the pictures then arrive as addresses."""
    urls, store, ran = tag_addresses(reply), getattr(adapter, "_session_store", None), []
    if not (urls and store and session_key):
        return frozenset()

    def read(key: str) -> frozenset[str]:
        ran.append(key)
        peek = getattr(store, "peek_session_id", None)  # transcripts are keyed by session id
        # Compacted rows too: what the model wrote before a compaction is still its own text.
        return seen_addresses(urls, store.load_transcript(
            (peek(key) if callable(peek) else None) or key, with_compacted=True))

    for attempt in range(_LOOKUP_ATTEMPTS):
        seen = await adapter._bounded_history_media_paths_for_session(
            session_key, read, effect="delivering this reply's pictures as their addresses")
        # A read that ran and failed is not asked again: that would only make the reply wait longer.
        if isinstance(seen, frozenset) or ran or attempt + 1 == _LOOKUP_ATTEMPTS:
            break
        await asyncio.sleep(_LOOKUP_PAUSE_SECONDS)
    return seen if isinstance(seen, frozenset) else frozenset()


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
            sent = await adapter._send_with_retry(chat_id, "\n".join(unseen), metadata=metadata)
            error = None if getattr(sent, "success", False) else getattr(sent, "error", None) or "refused"
        except Exception as e:  # health: allow BLE001 -- a failed text send must not drop the reply's attachments
            error = e
        if error:
            logger.warning("[%s] Could not send %d picture address(es) as text: %s", adapter.name, len(unseen), error)
    return [image for image in images if image[0] in seen]
