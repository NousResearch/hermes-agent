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
# The gateway's quote of the message a user replies to (``reply_pointer``). Often that is the bot's own
# text, from a ``/bg`` run or a cron job this session never held, and not every platform says whose it is.
# Greedy: the quoted text may hold the closing characters itself.
_REPLY_QUOTE = re.compile(r'\[Replying to[^"\n]*: ".*"\]\n\n', re.DOTALL)
# The lookup shares two worker slots with the attachment history check, so a busy one is retried.
_LOOKUP_ATTEMPTS, _LOOKUP_PAUSE_SECONDS = 2, 0.25


def _strings(value: Any) -> Iterator[str]:
    """Every string inside structured content or tool calls. Arguments are JSON text, where a provider may
    have escaped the letters of an address, so a string that holds JSON is read as its strings too."""
    if isinstance(value, str):
        yield value
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return
    for item in value.items() if isinstance(value, dict) else value if isinstance(value, list) else ():
        for part in item if isinstance(item, tuple) else (item,):
            yield from _strings(part)


def _whole(url: str) -> re.Pattern[str]:
    """``url`` standing in a text as a whole address. As a Markdown target it ends at the bracket,
    whatever follows: a picture on a page is often a link itself, ``[![alt](url)](page)``."""
    url = re.escape(url)
    return re.compile(rf"(?<=\]\(){url}(?=\))|{url}{_ADDRESS_END}")


def _as_first_written(messages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stored rows with every copy of a message at the place of its first one. A tool result shortened
    in place keeps its row, and its original is archived as a later row with the same uid. A summary may
    carry the uid of the row it was merged into, but it is later text and stays where it is."""
    places: dict[Any, int] = {}
    placed = [(at if is_compaction_summary_message(row) else places.setdefault(row.get("message_uid") or at, at), row)
              for at, row in enumerate(messages)]
    return [row for _place, row in sorted(placed, key=lambda pair: pair[0])]


def seen_addresses(urls: Iterable[str], messages: Optional[Iterable[dict[str, Any]]]) -> frozenset[str]:
    """Those of ``urls`` that stand word for word in a user message or a tool result of
    ``messages`` (oldest first) which the model had not written before; a summary is model text."""
    undecided = {url: _whole(url) for url in urls}
    seen = set()
    for message in _as_first_written(messages or ()):
        role, content = message.get("role"), message.get("content")
        text = content if isinstance(content, str) else "\n".join(_strings(content))
        if role == "assistant" or is_compaction_summary_message(message):
            text = "\n".join((text, *_strings(message.get("tool_calls"))))
            found = [url for url in undecided if url in text]
        elif role in ("user", "tool", "function"):
            text = _REPLY_QUOTE.sub("", text) if role == "user" else text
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
        # Every row: what the model wrote before a compaction, /undo or /retry is still its own text.
        return seen_addresses(urls, store.load_transcript(
            (peek(key) if callable(peek) else None) or key, every_row=True))

    for attempt in range(_LOOKUP_ATTEMPTS):
        seen = await adapter._bounded_history_media_paths_for_session(
            session_key, read, effect="delivering this reply's pictures as their addresses")
        # A read that ran and failed is not asked again: that would only make the reply wait longer.
        if isinstance(seen, frozenset) or ran or attempt + 1 == _LOOKUP_ATTEMPTS:
            break
        await asyncio.sleep(_LOOKUP_PAUSE_SECONDS)
    return seen if isinstance(seen, frozenset) else frozenset()


async def split_pictures(adapter, text: str, session_key: Optional[str]) -> tuple[list[tuple[str, str]], str]:
    """For a reply whose text was already streamed: the pictures to attach, and the addresses of the
    others in code formatting. The stream hid every picture tag, so ``send_addresses`` has to show those."""
    images, _ = adapter.extract_images(text)
    seen = await session_seen(adapter, session_key, text) if images else frozenset()
    unseen = dict.fromkeys(_as_code(alt, url) for url, alt in images if url not in seen)
    return [image for image in images if image[0] in seen], "\n".join(unseen)


async def send_addresses(adapter, chat_id: str, addresses: str, metadata: Optional[dict[str, Any]]) -> None:
    """Send what ``split_pictures`` left as text, after the attachments: a retry must not hold them back."""
    if not addresses:
        return
    sent = await adapter._send_with_retry(chat_id, addresses, metadata=metadata)
    if not getattr(sent, "success", False):
        logger.warning("[%s] Could not send picture address(es) as text: %s", adapter.name, getattr(sent, "error", None))
