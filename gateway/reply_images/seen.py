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
import threading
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
# A photo sent as the reply, without a caption, is stored as its reference right below the quote, or as nothing.
_REPLY_QUOTE = re.compile(r'\[Replying to[^"\n]*: ".*"\](?:\n\n|\n(?=@image:)|\Z)', re.DOTALL)
# JSON escapes inside an address. JSON text within JSON text doubles the backslashes.
_ESCAPES = re.compile(r"(?:\\+u[0-9a-fA-F]{4})+|\\+/")
# Slots of their own: the attachment history check refuses at once when its two are taken.
_LOOKUPS, _LOOKUP_SECONDS, _LOOKUP_PAUSE_SECONDS = threading.BoundedSemaphore(2), 5.0, 0.05
# What is shown of a label and an address, so that a code span fits the shortest message part (Discord's 2,000).
_ALT_SHOWN, _ADDRESS_SHOWN = 200, 1500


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


def _decoded(text: str) -> str:
    """``text`` with its JSON escapes read as the characters they stand for: ``\\u0026`` is ``&``. By pattern, not
    by parsing: a tool's JSON may stand inside other text (``_maybe_wrap_untrusted``)."""
    def character(match: re.Match[str]) -> str:
        codes = re.findall(r"u([0-9a-fA-F]{4})", match.group())
        return bytes.fromhex("".join(codes)).decode("utf-16-be", "replace") if codes else "/"
    return _ESCAPES.sub(character, text) if "\\" in text else text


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
            text = "\n".join((text, _decoded(text)))
            found = [url for url in undecided if url in text]
        elif role in ("user", "tool", "function"):
            text = _REPLY_QUOTE.sub("", text) if role == "user" else _decoded(text)
            found = [url for url, whole in undecided.items() if url in text and whole.search(text)]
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
    """The address as inline code, after its label. No backquote may be left in ``alt`` or ``url`` to pair with
    the code span's own, a message part must hold the whole span, and a label must not be an address itself
    (models write ``![url](url)``), or an address stands outside code."""
    url = url.replace("`", "%60")
    alt = " ".join(alt.replace("`", "").split())[:_ALT_SHOWN]
    code = f"`{url if len(url) <= _ADDRESS_SHOWN else url[:_ADDRESS_SHOWN] + '…'}`"
    return f"{alt}: {code}" if alt and "://" not in alt else code


def sort_pictures(adapter, text: str, seen: Collection[str]) -> tuple[list[tuple[str, str]], str, str]:
    """What ``extract_images`` returns for the pictures that may be fetched (address in ``seen``) and the text
    without any picture tag, then the other addresses in code formatting. Those go out as a message of their
    own (``send_addresses``): next to the reply's text, a backquote in it could pair with theirs."""
    taken: dict[str, None] = {}

    def cut(match: re.Match[str], url_group: int) -> str:
        url = match.group(url_group)
        if url not in unseen:
            return match.group(0)
        # A tag inside another tag's alt text: only the inner one is cut, the outer one is judged next.
        outer, nested, alt = (match.group(1) if url_group == 2 else "").rpartition("![")
        taken[_as_code(alt, url)] = None
        return nested + outer

    while unseen := {url for url, _ in adapter.extract_images(text)[0] if url not in seen}:
        for pattern, url_group in _TAGS:
            text = pattern.sub(lambda match, group=url_group: cut(match, group), text)
    if taken:
        text = re.sub(r"\n{3,}", "\n\n", text).strip()  # as extract_images leaves it
    return *adapter.extract_images(text), "\n\n".join(taken)


async def session_seen(adapter, session_key: Optional[str], reply: str) -> frozenset[str]:
    """The picture addresses of ``reply`` that the session behind ``session_key`` has seen. None
    of them when its transcript cannot be read in time: the pictures then arrive as addresses."""
    urls, store = tag_addresses(reply), getattr(adapter, "_session_store", None)
    if not (urls and store and session_key):
        return frozenset()

    def read(key: str) -> frozenset[str]:
        peek = getattr(store, "peek_session_id", None)  # transcripts are keyed by session id
        # Every row: what the model wrote before a compaction, /undo or /retry is still its own text.
        return seen_addresses(urls, store.load_transcript(
            (peek(key) if callable(peek) else None) or key, every_row=True))

    seen = None
    try:
        async with asyncio.timeout(_LOOKUP_SECONDS):
            while not _LOOKUPS.acquire(blocking=False):
                await asyncio.sleep(_LOOKUP_PAUSE_SECONDS)
            seen = await adapter._bounded_history_media_paths_for_session(
                session_key, read, admitted=_LOOKUPS, effect="delivering this reply's pictures as their addresses")
    except TimeoutError:
        logger.warning("[%s] Timed out checking the pictures of a reply for %s; delivering them as their addresses",
                       adapter.name, session_key)
    return seen if isinstance(seen, frozenset) else frozenset()


async def split_pictures(adapter, text: str, session_key: Optional[str]) -> tuple[list[tuple[str, str]], str]:
    """For a reply whose text was already streamed: the pictures to attach, and the addresses of the
    others in code formatting. The stream hid every picture tag, so ``send_addresses`` has to show those."""
    images, _, addresses = sort_pictures(adapter, text, await session_seen(adapter, session_key, text))
    return images, addresses


async def send_addresses(adapter, event, session_key: Optional[str], addresses: str,
                         metadata: Optional[dict[str, Any]]) -> Any:
    """Send the addresses ``sort_pictures`` took out, after the attachments: a retry must not hold them back.
    They are text of the final reply, so a refused send stays owed in the delivery ledger like the rest of it."""
    if not addresses:
        return None
    if session_key and callable(getattr(adapter, "send_final_ledgered", None)):
        sent, _ = await adapter.send_final_ledgered(event, session_key, addresses, metadata or {}, reply_to=None)
    else:
        sent = await adapter._send_with_retry(event.source.chat_id, addresses, metadata=metadata)
    if not getattr(sent, "success", False):
        logger.warning("[%s] Could not send picture address(es) as text: %s", adapter.name, getattr(sent, "error", None))
    return sent
