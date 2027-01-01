"""Inbound Telegram file fetch with a bounded retry, and replied-to media attachment.

``get_file()`` + ``download_as_bytearray()`` is a pure read: replaying it can never post anything,
so unlike the SEND paths (``telegram_send_errors``) a timeout is safe to retry. A stalled getFile
socket answers in milliseconds on the next attempt (#150861), so one dropped read must not cost the
user the attachment. ``BadRequest`` (a bad file_id, a too-big file) is a permanent answer and PTB
makes it a ``NetworkError`` subclass, so it is excluded explicitly.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from gateway.platforms.base import CachedMedia
from plugins.platforms.telegram.telegram_media_group import caption_text, lookup_album_members

logger = logging.getLogger("plugins.platforms.telegram.adapter")

# Backoff (seconds) before each further attempt of one inbound file fetch.
FETCH_RETRY_DELAYS = (2.0, 5.0)

# Private event attributes, never ``event.metadata``: native admission refuses any metadata key
# outside its allowlist, which dropped every Telegram reply carrying them (as ITEM_NOTES_ATTR).
# TYPED_ATTR (``MessageEvent.typed_text``): a replying chunk's text before any replied-to note. VOICE_TYPED_ATTR: set when the
# turn types a reply to a person's voice note; that typed text, not the speech, answers a clarify.
TYPED_ATTR = "typed_text"
VOICE_TYPED_ATTR = "_telegram_replied_voice_typed_text"


def replied_voice_typed_text(event: Any) -> str | None:
    """The typed clarify answer the adapter recorded for *event*, or ``None``."""
    return getattr(event, VOICE_TYPED_ATTR, None)


# A bot token as a path segment: a ``--local`` telegram-bot-api stores every file under
# ``<server dir>/<token>/<kind>/file_N.ext`` and returns that absolute path from getFile.
_TOKEN_SEGMENT = re.compile(r"^\d+:[A-Za-z0-9_-]+$")


def local_root(adapter: Any) -> str | None:
    """``extra.local_bot_api_root``: the host directory a ``--local`` server's storage is mounted at."""
    extra = getattr(getattr(adapter, "config", None), "extra", None) or {}
    return str(extra.get("local_bot_api_root") or "").strip() or None


def local_bot_api_path(file_path: Any, root: str) -> Path | None:
    """The host copy of a ``--local`` Bot API file under ``root`` (``extra.local_bot_api_root``),
    or ``None``. The server reports its OWN path (``/var/lib/telegram-bot-api/<token>/videos/x``,
    or that path behind ``base_file_url`` once PTB found it unreadable here); the part after the
    token segment is looked up as ``root/<token>/<rest>`` then ``root/<rest>``. Two stats, no
    directory walk; ``..`` never escapes ``root``. Blocking: call it via ``to_thread``."""
    raw = unquote(urlsplit(str(file_path or "")).path)
    parts = [p for p in raw.replace("\\", "/").split("/") if p]
    # ``bot<token>`` (the URL prefix) never matches: the pattern starts with the numeric bot id.
    token_at = next((i for i, p in enumerate(parts) if _TOKEN_SEGMENT.match(p)), None)
    if token_at is None or token_at == len(parts) - 1 or ".." in parts:
        return None
    base = Path(root).expanduser()
    rest = parts[token_at + 1:]
    for candidate in (base.joinpath(parts[token_at], *rest), base.joinpath(*rest)):
        if candidate.is_file():
            return candidate
    return None


def is_retryable_fetch_error(exc: Exception) -> bool:
    """A transport failure (PTB ``NetworkError``/``TimedOut`` or a bare httpx/OS error) other than a
    Bot API refusal or a pool timeout (the local pool is exhausted; an immediate replay stalls too)."""
    from plugins.platforms.telegram.adapter import TelegramAdapter as tg
    if tg._is_bad_request_error(exc) or tg._looks_like_auth_error(exc) or tg._looks_like_pool_timeout(exc):
        return False
    return tg._looks_like_network_error(exc) or type(exc).__name__ in {
        "ReadTimeout", "ReadError", "ConnectTimeout", "ConnectError", "RemoteProtocolError"}


async def fetch_telegram_file(source: Any, what: str, local_root: str | None = None) -> tuple[Any, bytes]:
    """``(file_obj, bytes)`` for one attachment. ``get_file()`` and the download retry as one unit:
    a half-read download is not resumable. ``local_root`` (``extra.local_bot_api_root``): where a
    ``--local`` server's storage is mounted on this host (``local_bot_api_path``)."""
    from plugins.platforms.telegram.adapter import _redact_telegram_error_text
    delays = list(FETCH_RETRY_DELAYS)
    attempt = 0
    while True:
        attempt += 1
        reading_mount = False
        try:
            file_obj = await source.get_file()
            if local_root:
                reading_mount = True
                host_path = await asyncio.to_thread(local_bot_api_path, getattr(file_obj, "file_path", None), local_root)
                if host_path:
                    return file_obj, await asyncio.to_thread(host_path.read_bytes)
                reading_mount = False
            return file_obj, bytes(await file_obj.download_as_bytearray())
        except Exception as exc:
            if not delays or not is_retryable_fetch_error(exc):
                raise
            delay = delays.pop(0)
            # Filesystem errors can include the full mounted path, including the bot-token directory.
            detail = type(exc).__name__ if reading_mount else _redact_telegram_error_text(exc)
            logger.warning("[Telegram] %s: fetch failed on attempt %d/%d (%s), retrying in %ss",
                           what, attempt, len(FETCH_RETRY_DELAYS) + 1, detail, delay)
            await asyncio.sleep(delay)


_REPLIED_MEDIA_ERROR_NOTES = {
    "failed": "[Replied-to Telegram attachment could not be downloaded, not cached.]",
    "unreadable": "[Replied-to Telegram attachment could not be read, not cached.]",
}


def _replied_media_error_note(adapter: Any, status: str, cached: Any = None, *, log: bool = False) -> str | None:
    if status == "oversized":
        limit_mb = getattr(adapter, "_max_doc_bytes", 20 * 1024 * 1024) // (1024 * 1024)
        if log:
            logger.info("[Telegram] Replied-to attachment skipped (size=%s)", cached)
        return f"[Replied-to Telegram attachment too large or unverifiable, not cached. Maximum: {limit_mb} MB.]"
    note = _REPLIED_MEDIA_ERROR_NOTES.get(status)
    if note and log and status == "unreadable":
        logger.info("[Telegram] Replied-to attachment unreadable, not cached")
    return note


def _attach_quoted_media(adapter: Any, event: Any, cached: CachedMedia, seen_paths: set[str]) -> None:
    if cached.path in seen_paths:
        return
    seen_paths.add(cached.path)
    note = f"[Replied-to {cached.kind} '{cached.display_name}' saved at: {cached.path}]"
    adapter._attach_cached(event, cached, note, "[Telegram] Cached replied-to %s at %s", retype=True)
    event.media_origin[cached.path] = "quoted"


async def _attach_album_reply_members(adapter: Any, reply_msg: Any, members: list[Any], event: Any) -> None:
    """Attach every member of a remembered Telegram album in original order."""
    reply_msg_id = str(getattr(reply_msg, "message_id", "") or "")
    ordered: list[tuple[str, Any]] = [(m.message_id, m) for m in members]
    if reply_msg_id and reply_msg_id not in {m.message_id for m in members}:
        if reply_msg_id.isdigit():
            insert_at = next(
                (i for i, (mid, _) in enumerate(ordered) if mid.isdigit() and int(mid) > int(reply_msg_id)),
                len(ordered),
            )
            ordered.insert(insert_at, (reply_msg_id, None))
        else:
            ordered.append((reply_msg_id, None))
    seen_paths: set[str] = set()
    for msg_id, member in ordered:
        if member is not None and member.path and await asyncio.to_thread(os.path.isfile, member.path):
            cached = CachedMedia(member.path, member.media_type, member.kind, member.display_name)
            _attach_quoted_media(adapter, event, cached, seen_paths)
            continue
        source_msg = reply_msg if (member is None or (reply_msg_id and msg_id == reply_msg_id)) else member.raw_message
        if source_msg is None:
            event.text = adapter._append_observed_note(
                event.text,
                f"[Replied-to Telegram album item '{member.display_name}' is no longer cached and could not be re-downloaded.]",
            )
            continue
        status, cached = await adapter._download_observed_media(source_msg, "replied-to media")
        if status == "ok":
            _attach_quoted_media(adapter, event, cached, seen_paths)
        elif note := _replied_media_error_note(adapter, status, cached):
            event.text = adapter._append_observed_note(event.text, note)


async def cache_replied_media(adapter: Any, msg: Any, event: Any) -> None:
    """Attach the media of the message this turn replies to. An attachment that cannot be cached
    leaves a note (as the observed-media path does), so the agent never answers from the caption
    alone. A person's replied voice note keeps the reply's own type: retyped AUDIO it skipped STT."""
    reply_msg = getattr(msg, "reply_to_message", None)
    if reply_msg is None:
        return
    # The typed text before any replied-to note: a chunk merged beside a voice-note reply keeps
    # only this, so another reply's attachment note never joins the clarify answer.
    if event.typed_text is None:
        event.typed_text = (event.text or "").strip()
    reply_chat_id = (
        getattr(getattr(reply_msg, "chat", None), "id", None)
        or getattr(getattr(msg, "chat", None), "id", None)
        or getattr(getattr(event, "source", None), "chat_id", None)
    )
    reply_msg_id = str(getattr(reply_msg, "message_id", "") or "")
    album_members = lookup_album_members(
        adapter,
        reply_chat_id,
        getattr(reply_msg, "message_id", None),
        getattr(reply_msg, "media_group_id", None),
    )
    if len(album_members) > 1 or (
        len(album_members) == 1 and reply_msg_id and album_members[0].message_id != reply_msg_id
    ):
        await _attach_album_reply_members(adapter, reply_msg, album_members, event)
        return
    status, cached = await adapter._download_observed_media(reply_msg, "replied-to media")
    if status == "ok":
        spoken = getattr(reply_msg, "voice", None) is not None and not getattr(
            getattr(reply_msg, "from_user", None), "is_bot", False)
        # Keep the attachment identity until the receiving profile rehomes the event.
        note = f"[Replied-to {cached.kind} '{cached.display_name}' saved at: {cached.path}]"
        if spoken:
            # The typed reply, not the replied-to speech or this note, answers a pending clarify.
            setattr(event, VOICE_TYPED_ATTR, getattr(event, TYPED_ATTR))
            note += " [Any transcript quoted above is that replied-to voice note, not this message.]"
        adapter._attach_cached(event, cached, note, "[Telegram] Cached replied-to %s at %s", retype=not spoken)
        event.media_origin[cached.path] = "quoted"
        return
    if note := _replied_media_error_note(adapter, status, cached, log=True):
        event.text = adapter._append_observed_note(event.text, note)


def sender_text(event: Any) -> str:
    """What the sender typed in *event*, without inlined file text or a replied-to file's note."""
    for attr in (VOICE_TYPED_ATTR, TYPED_ATTR):  # "" is a recorded value: a reply with no typed text
        if (typed := getattr(event, attr, None)) is not None:
            return typed
    return caption_text(event).strip()


def merged_typed_text(existing: Any, event: Any) -> tuple[str, bool] | None:
    """For text chunk *event* about to merge into the pending batch *existing* (read BEFORE the merge
    appends its text): the batch's typed text afterwards, every chunk's in order without replied-to
    notes, and whether any chunk typed a reply to a voice note. ``None``: nothing to record."""
    if existing is None or not (event.text or "").strip():
        return None
    voice = replied_voice_typed_text(existing) is not None or replied_voice_typed_text(event) is not None
    return "\n".join(p for p in (sender_text(existing), sender_text(event)) if p), voice


def record_typed_text(existing: Any, merged: tuple[str, bool]) -> None:
    typed, voice = merged
    existing.__dict__[TYPED_ATTR] = typed
    if voice:
        setattr(existing, VOICE_TYPED_ATTR, typed)
