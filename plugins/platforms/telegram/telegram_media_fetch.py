"""Inbound Telegram file fetch with a bounded retry, and replied-to media attachment.

``get_file()`` + ``download_as_bytearray()`` is a pure read: replaying it can never post anything,
so unlike the SEND paths (``telegram_send_errors``) a timeout is safe to retry. A stalled getFile
socket answers in milliseconds on the next attempt (#150861), so one dropped read must not cost the
user the attachment. ``BadRequest`` (a bad file_id, a too-big file) is a permanent answer and PTB
makes it a ``NetworkError`` subclass, so it is excluded explicitly.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import re
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlsplit

from gateway.platforms import base as media_cache

logger = logging.getLogger("plugins.platforms.telegram.adapter")

# Bytes of a host file that classify it and pass the image check before the whole file is copied.
HOST_FILE_HEAD_BYTES = 64 * 1024

# What the media cache files as audio when Telegram names no MIME type.
AUDIO_EXTS = (".ogg", ".opus", ".mp3", ".m2a", ".wav", ".m4a", ".flac")

# getFile's cap on Telegram's own Bot API server.
PUBLIC_GETFILE_LIMIT = 20 * 1024 * 1024

# Backoff (seconds) before each further attempt of one inbound file fetch.
FETCH_RETRY_DELAYS = (2.0, 5.0)

# Private event attributes, never ``event.metadata``: native admission refuses any metadata key
# outside its allowlist, which dropped every Telegram reply carrying them (as ITEM_NOTES_ATTR).
# TYPED_ATTR: a replying chunk's text before any replied-to note. VOICE_TYPED_ATTR: set when the
# turn types a reply to a person's voice note; that typed text, not the speech, answers a clarify.
TYPED_ATTR = "_telegram_typed_text"
VOICE_TYPED_ATTR = "_telegram_replied_voice_typed_text"


class MediaOverCapError(ValueError):
    """An image, video or audio over ``gateway.max_inbound_media_bytes``: sending it again cannot help."""

    def __init__(self, reason: str, size: int, max_bytes: int) -> None:
        super().__init__(reason)
        self.size, self.max_bytes = size, max_bytes

    def note(self, label: str) -> str:
        """What the agent is told instead of the file."""
        return size_refusal(label, self.size, self.max_bytes) or str(self)


@dataclass(frozen=True)
class HostFile:
    """An attachment a ``--local`` Bot API server stored on this machine, not read yet. ``refetch()`` asks
    the server for it again: the file can have moved, or be reachable only over HTTP by then. ``delays``:
    the retries the lookup left, which the copy and ``refetch`` go on using up."""
    path: Path
    delays: list[float]
    refetch: Callable[[], Awaitable[tuple[Any, bytes | HostFile]]]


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


def local_host_file(file_path: Any, root: str | None) -> Path | None:
    """The host copy of a ``--local`` Bot API file: under ``root`` (``local_bot_api_path``), else
    ``file_path`` itself when it is an absolute path to a file here, the same file python-telegram-bot's
    ``File.download_*`` would read directly. Blocking: call it via ``to_thread``."""
    if root and (found := local_bot_api_path(file_path, root)):
        return found
    path = Path(str(file_path or ""))
    return path if path.is_absolute() and path.is_file() else None


def _check_cap(size: int, kind: str) -> None:
    max_bytes = media_cache.get_inbound_media_max_bytes()
    try:
        media_cache.validate_inbound_media_size(size, media_type=kind, max_bytes=max_bytes)
    except ValueError as exc:
        raise MediaOverCapError(str(exc), size, max_bytes) from exc


def check_declared_size(file_size: Any, *, filename: str = "", mime_type: str = "", default_kind: str | None = None) -> None:
    """Raise ``MediaOverCapError`` for an image, video or audio over ``gateway.max_inbound_media_bytes``,
    from the size Telegram declares, so such a file is not fetched first. A document has no cap there.
    The cache helpers still check the real size."""
    ext = Path(filename).suffix.lower()
    for kind, exts in (("image", media_cache.SUPPORTED_IMAGE_DOCUMENT_TYPES), ("video", media_cache.SUPPORTED_VIDEO_TYPES),
                       ("audio", AUDIO_EXTS)):
        if default_kind == kind or mime_type.lower().startswith(f"{kind}/") or ext in exts:
            _check_cap(file_size if isinstance(file_size, int) else 0, kind)
            return


def size_refusal(label: str, size: int, max_bytes: int) -> str | None:
    """The agent's note for an attachment that must not be fetched, or ``None``. Telegram's own
    server hands out at most 20 MB, so an undeclared size is only refused when a custom server raised
    ``max_bytes`` above that, as documents are."""
    limit_mb = max(1, max_bytes // (1024 * 1024))
    if size > max_bytes:
        return (f"[Telegram {label} skipped: file size {size / (1024 * 1024):.1f} MB exceeds the {limit_mb} MB limit. "
                "Ask the user to send a smaller file.]")
    if size <= 0 and max_bytes > PUBLIC_GETFILE_LIMIT:
        return f"[Telegram {label} skipped: its size could not be verified. Maximum: {limit_mb} MB.]"
    return None


async def _fetch(
        source: Any, what: str, local_root: str | None, *, as_path: bool,
        delays: list[float] | None = None) -> tuple[Any, bytes | HostFile]:
    """``get_file()`` and the download retry as one unit: a half-read download is not resumable.
    ``delays``: the retries left, used up in place (default ``FETCH_RETRY_DELAYS``)."""
    from plugins.platforms.telegram.adapter import _redact_telegram_error_text
    delays = list(FETCH_RETRY_DELAYS) if delays is None else delays
    while True:
        reading_mount = False
        try:
            file_obj = await source.get_file()
            file_path = getattr(file_obj, "file_path", None)
            reading_mount = True
            if as_path:
                if host_path := await asyncio.to_thread(local_host_file, file_path, local_root):
                    return file_obj, HostFile(host_path, delays, partial(
                        _fetch, source, what, local_root, as_path=True, delays=delays))
            elif local_root and (host_path := await asyncio.to_thread(local_bot_api_path, file_path, local_root)):
                return file_obj, await asyncio.to_thread(host_path.read_bytes)
            reading_mount = False
            return file_obj, bytes(await file_obj.download_as_bytearray())
        except Exception as exc:
            if not delays or not is_retryable_fetch_error(exc):
                raise
            attempt = len(FETCH_RETRY_DELAYS) + 1 - len(delays)
            delay = delays.pop(0)
            # Filesystem errors can include the full mounted path, including the bot-token directory.
            detail = type(exc).__name__ if reading_mount else _redact_telegram_error_text(exc)
            logger.warning("[Telegram] %s: fetch failed on attempt %d/%d (%s), retrying in %ss",
                           what, attempt, len(FETCH_RETRY_DELAYS) + 1, detail, delay)
            await asyncio.sleep(delay)


async def fetch_telegram_file(source: Any, what: str, local_root: str | None = None) -> tuple[Any, bytes]:
    """``(file_obj, bytes)`` for one attachment. ``local_root`` (``extra.local_bot_api_root``): where a
    ``--local`` server's storage is mounted on this host (``local_bot_api_path``)."""
    file_obj, data = await _fetch(source, what, local_root, as_path=False)
    return file_obj, cast(bytes, data)  # as_path=False never returns a HostFile


async def fetch_telegram_attachment(source: Any, what: str, local_root: str | None = None) -> tuple[Any, bytes | HostFile]:
    """``fetch_telegram_file``, except that a host copy of a ``--local`` Bot API file (``local_host_file``)
    comes back as an unread ``HostFile``, for ``cache_fetched`` to copy: a file of up to 2 GiB is never
    held in memory."""
    return await _fetch(source, what, local_root, as_path=True)


def cache_host_file(path: Path, *, filename: str = "", mime_type: str = "", default_kind: str | None = None):
    """``cache_media_bytes`` for a file already on this machine's disk. The kind, the cache name and the
    image check come from its first bytes; then the whole file is copied over that entry, never read
    into memory. ``gateway.max_inbound_media_bytes`` applies to image, video and audio by the file's
    size, before the copy; documents have no cap, as on the bytes path. Blocking: call it via ``to_thread``."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(HOST_FILE_HEAD_BYTES)
    cached = media_cache.cache_media_bytes(head, filename=filename, mime_type=mime_type, default_kind=default_kind)
    if cached is None:
        return None
    try:
        if cached.kind != "document":
            _check_cap(size, cached.kind)
        shutil.copyfile(path, cached.path)  # keeps the 0600 mode the cached entry was created with
    except BaseException as exc:
        Path(cached.path).unlink(missing_ok=True)
        if cached.kind == "image" and isinstance(exc, ValueError):
            return None  # as cache_media_bytes does for an image that fails validation
        raise
    logger.info("[Telegram] Copied inbound %s from the local Bot API disk (%d bytes)", cached.kind, size)
    return cached


async def cache_fetched(data: bytes | HostFile, *, filename: str = "", mime_type: str = "", default_kind: str | None = None):
    """``cache_media_bytes_async`` for what ``fetch_telegram_attachment`` gave: a host file is copied. A copy
    that fails is retried as a failed download is, from ``get_file()`` on; a full disk is not."""
    while isinstance(data, HostFile):
        try:
            return await asyncio.to_thread(
                cache_host_file, data.path, filename=filename, mime_type=mime_type, default_kind=default_kind)
        except OSError as exc:
            # Never the error itself: it can hold the full path, with the bot-token directory, and callers log it.
            if not data.delays or exc.errno in (errno.ENOSPC, errno.EDQUOT):
                raise OSError(exc.errno, exc.strerror) from None  # the errno picks the same subclass
            delay = data.delays.pop(0)
            logger.warning("[Telegram] copy from the local Bot API disk failed (%s), retrying in %ss", type(exc).__name__, delay)
        # Outside the handler, so that a failure here does not carry the copy error (and its path) into the log.
        await asyncio.sleep(delay)
        _, data = await data.refetch()
    return await media_cache.cache_media_bytes_async(data, filename=filename, mime_type=mime_type, default_kind=default_kind)


async def cache_fetched_av(data: bytes | HostFile, kind: str, ext: str, mime: str, cache_bytes) -> tuple[str, str]:
    """``(cached path, mime)`` of a video or audio from ``fetch_telegram_attachment``. Bytes go through
    ``cache_bytes`` (the adapter's ``cache_video_from_bytes_async`` or ``cache_audio_from_bytes_async``)."""
    if not isinstance(data, HostFile):
        return await cache_bytes(data, ext=ext), mime
    cached = await cache_fetched(data, filename=f"{kind}{ext}", mime_type=mime,
                                 default_kind="video" if kind == "video" else "audio")
    if cached is None:
        raise ValueError(f"Refusing to cache {kind} {data.path.name}: it is not a {kind} file")
    return cached.path, cached.media_type


async def read_small_file(path: str, limit: int) -> bytes | None:
    """The bytes of ``path`` when it holds at most ``limit`` bytes, else ``None``; off the event loop."""
    def read() -> bytes | None:
        with open(path, "rb") as handle:
            data = handle.read(limit + 1)
        return data if len(data) <= limit else None
    return await asyncio.to_thread(read)


async def cache_replied_media(adapter: Any, msg: Any, event: Any) -> None:
    """Attach the media of the message this turn replies to. An attachment that cannot be cached
    leaves a note (as the observed-media path does), so the agent never answers from the caption
    alone. A person's replied voice note keeps the reply's own type: retyped AUDIO it skipped STT."""
    reply_msg = getattr(msg, "reply_to_message", None)
    if reply_msg is None:
        return
    # The typed text before any replied-to note: a chunk merged beside a voice-note reply keeps
    # only this, so another reply's attachment note never joins the clarify answer.
    event.__dict__.setdefault(TYPED_ATTR, (event.text or "").strip())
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
        return
    if status == "oversized":
        limit_mb = getattr(adapter, "_max_doc_bytes", 20 * 1024 * 1024) // (1024 * 1024)
        note = f"[Replied-to Telegram attachment too large or unverifiable, not cached. Maximum: {limit_mb} MB.]"
        logger.info("[Telegram] Replied-to attachment skipped (size=%s)", cached)
    elif status == "failed":
        note = "[Replied-to Telegram attachment could not be downloaded, not cached.]"
    elif status == "unreadable":
        note = "[Replied-to Telegram attachment could not be read, not cached.]"
        logger.info("[Telegram] Replied-to attachment unreadable, not cached")
    else:
        return
    event.text = adapter._append_observed_note(event.text, note)


def _typed_text(event: Any) -> str:
    for attr in (VOICE_TYPED_ATTR, TYPED_ATTR):  # "" is a recorded value: a reply with no typed text
        if (typed := getattr(event, attr, None)) is not None:
            return typed
    return (event.text or "").strip()


def merged_typed_text(existing: Any, event: Any) -> tuple[str, bool] | None:
    """For text chunk *event* about to merge into the pending batch *existing* (read BEFORE the merge
    appends its text): the batch's typed text afterwards, every chunk's in order without replied-to
    notes, and whether any chunk typed a reply to a voice note. ``None``: nothing to record."""
    if existing is None or not (event.text or "").strip():
        return None
    voice = replied_voice_typed_text(existing) is not None or replied_voice_typed_text(event) is not None
    return "\n".join(p for p in (_typed_text(existing), _typed_text(event)) if p), voice


def record_typed_text(existing: Any, merged: tuple[str, bool]) -> None:
    typed, voice = merged
    existing.__dict__[TYPED_ATTR] = typed
    if voice:
        setattr(existing, VOICE_TYPED_ATTR, typed)
