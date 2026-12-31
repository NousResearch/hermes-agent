"""What both routes to a plugin transport share, and delivery through its ``Platform.standalone_send`` under core's
standalone sender contract."""

import asyncio
import contextlib
import dataclasses
import functools
import os
import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, TypedDict

from agent.delegation_context import is_delegated_child_process_context
from gateway.config import PlatformConfig
from gateway.outbound.senders import _AUDIO_EXTS, _IMAGE_EXTS, _VIDEO_EXTS, _VOICE_EXTS
from gateway.platform_adapter import Media, Outbound, PlatformSettings, Receipt, platform_settings
from gateway.platforms._shared import DeliveryOutcome, request_never_left, send_error
from gateway.session_context import bound_session_env, get_session_env, session_context_engaged

Send = Callable[[Outbound, PlatformSettings], Awaitable[Receipt]]


class SenderFacts(TypedDict):
    origin: str | None
    origin_session_id: str | None
    delegated: bool


def sender_facts() -> SenderFacts:
    """The ``Outbound`` fields that say who is sending. Once this process binds sessions per task, its environment
    may hold another session's values, so only a process that never did (a CLI, a child) reads them there."""
    read = bound_session_env if session_context_engaged() else get_session_env
    return {"origin": read("HERMES_SESSION_PLATFORM") or None, "origin_session_id": read("HERMES_SESSION_ID") or None,
            "delegated": is_delegated_child_process_context()}


def _is_ogg_opus(path: str) -> bool:
    """Whether ``path`` is Ogg/Opus by name and by content: an ``.ogg`` may hold Vorbis, which no voice note plays."""
    if os.path.splitext(path)[1].lower() not in _VOICE_EXTS:
        return False
    try:
        with open(path, "rb") as file:
            page = file.read(27 + 255 + 8)  # the first page's header, its longest segment table, the codec's magic
    except OSError:
        return False
    return len(page) > 27 and page.startswith(b"OggS") and page.startswith(b"OpusHead", 27 + page[26])


async def send_opus(media: Media, send: Callable[[Media], Awaitable[Receipt]]) -> Receipt:
    """``send`` with a voice note converted to Ogg/Opus, or as it is when it needs no conversion or ffmpeg cannot
    do it. The copy is in the audio cache, which the gateway prunes: a transport that took the message over
    (``final=False``) still reads the file after ``send`` returns."""
    if not media.is_voice or await asyncio.to_thread(_is_ogg_opus, media.source):
        return await send(media)
    from gateway.platforms.base import get_audio_cache_dir, transcode_to_ogg_opus

    copy = str(get_audio_cache_dir() / f"voice_{uuid.uuid4().hex}.ogg")
    taken_over = False
    try:
        converted = await asyncio.to_thread(transcode_to_ogg_opus, media.source, output_path=copy)
        receipt = await send(dataclasses.replace(media, source=converted) if converted else media)
        taken_over = not receipt.final
        return receipt
    finally:
        if not taken_over:
            with contextlib.suppress(OSError):
                os.unlink(copy)


def _media(path: str, is_voice: bool, force_document: bool) -> Media:
    ext = os.path.splitext(path)[1].lower()
    kind: Literal["voice", "image", "video", "document"] = "document"
    if not force_document:
        if is_voice or ext in _AUDIO_EXTS:
            return Media("voice", path, is_voice=is_voice or ext in _VOICE_EXTS)
        kind = "image" if ext in _IMAGE_EXTS else "video" if ext in _VIDEO_EXTS else "document"
    return Media(kind, path)


class StandaloneSender:
    """A ``PlatformEntry.standalone_sender_fn``: the text first, then each file, stopping at the first failure.
    The answer says what already landed, so a caller never repeats a message the chat shows. ``final: False`` in
    it means the transport took a file over and still reads it."""

    def __init__(self, send: Send, *, opus_voice: bool = False) -> None:
        self._send = send
        self._opus_voice = opus_voice

    async def __call__(
        self, pconfig: PlatformConfig, chat_id: str, message: str, *, thread_id: str | None = None,
        media_files: Sequence[tuple[str, bool]] | None = None, force_document: bool = False,
        caption: str | None = None, notify: bool | None = None, job_id: str | None = None,
    ) -> dict[str, object]:
        payloads = [_media(path, voice, force_document) for path, voice in media_files or ()]
        texts: list[tuple[str, Media | None]] = [(message, None)] if message.strip() else []
        texts += [(caption or "" if index == 0 else "", media) for index, media in enumerate(payloads)]
        if not texts:
            return {"error": "Nothing to send"}
        settings = platform_settings(pconfig)
        sender = sender_facts()
        facts = {key: value for key, value in (("notify", notify), ("job_id", job_id)) if value is not None}
        outcome, message_id = DeliveryOutcome(), None
        taken_over: dict[str, object] = {}

        async def deliver(text: str, media: Media | None) -> Receipt:
            return await self._send(Outbound(
                str(chat_id), text, None, None if thread_id is None else str(thread_id), media, facts or None, **sender,
            ), settings)

        for text, media in texts:
            try:
                if media is not None and self._opus_voice:
                    receipt = await send_opus(media, functools.partial(deliver, text))
                else:
                    receipt = await deliver(text, media)
            except Exception as exc:  # health: allow BLE001 -- plugin code; the caller needs what landed before it
                return {**outcome.failure(send_error(f"{type(exc).__name__}: {exc}"),
                                          never_sent=request_never_left(exc)), **taken_over}
            if media is not None and not receipt.final:
                taken_over["final"] = False
            ids = [item for item in receipt.delivered_ids if item]
            # ``final=False``: the transport took the message over and delivers it itself.
            for landed in ids or ((receipt.message_id,) if receipt.success or not receipt.final else ()):
                outcome.landed(landed)
            if receipt.uncertain:
                outcome.ambiguous()
            if not receipt.success and receipt.final:
                failure = outcome.failure(send_error(receipt.error or "The message was not sent"),
                                          never_sent=receipt.never_sent)
                if receipt.permanent:
                    failure.pop("retryable", None)
                    failure["permanent"] = True  # nothing was sent, yet nobody may queue it for later either
                return {**failure, **taken_over}
            message_id = receipt.message_id or (ids[-1] if ids else message_id)  # the newest part, as ``send_result``
        media_delivered = {"media_delivered": True} if payloads else {}
        return {"success": True, "message_id": message_id, **media_delivered, **outcome.split_fields(),
                **taken_over}
