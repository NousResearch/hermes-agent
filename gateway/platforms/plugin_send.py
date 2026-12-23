"""Deliver through a plugin's ``Platform.standalone_send`` under core's standalone sender contract."""

import os
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

from gateway.config import PlatformConfig
from gateway.outbound.senders import _AUDIO_EXTS, _IMAGE_EXTS, _VIDEO_EXTS, _VOICE_EXTS
from gateway.platform_adapter import Media, Outbound, PlatformSettings, Receipt, platform_settings
from gateway.platforms._shared import DeliveryOutcome, request_never_left
from gateway.session_context import get_session_env

Send = Callable[[Outbound, PlatformSettings], Awaitable[Receipt]]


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
    The answer says what already landed, so a caller never repeats a message the chat shows."""

    def __init__(self, send: Send) -> None:
        self._send = send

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
        origin = get_session_env("HERMES_SESSION_PLATFORM") or None
        facts = {key: value for key, value in (("notify", notify), ("job_id", job_id)) if value is not None}
        outcome, message_id = DeliveryOutcome(), None
        for text, media in texts:
            try:
                receipt = await self._send(Outbound(
                    str(chat_id), text, None, None if thread_id is None else str(thread_id), media,
                    facts or None, origin,
                ), settings)
            except Exception as exc:  # health: allow BLE001 -- plugin code; the caller needs what landed before it
                return outcome.failure({"error": f"{type(exc).__name__}: {exc}"}, never_sent=request_never_left(exc))
            ids = [item for item in receipt.delivered_ids if item]
            # ``final=False``: the transport took the message over and delivers it itself.
            for landed in ids or ((receipt.message_id,) if receipt.success or not receipt.final else ()):
                outcome.landed(landed)
            if receipt.uncertain:
                outcome.ambiguous()
            if not receipt.success and receipt.final:
                return outcome.failure({"error": receipt.error or "The message was not sent"},
                                       never_sent=receipt.never_sent)
            message_id = receipt.message_id or (ids[-1] if ids else message_id)  # the newest part, as ``send_result``
        media_delivered = {"media_delivered": True} if payloads else {}
        return {"success": True, "message_id": message_id, **media_delivered, **outcome.split_fields()}
