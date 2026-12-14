"""Per-chat consent and one-turn handoff for Telegram microphone notes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from agent.direct_audio import DIRECT_AUDIO_PROMPT, DirectAudioTurn
from gateway.config import Platform
from gateway.platforms.event import MessageType
from gateway.session_identity import identity_of
from hermes_constants import get_hermes_home
from utils import atomic_json_write, read_json_or_empty

_DISCLOSURE = (
    "Direct voice input sends recordings to GPT-6.3 Astra on OpenAI Codex (chatgpt.com). "
    "Audio counts toward your Codex usage limits and may use more of your allowance than text. "
    "When that route is unavailable, Hermes sends only text, not the recording or a transcript. "
    "This does not change /voice replies or speech-to-text for gateway controls."
)


@dataclass(frozen=True)
class VoiceNote:
    consent_path: Path
    message_id: str
    paths: tuple[str, ...]

    def allowed(self) -> bool:
        return _consented(self.consent_path, self.message_id)


def _consent_path(runner, source) -> Path | None:
    """Only a native, registered receiving bot and its human private peer can share a grant."""
    if (source.platform != Platform.TELEGRAM or source.chat_type not in {"dm", "private"}
            or source.is_bot or source.delivered_via_upstream_relay or source.chat_id != source.user_id
            or not source.chat_id.isascii() or not source.chat_id.isdecimal()):
        return None
    owner = runner._transport_owner(source)
    if owner is None or not (fingerprint := runner._adapter_credential_fingerprint(owner[0])):
        return None
    identity = identity_of(source)
    if identity is None and runner.config.multiplex_profiles:
        return None
    home = identity.runtime_home if identity else get_hermes_home()
    return home / "telegram_voice_input" / f"{fingerprint}-{source.chat_id}.json"


def _consented(path: Path, message_id: str) -> bool:
    after = read_json_or_empty(path).get("after")
    return (type(after) is int and message_id.isascii() and message_id.isdecimal()
            and int(message_id) > after)


async def _voice_note(runner, event, paths: tuple[str, ...] = ()) -> VoiceNote | None:
    if event.message_type != MessageType.VOICE or not event.message_id or event.internal:
        return None
    consent_path = _consent_path(runner, event.source)
    if consent_path is None:
        return None
    note = VoiceNote(consent_path, str(event.message_id), paths)
    return note if await asyncio.to_thread(note.allowed) else None


async def wants_direct_voice(runner, event) -> bool:
    """Leave control STT alone; normal queued notes should keep their recording for the next turn."""
    return await _voice_note(runner, event) is not None


async def buffer_direct_voice(runner, event, session_key: str, audio_paths: list[str]) -> bool:
    if (note := await _voice_note(runner, event, tuple(audio_paths))) is None:
        return False
    runner._session_state(session_key).persistent.native_media["direct_voice"] = note
    return True


def take_direct_voice(turn, agent) -> DirectAudioTurn | None:
    runner, ctx = turn._runner, turn._ctx
    if getattr(ctx, "inbound_message_id", None) is None:
        return None
    peek = getattr(runner, "_peek_session_state", None)
    state = peek(ctx.session_key) if callable(peek) and ctx.session_key else None
    note = state.persistent.native_media.pop("direct_voice", None) if state else None
    if not isinstance(note, VoiceNote) or note.message_id != ctx.inbound_message_id:
        return None
    adapter = runner._delivery_adapter_for(ctx.source)

    def notify(text: str) -> None:
        if adapter is not None:
            turn._schedule(adapter.send(ctx.source.chat_id, text, metadata=ctx._status_thread_metadata),
                           "Direct voice notice scheduling error")

    return DirectAudioTurn(agent, note.paths,
                           lambda: note.consent_path == _consent_path(runner, ctx.source) and note.allowed(), notify)


async def voice_input_command(runner, event) -> str:
    path = _consent_path(runner, event.source)
    if (path is None or not event.allow_gateway_control or event.internal or event.message_type != MessageType.COMMAND
            or getattr(event.raw_message, "forward_origin", None) is not None):
        return "Direct voice input is available only in a private chat with a Telegram bot."
    arg = event.get_command_args().strip().lower()
    try:
        if arg == "off":
            await asyncio.to_thread(path.unlink, missing_ok=True)
            return "Direct voice input is off for this chat. Voice notes use the configured speech-to-text again."
        if arg == "on codex" and (message_id := str(event.message_id)).isascii() and message_id.isdecimal():
            await asyncio.to_thread(atomic_json_write, path, {"after": int(message_id)}, mode=0o600)
            return f"Direct voice input is on for this chat. {_DISCLOSURE} Use /voiceinput off to revoke it."
    except OSError:
        return "Could not save the voice input preference. It was not changed."
    enabled = type((await asyncio.to_thread(read_json_or_empty, path)).get("after")) is int
    status = "on" if enabled else "off"
    return f"Direct voice input is {status} for this chat. {_DISCLOSURE} Use /voiceinput on codex to opt in or /voiceinput off to revoke it."
