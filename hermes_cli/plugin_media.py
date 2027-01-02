"""Profile-owned speech and generated media for plugin consumers."""

import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Concatenate, Literal, ParamSpec, TypeVar

from agent.secret_scope import current_secret_scope, current_secret_scope_home
from gateway.platform_adapter import Attachment
from hermes_constants import get_hermes_home, get_hermes_home_override, hermes_home_key
from tools.context import is_interrupted, require_host_feature

_P = ParamSpec("_P")
_Result = TypeVar("_Result")


@dataclass(frozen=True, slots=True)
class SpeechSettings:
    """The profile's effective speech choices, without credentials."""

    transcription_enabled: bool
    transcription_provider: str
    language: str | None
    synthesis_provider: str
    voice: str | None
    wake_phrase: str
    wake_surfaces: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Transcript:
    """Transcribed text and the provider that produced it. `language` is the language spoken, as a code such as
    `en`, and `language_probability` (0 to 1) how sure the provider was when it detected it. Either is `None`
    when not reported; `MediaService.transcribe` lists who reports what."""

    text: str
    provider: str
    language: str | None = field(default=None, kw_only=True)
    language_probability: float | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class SpeechAudio:
    """Synthesized audio files. A long reply can produce several."""

    paths: tuple[str, ...]
    provider: str
    voice_compatible: bool


@dataclass(frozen=True, slots=True)
class NativeImage:
    """An inline image for the model, with a text summary as fallback."""

    text: str
    data_url: str
    summary: str


def _in_owner_profile(
    method: "Callable[Concatenate[PluginMedia, _P], _Result]",
) -> "Callable[Concatenate[PluginMedia, _P], _Result]":
    @wraps(method)
    def run(self: "PluginMedia", *args: _P.args, **kwargs: _P.kwargs) -> _Result:
        with self._owner_scope():
            return method(self, *args, **kwargs)

    return run


class PluginMedia:
    """Use the same routes and profile policy as the native media tools."""

    def __init__(self, home: Path) -> None:
        self._home, self._owner = home, hermes_home_key(home)

    @contextmanager
    def _owner_scope(self) -> Iterator[None]:
        """Run as the owning profile. Refused inside another profile's; a plugin's own thread carries none."""
        from hermes_cli.plugin_sdk.policy import owner_profile_scope

        require_host_feature("media_processing", "Plugin media")
        bound, current = current_secret_scope_home(), hermes_home_key() == self._owner
        unbound = get_hermes_home_override() is None and current_secret_scope() is None
        if not (current or unbound) or (bound is not None and hermes_home_key(bound) != self._owner):
            raise PermissionError("Media belongs to another profile")
        with owner_profile_scope(get_hermes_home() if current else self._home):
            yield

    @_in_owner_profile
    def settings(self) -> SpeechSettings:
        """Read effective speech choices without activating a listener or exposing provider credentials."""
        from speech.transcription import transcriber
        from speech.wake_word import listener
        from tools import tts_tool

        stt = transcriber._load_stt_config()
        name = transcriber._get_provider(stt)
        tts = tts_tool._load_tts_config()
        wake = listener.load_wake_word_config()
        provider = tts_tool._get_provider(tts)
        return SpeechSettings(
            transcriber.is_stt_enabled(stt), name, transcriber._resolve_stt_language(name, stt),
            provider, _configured_voice(provider, tts), listener.wake_phrase(wake),
            tuple(s for s in ("cli", "tui", "gui") if listener.wake_surface_enabled(s, wake)),
        )

    @_in_owner_profile
    def transcribe(self, path: str, *, model: str | None = None) -> Transcript:
        """Transcribe through the profile's selected provider and existing file and upload checks."""
        from speech.transcription.transcriber import transcribe_audio

        return _transcript(transcribe_audio(path, model=model, source="plugin"))

    @_in_owner_profile
    def transcribe_local(self, path: str, *, model: str | None = None) -> Transcript:
        """Use an installed local recognizer only. Never install one or upload the recording."""
        require_host_feature("transcription", "Transcription")
        from agent.file_safety import raise_if_read_blocked
        from speech.transcription.transcriber import is_stt_enabled, transcribe_audio_local_fallback

        if not is_stt_enabled():
            raise PermissionError("Transcription is disabled")
        raise_if_read_blocked(path)
        return _transcript(transcribe_audio_local_fallback(path, model))

    @_in_owner_profile
    def synthesize(self, text: str, *, previous_text: str | None = None) -> SpeechAudio:
        """Speak through the configured backend. Keep every file when the host splits a long reply."""
        from tools.tts_tool import text_to_speech_tool

        reply = json.loads(text_to_speech_tool(text, previous_text=_spoken_before(previous_text)))
        paths = reply.get("file_paths")
        provider = reply.get("provider")
        if not reply.get("success") or not isinstance(provider, str) or not isinstance(paths, list) or not paths:
            raise _failure(reply, "Speech synthesis failed")
        if not all(isinstance(p, str) and p for p in paths):
            raise ValueError("Invalid speech output")
        return SpeechAudio(tuple(paths), provider, reply.get("voice_compatible") is True)

    @_in_owner_profile
    def stream_pcm(
        self, text: str, receive: Callable[[bytes, int], bool], *, previous_text: str | None = None,
    ) -> bool:
        """Deliver mono signed PCM16 and its sample rate. False means no audio was delivered.

        Return False from the synchronous receiver to stop after that chunk.
        """
        from hermes_cli.plugin_host_wire import is_async_callable
        from speech.synthesis.streaming import resolve_streaming_provider
        from speech.synthesis.text_normalize import prepare_spoken_text
        from tools.tts_tool import _load_tts_config

        if not callable(receive) or is_async_callable(receive):
            raise TypeError("Expected a synchronous receiver")
        spoken = prepare_spoken_text(text, max_chars=None)
        if not spoken or is_interrupted():
            return False
        provider = resolve_streaming_provider(_load_tts_config())
        if provider is None:
            return False
        provider.previous_text = _spoken_before(previous_text)
        delivered = False
        for chunk in provider.stream(spoken):
            if is_interrupted():
                break
            if not chunk:
                continue
            if not isinstance(chunk, bytes) or provider.sample_rate <= 0:
                raise ValueError("Invalid speech stream")
            delivered = True
            if receive(chunk, provider.sample_rate) is not True:
                break
        return delivered

    @_in_owner_profile
    def cache(self, kind: Literal["image", "video"], url: str) -> str:
        """Cache an expiring provider URL with the native redirect and size limits."""
        from agent.image_gen_provider import save_url_image
        from agent.video_gen_provider import save_url_video

        if kind == "image":
            return str(save_url_image(url))
        if kind == "video":
            return str(save_url_video(url, require_video_content_type=True))
        raise ValueError("Expected image or video")

    @_in_owner_profile
    def save_inbound(
        self, data: bytes, *, filename: str = "", mime_type: str = "",
        kind: Literal["image", "video", "audio", "document"] | None = None,
    ) -> Attachment:
        """Store a received file in the profile's media cache, classified like the built-in
        platforms' uploads. ``kind`` decides only when the name and type are ambiguous."""
        from gateway.platforms.base import cache_media_bytes

        cached = cache_media_bytes(data, filename=filename, mime_type=mime_type, default_kind=kind)
        if cached is None:
            raise ValueError("The image could not be read")
        return Attachment(cached.path, cached.media_type)

    @_in_owner_profile
    def max_inbound_bytes(self) -> int:
        """``gateway.max_inbound_media_bytes``, 0 when the user turned the limit off."""
        from gateway.platforms.base import get_inbound_media_max_bytes

        return max(0, get_inbound_media_max_bytes())

    @_in_owner_profile
    def accepts_images(self) -> bool:
        """Whether the current model and routing policy allow inline tool-result images."""
        from tools.vision_tools import _native_vision_for_this_call

        return _native_vision_for_this_call()

    async def native_image(self, source: str, question: str) -> NativeImage:
        """Prepare an inline image without falling back to a separate model call."""
        with self._owner_scope():
            if not self.accepts_images():
                raise PermissionError("The current model route does not accept tool images")
            from tools.vision_tools import _vision_analyze_native

            reply = await _vision_analyze_native(source, question)
            if not isinstance(reply, dict) or reply.get("_multimodal") is not True:
                raise _failure(reply, "Could not prepare an inline image")
            text, image = reply["content"]
            return NativeImage(text["text"], image["image_url"]["url"], reply["text_summary"])


def _configured_voice(provider: str, settings: dict[str, object]) -> str | None:
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from speech.command_provider import BUILTIN_TTS_PROVIDERS
    from speech.synthesis.delivery import _section
    from speech.synthesis.plugins import _plugin_voice_kwargs

    if provider in BUILTIN_TTS_PROVIDERS:
        defaults = _section(DEFAULT_CONFIG["tts"], provider)
        key = "voice_id" if "voice_id" in defaults else "voice"
        voice = _section(settings, provider).get(key, defaults.get(key))
    else:
        voice = _plugin_voice_kwargs(settings)["voice"]
    return voice if isinstance(voice, str) and voice else None


def _failure(reply: object, fallback: str) -> ValueError:
    from agent.redact import redact_for_egress

    if isinstance(reply, str):
        try:
            reply = json.loads(reply)
        except ValueError:
            return ValueError(fallback)
    reason = reply.get("error") if isinstance(reply, dict) else None
    if isinstance(reason, str) and reason.strip():
        return ValueError(redact_for_egress(reason, urls=True))
    return ValueError(fallback)


def _spoken_before(previous_text: str | None) -> str | None:
    """The hint as it was spoken: through the same cleaner as the text itself."""
    from speech.synthesis.text_normalize import prepare_spoken_text

    return prepare_spoken_text(previous_text, max_chars=None) or None if previous_text else None


def _transcript(reply: dict[str, object]) -> Transcript:
    text, provider = reply.get("transcript"), reply.get("provider")
    if reply.get("success") is not True or not isinstance(text, str) or not isinstance(provider, str):
        raise _failure(reply, "Transcription failed or is disabled")
    from speech.transcription.languages import iso_language

    language = iso_language(reply.get("language")) if text.strip() else None  # silence is in no language
    probability = _probability(reply.get("language_probability")) if language else None
    return Transcript(text, provider, language=language, language_probability=probability)


def _probability(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if 0 <= value <= 1 else None
