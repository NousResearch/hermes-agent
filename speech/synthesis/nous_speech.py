"""Nous Subscription speech once its gateway's OpenAI models are gone.

OpenAI shuts down every model the managed ``openai-audio`` gateway serves on 2027-01-06 and offers no
replacement on ``/v1/audio/speech``. The managed FAL gateway sells speech too, on the same Nous plan, so
a refused model's speech moves there for the rest of the process. Nothing moves while the gateway still
serves OpenAI speech, so a server-side replacement keeps this unused.
"""

from __future__ import annotations

import io
import logging
import wave
from typing import Any

logger = logging.getLogger("tools.tts_tool")

SPEECH_ENDPOINT = "microsoft/mai-voice-2.1/flash/text-to-speech"
_POLL_SECONDS = 0.5  # a clip takes about 3 s; the shared 2 s poll would add up to 2 s of silence
_FORMATS = {".ogg": "ogg_opus", ".mp3": "mp3"}  # anything else is converted from WAV
# The closest voice for each OpenAI one; the en-US voices also read other languages.
_VOICES = {
    "ash": "en-US-Ethan", "ballad": "en-US-Jasper", "cedar": "en-US-Grant", "echo": "en-US-Ethan",
    "fable": "en-US-Jasper", "onyx": "en-US-Grant", "verse": "en-US-Ethan",
    "coral": "en-US-Olivia", "nova": "en-US-Olivia", "sage": "en-US-Iris", "shimmer": "en-US-Iris"}
_DEFAULT_VOICE = "en-US-Harper"

_refused: set[str] = set()


def has_moved(model: str) -> bool:
    return model in _refused


def note_refused(exc: Exception, model: str) -> bool:
    """Record the gateway no longer serving ``model``; False when ``exc`` is any other failure.

    The gateway passes OpenAI's own 404 through, and answers 409 ``unsupported_pricing_meter`` for a
    model it has stopped selling.
    """
    status, body = getattr(exc, "status_code", None), getattr(exc, "body", None)
    details = body.get("details") if isinstance(body, dict) else None
    code = details.get("chargeIntentErrorCode") if isinstance(details, dict) else None
    if status != 404 and not (status == 409 and code == "unsupported_pricing_meter"):
        return False
    _refused.add(model)
    logger.warning("The Nous gateway no longer serves the speech model %s; speaking with MAI-Voice-2.1 Flash "
                   "on your Nous plan instead.", model)
    return True


def _speak(text: str, voice: str, output_format: str) -> bytes:
    import requests

    from speech.synthesis.providers import _read_tts_response_bytes
    from tools.fal_common import (
        _ManagedFalSyncClient, import_fal_client, submit_managed_fal_with_rate_limit_retry, wait_fal_queue_result)
    from tools.managed_tool_gateway import resolve_managed_tool_gateway

    gateway = resolve_managed_tool_gateway("fal-queue")
    if gateway is None:
        raise ValueError("Nous Subscription speech is unavailable: sign in again with `hermes setup --portal`, "
                         "or pick another voice provider in `hermes tools`.")
    client = _ManagedFalSyncClient(
        import_fal_client(), key=gateway.nous_user_token, queue_run_origin=gateway.gateway_origin)
    arguments: dict[str, Any] = {
        "text": text, "voice": _VOICES.get(voice, _DEFAULT_VOICE), "output_format": output_format}
    handle = submit_managed_fal_with_rate_limit_retry(
        lambda headers: client.submit(SPEECH_ENDPOINT, arguments, headers=headers),
        what="speech model", name=SPEECH_ENDPOINT)
    result = wait_fal_queue_result(handle, interval=_POLL_SECONDS)
    response = requests.get(result["audio"]["url"], timeout=60, stream=True)
    response.raise_for_status()
    return _read_tts_response_bytes(response, label="Nous speech")


def write_speech(text: str, output_path: str, voice: str) -> str:
    from speech.synthesis.delivery import _write_wav_bytes_as
    from speech.synthesis.providers import _write_bytes

    native = next((fmt for ext, fmt in _FORMATS.items() if output_path.lower().endswith(ext)), None)
    if native:
        return _write_bytes(output_path, _speak(text, voice, native))
    return _write_wav_bytes_as(_speak(text, voice, "wav"), output_path)


def speak_pcm(text: str, voice: str) -> tuple[int, bytes]:
    """``(sample rate, mono int16 PCM)`` for one sentence."""
    with wave.open(io.BytesIO(_speak(text, voice, "wav"))) as clip:
        return clip.getframerate(), clip.readframes(clip.getnframes())
