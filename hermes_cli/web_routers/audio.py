"""Audio dashboard routes: transcription upload + live transcribe-stream, voice config, ElevenLabs voices, TTS speak/lease and the speak-stream WebSocket.

Extracted from ``hermes_cli.web_server``; helpers/state that tests monkeypatch on
``web_server`` stay there and are late-bound (cycle-safe).
"""

import array
import base64
import binascii
import contextlib
import hashlib
import logging
import queue
import subprocess
import sys
import tempfile
import threading
import time
import asyncio
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.dashboard_auth.native_http import grant_home_scope
from hermes_cli.web_routers._common import client_error, http_failure
from hermes_cli.web_deps import late
from hermes_cli.web_server_chat import _ws_auth_ok, _ws_request_is_allowed
from hermes_cli.web_server_gateway import _read_dashboard_json_response, _split_text_for_speak_stream
from hermes_cli.web_server_surface import policy
from hermes_cli.web_session_sockets import SPEAK_STREAM_SOCKET, TRANSCRIBE_STREAM_SOCKET
from hermes_cli.web_models import (
    AudioTranscriptionRequest,
    STTLeaseRequest,
    TTSSpeakRequest,
    TTSLeaseRequest,
    VoiceLiveReleaseRequest,
    VoiceLiveSessionRequest,
)
from typing import Any, Dict, Optional

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_voice_list_error_logged_once = late("_voice_list_error_logged_once")
load_env = late("load_env", "hermes_cli.config")

_AUDIO_MIME_EXTENSIONS: dict[str, str] = {
    "audio/aac": ".aac", "audio/flac": ".flac", "audio/m4a": ".m4a", "audio/mp3": ".mp3",
    "audio/mp4": ".mp4", "audio/mpeg": ".mp3", "audio/ogg": ".ogg", "audio/wav": ".wav",
    "audio/wave": ".wav", "audio/webm": ".webm", "audio/x-m4a": ".m4a", "audio/x-wav": ".wav",
    "video/webm": ".webm",
}

_MAX_TRANSCRIPTION_UPLOAD_BYTES = 25 * 1024 * 1024
_MAX_CHECKED_STREAM_S = 60
_SPEECH_CHECK_GRACE_S = 0.25  # how long a finished live transcript waits for the check

_SPEAK_MIME_BY_EXT = {
    ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".opus": "audio/ogg", ".wav": "audio/wav",
    ".flac": "audio/flac",
}


# Said when a browser cannot play the reply and nothing here can convert it.
_OGG_NOT_CONVERTED = ("This browser cannot play Ogg audio, which your voice provider writes. Install ffmpeg on the "
                      "computer running Hermes, or set the provider's output to MP3.")


def _ogg_to_mp3(path: str) -> str:
    """Re-encode the Ogg file at *path* to MP3 and drop the original; HTTP 422 when that is not possible."""
    from speech.synthesis.delivery import _ffmpeg_run
    from speech.transcription.audio import _find_ffmpeg_binary

    mp3_path = os.path.splitext(path)[0] + ".mp3"
    try:
        ffmpeg = _find_ffmpeg_binary()
        if ffmpeg:
            result = _ffmpeg_run(ffmpeg, ["-y", "-loglevel", "error", "-i", path, mp3_path], timeout=120)
            if result.returncode == 0 and os.path.getsize(mp3_path) > 0:
                return mp3_path
            _log.warning("TTS Ogg to MP3 failed: %s", (result.stderr or b"").decode("utf-8", "replace")[:200])
    except (OSError, subprocess.SubprocessError) as exc:
        _log.warning("TTS Ogg to MP3 failed: %s", exc)
    finally:
        _unlink_quietly(path)
    _unlink_quietly(mp3_path)
    raise HTTPException(status_code=422, detail=_OGG_NOT_CONVERTED)


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


async def _run_config_scoped(profile: Optional[str], fn):
    """Run ``fn()`` on a worker thread under the config-only profile scope.

    Home-only contextvar scope, NOT ``_profile_scope``: these calls block for a
    provider round-trip and only need config/.env resolution, while
    ``_profile_scope`` holds a process-global skills lock for its entire body.
    """
    def _scoped():
        with _config_profile_scope(profile):
            return fn()

    # to_thread copies the request context: a secondary-profile native ticket's implicit
    # scope (native_profile_scope's home override) must reach the worker, which
    # run_in_executor drops, silently resolving the LAUNCH profile's config and keys.
    return await asyncio.to_thread(_scoped)


def _audio_extension_for_mime(mime_type: str) -> str:
    normalized = (mime_type or "").split(";", 1)[0].strip().lower()
    return _AUDIO_MIME_EXTENSIONS.get(normalized, ".webm")


def _posted_recording(payload: AudioTranscriptionRequest) -> tuple[bytes, str]:
    """``(audio bytes, file extension)`` of a posted recording; a malformed one is an HTTP error."""
    data_url = (payload.data_url or "").strip()
    if not data_url.startswith("data:") or "," not in data_url:
        raise HTTPException(status_code=400, detail="Invalid audio payload")

    header, encoded = data_url.split(",", 1)
    if ";base64" not in header:
        raise HTTPException(status_code=400, detail="Audio payload must be base64 encoded")

    mime_type = (payload.mime_type or header[5:].split(";", 1)[0] or "audio/webm").strip()
    normalized_mime_type = mime_type.split(";", 1)[0].lower()
    if not (normalized_mime_type.startswith("audio/") or normalized_mime_type == "video/webm"):
        raise HTTPException(status_code=400, detail="Payload must be an audio recording")

    try:
        audio_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Audio payload is not valid base64")

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio recording is empty")
    if len(audio_bytes) > _MAX_TRANSCRIPTION_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=(
            "This recording is over 25 MB, the most that can be transcribed at once. "
            "Save it and split it, or record shorter takes."))
    return audio_bytes, _audio_extension_for_mime(mime_type)


@router.post("/api/audio/speech-check")
async def speech_check_upload(payload: AudioTranscriptionRequest, profile: Optional[str] = None):
    """Whether anybody speaks in a hands-free take that Desktop sends to its provider directly.

    ``speech`` is null when this host cannot tell; the client drops a take only on false."""
    from speech.transcription.speech_check import speech_in

    audio_bytes, suffix = _posted_recording(payload)

    def _check() -> Optional[bool]:
        with tempfile.TemporaryDirectory(prefix="hermes-desktop-voice-", ignore_cleanup_errors=True) as work:
            path = os.path.join(work, f"take{suffix}")
            with open(path, "wb") as out:
                out.write(audio_bytes)
            return speech_in(path)

    return {"ok": True, "speech": await _run_config_scoped(profile, _check)}


@router.post("/api/audio/transcribe")
async def transcribe_audio_upload(
    payload: AudioTranscriptionRequest, profile: Optional[str] = None, purpose: Optional[str] = None
):
    """Text of one recording. ``?purpose=conversation`` marks a hands-free Voice Chat take, which answers
    with an empty transcript when nobody spoke; dictation and voice notes are always transcribed."""
    audio_bytes, suffix = _posted_recording(payload)

    temp_path = ""
    try:
        with http_failure("Desktop voice transcription failed", 500, "Transcription failed"):
            with tempfile.NamedTemporaryFile(
                prefix="hermes-desktop-voice-", suffix=suffix,
                delete=False,
            ) as tmp:
                tmp.write(audio_bytes)
                temp_path = tmp.name

            # transcribe_recording (not raw transcribe_audio): filters Whisper
            # hallucinations and maps provider "empty transcript" errors to a
            # successful empty result — the live voice loop treats "" as silence
            # and re-listens instead of surfacing a 400 on every quiet turn.
            from speech.voice.mode import transcribe_recording

            result = await _run_config_scoped(
                profile, lambda: transcribe_recording(temp_path, hands_free=purpose == "conversation"))
    finally:
        if temp_path:
            _unlink_quietly(temp_path)

    if not result.get("success"):
        err = result.get("error") or "Transcription failed"
        # No speech detected is a normal outcome for VAD/continuous voice loops
        # (re-listening on silence), not an error: return an empty transcript so
        # the client quietly re-listens instead of showing a failure toast.
        if "empty transcript" in err.lower():
            return {"ok": True, "transcript": "", "provider": result.get("provider")}
        raise HTTPException(status_code=400, detail=client_error(err))

    return {
        "ok": True, "transcript": str(result.get("transcript") or "").strip(),
        "provider": result.get("provider"),
    }


_AUDIO_CACHE_LOCK = threading.Lock()
_VOICE_CONFIG_CACHE: dict[tuple, tuple[float, bytes, str]] = {}
_VOICE_LIVE_STATUS_CACHE: dict[tuple, tuple[float, bytes, str]] = {}
_AUDIO_CACHE_TTL_S = 5.0
_VOICE_ENV_KEYS = (
    "OPENAI_API_KEY", "VOICE_TOOLS_OPENAI_KEY", "XAI_API_KEY",
    "GEMINI_LIVE_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
    "ELEVENLABS_API_KEY", "GROQ_API_KEY", "DEEPGRAM_API_KEY", "NOUS_API_KEY",
)


def _audio_stat_sig(p: Path) -> Optional[tuple[int, int]]:
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _audio_env_sig() -> tuple:
    # Include presence/hash of relevant env keys so monkeypatch.setenv() in tests
    # and live env rotations immediately invalidate cached voice readiness.
    return tuple(
        (k, hashlib.sha256(v.encode("utf-8")).hexdigest()[:8])
        for k in _VOICE_ENV_KEYS
        if (v := os.environ.get(k))
    )


def _audio_cache_get(cache: dict, key: tuple) -> Optional[tuple[bytes, str]]:
    now = time.monotonic()
    with _AUDIO_CACHE_LOCK:
        entry = cache.get(key)
        if entry is not None and (now - entry[0]) < _AUDIO_CACHE_TTL_S:
            return entry[1], entry[2]
    return None


def _audio_cache_put(cache: dict, key: tuple, payload: Any) -> tuple[bytes, str]:
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    etag = f'W/"{hashlib.sha256(body).hexdigest()[:16]}"'
    with _AUDIO_CACHE_LOCK:
        if len(cache) >= 16:
            cache.clear()
        cache[key] = (time.monotonic(), body, etag)
    return body, etag


def _audio_json_response(request: Optional[Request], body: bytes, etag: str):
    if request is None:
        return json.loads(body)
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    return Response(content=body, media_type="application/json", headers={"ETag": etag})


@router.get("/api/audio/voice-config")
async def get_client_voice_config(request: Request, profile: Optional[str] = None):
    """The active profile's STT/TTS config for CLIENT-DIRECT voice.

    Lets the desktop cut the audio relay hop: mic audio goes straight to the
    profile's STT provider and reply text is synthesized on the client with
    the profile's TTS provider — the desktop↔gateway link carries only text.
    Providers that can only run on this host (local whisper, edge-tts,
    command/plugin providers) resolve to ``{"mode": "relay"}`` and the
    desktop keeps using the /api/audio/* relay endpoints.

    Same trust boundary as every profile-scoped route: the caller is an
    authenticated client that can already drive the agent. Keys in the
    response are held in client memory only, never persisted client-side.
    Gate: ``voice.client_direct`` in config.yaml (default true), and the
    serving surface (``client_direct_voice``: the Webapp always relays).
    """
    from speech.voice.client_config import resolve_client_voice_config
    client_direct = policy(request.app.state).client_direct_voice

    def _read():
        from agent import secret_scope
        from hermes_cli.secret_snapshot import secret_snapshot_batch
        from hermes_constants import get_hermes_home

        home = Path(get_hermes_home())
        key = (
            str(home),
            profile or "",
            bool(client_direct),
            bool(getattr(secret_scope, "_MULTIPLEX_ACTIVE", False)),
            _audio_stat_sig(home / "config.yaml"),
            _audio_stat_sig(home / ".env"),
            _audio_stat_sig(home / "auth.json"),
            _audio_env_sig(),
            id(resolve_client_voice_config),
        )
        hit = _audio_cache_get(_VOICE_CONFIG_CACHE, key)
        if hit is not None:
            return hit

        with secret_snapshot_batch():
            result = resolve_client_voice_config(client_direct)
        return _audio_cache_put(_VOICE_CONFIG_CACHE, key, {"ok": True, **result})

    try:
        body, etag = await _run_config_scoped(profile, _read)
    except HTTPException:
        raise  # an unknown ?profile= is the scope's 404, not a reason to fall back to relay
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- relay is the floor (the outage is a SystemExit)
        _log.exception("Client voice-config resolution failed")
        fallback = {"mode": "relay", "reason": "resolution error"}
        return {"ok": True, "stt": fallback, "tts": dict(fallback)}

    return _audio_json_response(request, body, etag)


@router.get("/api/audio/voice-live/status")
async def get_voice_live_status(profile: Optional[str] = None, request: Request = None):  # type: ignore[assignment]
    """The profile's voice chat mode (``selected``; ``auto`` resolved into ``mode``) and every
    live engine's readiness under that profile's keys. Non-secret: the desktop decides which
    conversation engine to mount, and which engine rows to enable, from this."""
    from speech.voice.live_engines import resolve_voice_live_status

    def _read():
        from agent import secret_scope
        from hermes_cli.secret_snapshot import secret_snapshot_batch
        from hermes_constants import get_hermes_home

        home = Path(get_hermes_home())
        key = (
            str(home),
            profile or "",
            bool(getattr(secret_scope, "_MULTIPLEX_ACTIVE", False)),
            _audio_stat_sig(home / "config.yaml"),
            _audio_stat_sig(home / ".env"),
            _audio_stat_sig(home / "auth.json"),
            _audio_env_sig(),
            id(resolve_voice_live_status),
        )
        hit = _audio_cache_get(_VOICE_LIVE_STATUS_CACHE, key)
        if hit is not None:
            return hit

        with secret_snapshot_batch():
            result = resolve_voice_live_status()
        return _audio_cache_put(_VOICE_LIVE_STATUS_CACHE, key, {"ok": True, **result})

    with http_failure("Voice live status resolution failed", 500, "Voice live status failed"):
        body, etag = await _run_config_scoped(profile, _read)
    return _audio_json_response(request, body, etag)


@router.post("/api/audio/voice-live/session")
async def create_voice_live_session(payload: VoiceLiveSessionRequest, profile: Optional[str] = None):
    """Open a session on one live voice engine with the profile's credentials.

    Vendor keys stay on this host. GPT-Live exchanges the renderer's WebRTC SDP offer for the
    answer (client delegation fixed at creation). Gemini Live mints a single-use token with the
    persona and hand-off tools locked into it server-side. Grok Voice mints a short-lived client
    secret and returns the server-built ``session_update`` (persona + tools), which the renderer
    sends verbatim on connect; the secret itself does not lock it. ElevenLabs Realtime mints its
    secret with the whole session (persona + tools) and returns the same ``session_update``. Every
    answer carries ``greeting`` (``voice.greeting``).
    """
    from speech.voice.live_auth import KeyRejected
    from speech.voice.live_engines import LiveSessionRequest, create_live_session
    from speech.voice.live_policy import MissingLiveCredential
    # GPT-Live: validate emptiness only. The vendor's SDP parser needs the offer byte-exact,
    # including the trailing CRLF (a stripped offer answers 400 "failed to unmarshal SDP: EOF").
    request = LiveSessionRequest(
        engine=payload.engine, sdp=payload.sdp or "", history=payload.history, model=payload.model,
        voice=payload.voice, resume_handle=payload.resume_handle, no_search=payload.no_search)
    try:
        result = await _run_config_scoped(profile, lambda: create_live_session(request))
    except MissingLiveCredential as exc:
        raise HTTPException(status_code=503, detail=client_error(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=client_error(exc))
    except KeyRejected as exc:
        # Structured so Desktop shows this sentence and opens the right Keys row, instead of
        # summarizing the vendor's wording ("Incorrect API key provided") as an OpenAI key problem.
        raise HTTPException(status_code=502, detail={
            "kind": "api_key_rejected", "message": client_error(exc), "key": exc.key})
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=client_error(exc))
    return {"ok": True, **result}


@router.post("/api/audio/voice-live/release")
async def release_voice_live_session(payload: VoiceLiveReleaseRequest, profile: Optional[str] = None):
    """The renderer hung up a call whose session answer carried ``release_id``: end that session
    server-side with the credential that opened it (GPT-Live on Nous credits: one best-effort close
    on the Nous tool gateway). The renderer never holds the Nous token."""
    from speech.voice.live_engines import release_live_session
    try:
        result = await _run_config_scoped(profile, lambda: release_live_session(payload.engine, payload.release_id))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=client_error(exc))
    return {"ok": True, **result}


@router.get("/api/audio/voice-live/gemini/models")
async def get_gemini_live_models(include_all: bool = False, profile: Optional[str] = None):
    """Return conversational Gemini Live (``bidiGenerateContent``) models for the active profile.

    Only non-secret model metadata is returned; the Gemini API key stays server-side.
    """
    from speech.voice.gemini_live import (
        DEFAULT_GEMINI_LIVE_MODEL,
        list_gemini_live_models,
        resolve_gemini_live_api_key,
    )

    def _resolve():
        api_key, _source = resolve_gemini_live_api_key()
        if not api_key:
            return {"ok": True, "available": False, "models": [], "default": DEFAULT_GEMINI_LIVE_MODEL}
        models = list_gemini_live_models(api_key, include_all=include_all)
        return {"ok": True, "available": True, "models": models, "default": DEFAULT_GEMINI_LIVE_MODEL}

    try:
        return await _run_config_scoped(profile, _resolve)
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=client_error(exc))


def _elevenlabs_voice_label(voice: dict[str, Any]) -> str:
    name = str(voice.get("name") or voice.get("voice_id") or "Voice").strip()
    category = str(voice.get("category") or "").strip()

    return f"{name} ({category})" if category else name


@router.get("/api/audio/elevenlabs/voices")
async def get_elevenlabs_voices(profile: Optional[str] = None):
    """Return ElevenLabs voices when an API key is configured.

    The desktop UI uses this for the ``tts.elevenlabs.voice_id`` dropdown.
    Only non-secret voice metadata is returned; the API key stays server-side.
    """
    # Config-only scope (await-safe): the key lookup reads the requested
    # profile's .env, matching the profile the settings UI writes to.
    with _config_profile_scope(profile):
        api_key = (load_env().get("ELEVENLABS_API_KEY") or "").strip()
    if not api_key:
        # Fallback for env-only deployments — scope-aware: under multiplex
        # os.environ may hold another profile's key, so honor the installed
        # scope's verdict. Only the unscoped default-profile path
        # (UnscopedSecretError) reads the env; any other failure stays empty.
        try:
            from agent.secret_scope import UnscopedSecretError, get_secret

            try:
                api_key = (get_secret("ELEVENLABS_API_KEY") or "").strip()
            except UnscopedSecretError:
                api_key = (os.environ.get("ELEVENLABS_API_KEY") or "").strip()
        except Exception:
            pass
    if not api_key:
        return {"available": False, "voices": []}

    request = urllib.request.Request(
        "https://api.elevenlabs.io/v1/voices",
        headers={"Accept": "application/json", "xi-api-key": api_key},
    )

    try:
        def _fetch() -> dict[str, Any]:
            with urllib.request.urlopen(request, timeout=10) as response:
                return _read_dashboard_json_response(response)

        payload = await asyncio.to_thread(_fetch)
    except urllib.error.HTTPError as exc:
        # An auth failure (bad/expired/scoped key) is a persistent, user-fixable
        # state and the desktop polls this on every settings open/focus, so
        # treat 401/403 as "integration unavailable": 200 to the UI and log at
        # most once until the error signature changes.
        if exc.code in (401, 403):
            if _voice_list_error_logged_once(f"http-{exc.code}"):
                _log.info("ElevenLabs voices unavailable: %s — check ELEVENLABS_API_KEY", exc)
            return {"available": False, "voices": [], "error": "unauthorized"}
        if _voice_list_error_logged_once(f"http-{exc.code}"):
            _log.warning("ElevenLabs voice list failed: %s", exc)
        raise HTTPException(status_code=502, detail="Could not load ElevenLabs voices")
    except Exception as exc:
        if _voice_list_error_logged_once(str(exc)):
            _log.warning("ElevenLabs voice list failed: %s", exc)
        raise HTTPException(status_code=502, detail="Could not load ElevenLabs voices")
    _voice_list_error_logged_once(None)  # success — re-arm logging for next failure

    voices = []
    for voice in payload.get("voices") or []:
        if not isinstance(voice, dict):
            continue

        voice_id = str(voice.get("voice_id") or "").strip()
        if not voice_id:
            continue

        voices.append({
            "voice_id": voice_id, "name": str(voice.get("name") or voice_id),
            "label": _elevenlabs_voice_label(voice),
        })

    voices.sort(key=lambda item: str(item.get("label") or "").lower())
    return {"available": True, "voices": voices}


@router.post("/api/audio/speak")
async def speak_text(payload: TTSSpeakRequest, profile: Optional[str] = None):
    """Synthesize speech and return audio as base64 data URL.

    Used by the desktop voice-conversation mode to play back assistant
    responses without exposing the on-disk file path; reuses the TTS provider
    chain configured under ``tts.`` in config.yaml.
    """
    text = (payload.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    # _config_profile_scope raises 400/404 for a bad profile — pass it
    # through instead of masking it as a 500 synthesis failure.
    with http_failure("Desktop voice TTS failed", 500, "Speech synthesis failed"):
        from tools.tts_tool import text_to_speech_tool

        result_json = await _run_config_scoped(profile, lambda: text_to_speech_tool(text))

    try:
        result = json.loads(result_json) if isinstance(result_json, str) else result_json
    except Exception:
        raise HTTPException(status_code=500, detail="Invalid TTS response")

    if not result.get("success"):
        raise HTTPException(
            status_code=400, detail=client_error(result.get("error") or "Speech synthesis failed"),
        )

    file_path = result.get("file_path")
    if not file_path or not os.path.isfile(file_path):
        raise HTTPException(status_code=500, detail="Audio file missing")

    if not payload.plays_ogg and file_path.lower().endswith((".ogg", ".opus")):
        file_path = await asyncio.to_thread(_ogg_to_mp3, file_path)

    mime_type = _SPEAK_MIME_BY_EXT.get(os.path.splitext(file_path)[1].lower(), "audio/mpeg")

    def _read_and_unlink() -> bytes:
        # Off-loop: synthesized audio can be several MB; reading it inline
        # blocks the uvicorn event loop. Unlink rides the same thread hop so
        # the temp file cannot outlive an early return.
        try:
            with open(file_path, "rb") as fh:
                return fh.read()
        finally:
            _unlink_quietly(file_path)

    try:
        audio_bytes = await asyncio.to_thread(_read_and_unlink)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not read audio: {exc}")

    encoded = base64.b64encode(audio_bytes).decode("ascii")
    return {
        "ok": True, "data_url": f"data:{mime_type};base64,{encoded}", "mime_type": mime_type,
        "provider": result.get("provider"),
    }


@router.post("/api/audio/tts-lease")
async def tts_lease(payload: TTSLeaseRequest, profile: Optional[str] = None):
    """Desktop TTS-output toggles as warm-up / release signals.

    ``active: true`` registers a lease on the TTS engine and pre-loads the
    configured provider (local model, lazily-installed SDK) so the first spoken
    reply doesn't pay the load as dead air; ``active: false`` drops the lease
    and, once no surface holds one, unloads resident local models. Blocking
    work runs off the event loop. Warm-up failures are reported in the body,
    never as an HTTP error — the toggle must succeed even when preload fails.
    """
    lease = (payload.lease or "").strip()
    if not lease:
        raise HTTPException(status_code=400, detail="lease is required")

    def _apply():
        from speech.synthesis.lifecycle import acquire_tts_lease, release_tts_lease
        if payload.active:
            with _config_profile_scope(profile):
                return acquire_tts_lease(lease)
        # The keep-warm window, release hook and unload follow the profiles that ACQUIRED the lease
        # (speech/synthesis/lifecycle.py), not this requester. The requester scope is still entered as
        # before (it resolves the profile, activates multi-profile hosting and hydrates its secret
        # sources). A profile that is gone must still drop the lease: a stuck lease pins the local
        # model in memory.
        try:
            with _config_profile_scope(profile):
                return release_tts_lease(lease)
        except HTTPException:
            return release_tts_lease(lease)

    try:
        result = await asyncio.to_thread(_apply)
    except HTTPException:
        raise
    except Exception as exc:
        _log.warning("TTS lease %s (%s) failed: %s", lease, payload.active, exc)
        result = {"leases": None, "action": "error", "error": str(exc)}
    if result.get("error"):  # warm-up never raises: a load failure returns as error=str(exc)
        result = {**result, "error": client_error(result["error"])}
    return {"ok": True, "lease": lease, "active": payload.active, **result}


class _SyncSentencePCMStreamer:
    """Speak one sentence through the sync TTS tool and yield int16 mono PCM.

    Not a second provider: ``text_to_speech_tool`` is the same stack the CLI
    speaker uses for edge and every other non-chunked provider. The desktop
    socket only plays PCM, so the written file is decoded before it is sent.
    ``sample_rate`` is updated before the first yield, matching the chunked
    streamers whose rate is only final once synthesis has answered.
    """

    sample_rate = 24000
    channels = 1

    def stream(self, text: str):
        pcm, rate = _sync_sentence_to_pcm(text)
        if rate:
            self.sample_rate = rate
        if pcm:
            yield pcm


def _sync_sentence_to_pcm(text: str) -> tuple:
    """Synthesize *text* with the configured sync provider and return PCM."""
    from tools.tts_tool import text_to_speech_tool

    fd, tmp_path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    extra = None
    try:
        raw = text_to_speech_tool(text=text, output_path=tmp_path)
        try:
            payload = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Invalid TTS response") from exc
        if not isinstance(payload, dict) or not payload.get("success"):
            detail = str(payload.get("error") or "") if isinstance(payload, dict) else ""
            raise RuntimeError(detail or "Speech synthesis failed")
        written = payload.get("file_path") or tmp_path
        if not isinstance(written, str) or not os.path.isfile(written) or os.path.getsize(written) <= 0:
            raise RuntimeError("Audio file missing")
        if os.path.abspath(written) != os.path.abspath(tmp_path):
            extra = written
        pcm, rate = _audio_file_to_pcm(written)
        if not pcm:
            raise RuntimeError("TTS audio decoded to silence")
        return (_trim_clip_silence(pcm, rate) if payload.get("provider") == "edge" else pcm), rate
    finally:
        _unlink_quietly(tmp_path)
        if extra:
            _unlink_quietly(extra)


# Edge synthesizes each sentence alone and puts about 0.2 s of silence before the words and 0.9 s after
# them, so a reply stood still for over a second at every join. What stays is a sentence pause; quieter
# than the peak below is silence, with a margin so a soft onset is not cut.
_CLIP_LEAD_S = 0.05
_CLIP_TAIL_S = 0.35
_CLIP_SILENCE_PEAK = 100  # of 32768, about -50 dBFS


def _trim_clip_silence(pcm: bytes, rate: int) -> bytes:
    """Shorten the silence around one Edge sentence clip (int16 mono). An all-silent clip is left alone."""
    samples = array.array("h", pcm[: len(pcm) - len(pcm) % 2])
    if sys.byteorder == "big":
        samples.byteswap()
    window = max(1, rate // 100)

    def _sounds(start: int) -> bool:
        part = samples[start : start + window]
        return max(part) > _CLIP_SILENCE_PEAK or min(part) < -_CLIP_SILENCE_PEAK

    starts = range(0, len(samples), window)
    first = next((start for start in starts if _sounds(start)), None)
    if first is None:
        return pcm
    last = next(start for start in reversed(starts) if _sounds(start)) + window
    begin = max(0, first - int(_CLIP_LEAD_S * rate))
    return pcm[begin * 2 : (last + int(_CLIP_TAIL_S * rate)) * 2]


def _audio_file_to_pcm(path: str) -> tuple:
    """Decode *path* to int16 mono PCM. WAV via the stdlib; anything else via ffmpeg."""
    with open(path, "rb") as fh:
        head = fh.read(12)
    if len(head) >= 12 and head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        pcm, rate = _wav_s16le_mono(path)
        if pcm:
            return pcm, rate
    return _ffmpeg_s16le_mono(path)


def _wav_s16le_mono(path: str) -> tuple:
    import wave

    try:
        with wave.open(path, "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getnchannels() != 1 or wf.getframerate() <= 0:
                return b"", 0
            return wf.readframes(wf.getnframes()), int(wf.getframerate())
    except (wave.Error, EOFError, OSError):
        return b"", 0


def _ffmpeg_s16le_mono(path: str) -> tuple:
    import shutil

    from speech.synthesis.delivery import _ffmpeg_run

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to decode TTS audio for speak-stream")
    result = _ffmpeg_run(
        ffmpeg,
        ["-i", path, "-f", "s16le", "-ac", "1", "-ar", "24000", "-loglevel", "error", "pipe:1"],
        timeout=60,
    )
    if result.returncode != 0 or not result.stdout:
        stderr = (result.stderr or b"").decode("utf-8", "replace")[:200]
        raise RuntimeError(f"TTS audio decode failed: {stderr}")
    return result.stdout, 24000


@router.post("/api/audio/stt-lease")
async def stt_lease(payload: STTLeaseRequest, profile: Optional[str] = None):
    """Desktop voice-input sessions as STT warm-up signals.

    ``active: true`` pre-loads the configured local STT model (first-use
    download + load) so the transcription request doesn't pay the cold cost
    inside its timeout; ``active: false`` is acknowledged and does nothing. The
    model stays resident: it is shared with the gateway/CLI surfaces in this
    process, and ``stt.local.unload_after_idle_seconds`` governs eviction.
    Blocking work runs off the event loop. Warm-up failures are reported in the
    body, never as an HTTP error — recording must start even when preload fails.
    """
    lease = (payload.lease or "").strip()
    if not lease:
        raise HTTPException(status_code=400, detail="lease is required")

    def _apply():
        from speech.transcription.lease import warm_stt_provider
        if not payload.active:
            return {}
        with _config_profile_scope(profile):
            return warm_stt_provider()

    try:
        result = await asyncio.to_thread(_apply)
    except HTTPException:
        raise
    except Exception as exc:
        _log.warning("STT lease %s (%s) failed: %s", lease, payload.active, exc)
        result = {"action": "error", "error": str(exc)}
    if result.get("error"):  # warm-up never raises: a load failure returns as error=str(exc)
        result = {**result, "error": client_error(result["error"])}
    return {"ok": True, "lease": lease, "active": payload.active, **result}


@router.websocket("/api/audio/transcribe-stream")
async def transcribe_stream_ws(ws: WebSocket) -> None:
    """Live STT for Desktop dictation: mic PCM in while the user speaks, partial + final text out.

    Protocol:
      client → ``{"sample_rate": N}`` first (8000-48000), then binary s16le mono PCM frames,
               ``{"eos": true}`` when the recording ends (disconnect = cancel); ``"sent": true`` beside it
               when the user ended the take by hand, which is never dropped as "nobody spoke"
      ``?mode=preview`` → partials only (re-transcribed by a provider with no live wire); the client
               cancels at the end and transcribes its clip, so no ``final`` is sent for it
      server → ``{"type": "partial", "text": ...}`` as speech is recognized,
               ``{"type": "final", "transcript": ..., "provider": ...}``,
               ``{"type": "error", "message": ...}`` — also when no live STT is available, so the
               client falls back to ``POST /api/audio/transcribe`` with its recorded blob.
    """
    # A socket ticket opens this stream only when minted for it (``/api/webapp/socket-ticket``).
    if not _ws_auth_ok(ws, socket=TRANSCRIBE_STREAM_SOCKET):
        await ws.close(code=4401)
        return
    if not _ws_request_is_allowed(ws):
        await ws.close(code=4403)
        return
    await ws.accept(subprotocol=getattr(ws, "_hermes_ws_subprotocol", None))

    profile = (ws.query_params.get("profile") or "").strip() or None
    # Voice Chat asks with ?purpose=conversation, which voice.streaming_stt gates instead of stt.streaming.
    purpose = "conversation" if ws.query_params.get("purpose") == "conversation" else "dictation"
    grant = getattr(ws, "_hermes_native_grant", None)
    loop = asyncio.get_running_loop()
    partials: asyncio.Queue = asyncio.Queue()

    # ?mode=preview: display-only partials from re-transcribing the utterance (speech/transcription/preview.py)
    # for a provider with no live wire; the client still transcribes its recorded clip for the final text.
    preview = ws.query_params.get("mode") == "preview"

    def _partial(text: str) -> None:
        loop.call_soon_threadsafe(partials.put_nowait, text)

    def _open():
        from speech.transcription.preview import open_preview_session
        from speech.transcription.streaming import open_streaming_session
        opener = open_preview_session if preview else open_streaming_session
        with grant_home_scope(grant), _config_profile_scope(profile):
            return opener(on_partial=_partial, purpose=purpose)

    session = None
    with contextlib.suppress(Exception):
        session = await loop.run_in_executor(None, _open)
    if session is None:
        with contextlib.suppress(Exception):
            await ws.send_json({"type": "error", "message": "no live STT for the configured provider"})
            await ws.close()
        return

    async def _forward_partials():
        while True:
            await ws.send_json({"type": "partial", "text": await partials.get()})

    forwarder = asyncio.ensure_future(_forward_partials())
    ended = False
    rate = 0
    # Voice Chat is hands-free: keep the take to check that somebody spoke in it. A longer one is not checked.
    heard: Optional[bytearray] = bytearray() if purpose == "conversation" and not preview else None
    try:
        first = json.loads(await ws.receive_text())
        rate = int(first.get("sample_rate") or 0)
        if not 8000 <= rate <= 48000:
            raise ValueError(f"unsupported sample_rate {rate}")
        session.set_input_rate(rate)
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes"):
                session.push_audio(message["bytes"])
                if heard is not None:
                    heard += message["bytes"]
                    if len(heard) > _MAX_CHECKED_STREAM_S * 2 * rate:
                        heard = None
            elif message.get("text") and (end := json.loads(message["text"])).get("eos"):
                ended = True
                if end.get("sent"):
                    heard = None
                break
    except (WebSocketDisconnect, ValueError, RuntimeError) as exc:
        _log.debug("transcribe-stream client ended early: %s", exc)
    if not ended:
        session.cancel()
        forwarder.cancel()
        return
    def _finalize():
        with grant_home_scope(grant), _config_profile_scope(profile):
            return session.finalize()

    def _nobody_spoke() -> bool:
        from speech.transcription.speech_check import speech_in_pcm
        if not heard:
            return False
        with grant_home_scope(grant), _config_profile_scope(profile):
            return speech_in_pcm(bytes(heard), rate) is False

    # Side by side, so finished words wait only a moment for a check that is still running.
    check = loop.run_in_executor(None, _nobody_spoke)
    result = await loop.run_in_executor(None, _finalize)
    done, _ = await asyncio.wait({check}, timeout=_SPEECH_CHECK_GRACE_S)
    if done and check.exception() is None and check.result() and result.get("success"):
        result = {**result, "transcript": ""}
    await asyncio.sleep(0)  # let the last partial flush before the final frame
    forwarder.cancel()
    with contextlib.suppress(Exception):
        if result.get("success"):
            await ws.send_json({"type": "final", "transcript": result.get("transcript", ""),
                                "provider": result.get("provider", "")})
        else:
            await ws.send_json({"type": "error", "message": client_error(result.get("error") or "transcription failed")})
        await ws.close()


@router.websocket("/api/audio/speak-stream")
async def speak_stream_ws(ws: WebSocket) -> None:
    """Streaming TTS for the desktop: text in, raw int16 PCM frames out.

    The socket is a per-reply speech *session*: the client feeds text
    incrementally as LLM deltas arrive, the server cuts sentences
    (``SentenceChunker`` — same cutter as the CLI/TUI speaker pipeline) and
    streams each one's PCM the moment it's ready, so speech overlaps generation.

    Protocol:
      client → ``{"text": "..."}`` frames (incremental; may combine with done),
               ``{"done": true}`` when the reply is complete,
               ``{"stop": true}`` or disconnect = barge-in
      server → ``{"type": "start", "sample_rate": N, "channels": 1}`` (sent
               with the first PCM frame, once the provider's rate is final),
               binary PCM frames, then ``{"type": "end"}``
      server → ``{"type": "fallback"}`` only when sentence synthesis produced
               no audio. Providers with no chunked API (edge, the default)
               still speak per sentence via ``text_to_speech_tool`` and stream
               that PCM — the client POST is the last resort, not the Edge path.
    """
    # A socket ticket opens this stream only when minted for it (``/api/webapp/socket-ticket``).
    if not _ws_auth_ok(ws, socket=SPEAK_STREAM_SOCKET):
        await ws.close(code=4401)
        return
    if not _ws_request_is_allowed(ws):
        await ws.close(code=4403)
        return
    await ws.accept(subprotocol=getattr(ws, "_hermes_ws_subprotocol", None))

    # Profile via query param, like /api/pty and /api/console: the provider
    # chain + API keys must resolve from the requesting profile's config, not
    # the dashboard's own — at resolve time AND in the synthesis thread. A
    # native grant's home owns the implicit selector (its explicit ones match it).
    profile = (ws.query_params.get("profile") or "").strip() or None
    grant = getattr(ws, "_hermes_native_grant", None)

    loop = asyncio.get_running_loop()

    def _resolve():
        from speech.synthesis.streaming import resolve_streaming_provider
        from tools.tts_tool import _get_provider, _load_tts_config, _resolve_max_text_length
        with grant_home_scope(grant), _config_profile_scope(profile):
            cfg = _load_tts_config()
            streamer = resolve_streaming_provider(cfg)
            cap = _resolve_max_text_length(_get_provider(cfg), cfg)
        return streamer, cap, cfg

    try:
        streamer, cap, cfg = await asyncio.to_thread(_resolve)
    except Exception:
        _log.exception("speak-stream provider resolution failed")
        streamer, cap, cfg = None, 0, {}
    if streamer is None:
        # Edge (the default) and every other non-chunked provider still have a
        # documented per-sentence path. type=fallback here is what makes Desktop
        # wait for the whole reply and POST it to /api/audio/speak.
        streamer = _SyncSentencePCMStreamer()

    # The start frame is deferred until the first PCM chunk (or end-of-speech):
    # the OpenAI-compatible streamer only learns the endpoint's real rate from
    # the response headers inside stream(), and the client opens its
    # AudioContext at whatever rate the start frame carries.
    start_sent = False

    async def _send_start():
        nonlocal start_sent
        if start_sent:
            return
        start_sent = True
        await ws.send_json(
            {"type": "start", "sample_rate": streamer.sample_rate, "channels": streamer.channels}
        )

    stop = threading.Event()
    produced_audio = False
    synthesis_failed = False
    synthesis_error = ""
    text_q: queue.Queue = queue.Queue()  # str deltas; None = end-of-text
    chunks: asyncio.Queue = asyncio.Queue()  # PCM out; None = synthesis done

    def _produce():
        # Every streamer re-resolves its API key on each stream() call (tts_streaming ->
        # resolve_provider_secret), so the whole synthesis body runs under the requesting
        # profile's scope, not only the resolve step above (else the launch profile's key).
        with grant_home_scope(grant), _config_profile_scope(profile):
            _synthesize()

    def _synthesize():
        nonlocal produced_audio, synthesis_failed, synthesis_error
        from speech.synthesis.streaming import SentenceChunker
        from speech.synthesis.text_normalize import _strip_markdown_for_tts

        chunker = SentenceChunker.from_config(cfg)  # the requesting profile's tts.streaming.min_len

        # The session stays open for a whole agent turn and no text arrives
        # during tool execution, so without an idle flush a narration line with
        # no trailing whitespace ("Let me check.") sits in the chunker until
        # end-of-turn. Mirror the CLI speaker pipeline: poll with a timeout and
        # flush when the producer goes idle — immediately when the buffer ends
        # on sentence punctuation, after a longer quiet spell otherwise.
        idle_poll_seconds = 0.5
        idle_polls_before_force_flush = 4  # ~2s of silence

        def _sentences():
            idle_polls = 0
            while not stop.is_set():
                try:
                    delta = text_q.get(timeout=idle_poll_seconds)
                except queue.Empty:
                    idle_polls += 1
                    buffered = chunker.buf.strip()
                    if not buffered or ("<think" in chunker.buf and "</think>" not in chunker.buf):
                        continue
                    if buffered.endswith((".", "!", "?", "…", ":")) or idle_polls >= idle_polls_before_force_flush:
                        yield from chunker.flush()
                    continue
                idle_polls = 0
                if delta is None:
                    yield from chunker.flush()
                    return
                yield from chunker.feed(delta)

        try:
            for sentence in _sentences():
                cleaned = _strip_markdown_for_tts(sentence)
                if not cleaned:
                    continue
                for piece in _split_text_for_speak_stream(cleaned, cap):
                    for chunk in streamer.stream(piece):
                        if stop.is_set():
                            return
                        produced_audio = True
                        loop.call_soon_threadsafe(chunks.put_nowait, chunk)
        except Exception as exc:
            _log.warning("speak-stream synthesis failed: %s", exc)
            synthesis_failed = True
            synthesis_error = client_error(exc)
        finally:
            loop.call_soon_threadsafe(chunks.put_nowait, None)

    threading.Thread(target=_produce, daemon=True).start()

    async def _pump_client():
        # Text frames feed synthesis; done ends the text; stop/disconnect
        # (or any unparseable frame) is barge-in.
        try:
            while True:
                frame = json.loads(await ws.receive_text())
                if frame.get("text"):
                    text_q.put(str(frame["text"]))
                if frame.get("stop"):
                    break
                if frame.get("done"):
                    text_q.put(None)
        except Exception:
            pass
        stop.set()
        text_q.put(None)  # unblock the producer

    pump = asyncio.ensure_future(_pump_client())
    try:
        while True:
            chunk = await chunks.get()
            if chunk is None:
                break
            await _send_start()
            await ws.send_bytes(chunk)
        if not stop.is_set():
            # Fallback is the last resort: sentence synthesis was asked for and
            # produced nothing. A normal edge reply has already streamed PCM.
            if synthesis_failed and not produced_audio:
                # The reason lets the client say why replies are unspoken (a rejected key).
                await ws.send_json({"type": "fallback", "error": synthesis_error})
            else:
                await _send_start()
                await ws.send_json({"type": "end"})
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        stop.set()
        text_q.put(None)
        pump.cancel()
        with contextlib.suppress(Exception):
            await ws.close()
