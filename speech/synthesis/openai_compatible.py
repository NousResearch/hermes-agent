"""OpenAI-compatible TTS backends for ``tools.tts_tool``: OpenAI, DeepInfra and mittwald.

Also owns the managed-gateway (Nous portal ``openai-audio`` proxy) route selection that
decides where the OpenAI client points. Seams defined on the origin module (``_load_tts_config``,
``_import_openai_client``, ``_resolve_provider_key``, ``_generate_openai_tts``) are resolved
through :func:`_origin` at call time.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Dict, Optional
from urllib.parse import urljoin, urlparse

from tools.managed_tool_gateway import resolve_managed_tool_gateway
from tools.tool_backend_helpers import (
    NOUS_MANAGED_PROVIDER, managed_nous_tools_enabled, nous_tool_gateway_unavailable_message,
    read_selection, resolve_mittwald_api_key, resolve_openai_audio_api_key, selection_error)
from speech.synthesis import nous_speech, openai_realtime
from speech.synthesis.delivery import _origin, _section, _wrap_pcm_as_wav, _write_wav_bytes_as
from speech.synthesis.providers import _tts_response_format_from_path

logger = logging.getLogger("tools.tts_tool")

DEFAULT_OPENAI_MODEL = "gpt-4o-mini-tts"
# Speech models the managed Nous audio gateway serves (it bills a model only when NAS has a priced
# rule for it, so anything else fails closed). Others are coerced to DEFAULT_OPENAI_MODEL.
MANAGED_OPENAI_TTS_MODELS = frozenset({"gpt-4o-mini-tts", "tts-1", "tts-1-hd"})
# An unset ``tts.openai.voice`` resolves per model and endpoint (default_openai_voice): marin is
# OpenAI's newest voice but only gpt-*-tts at OpenAI itself (or the Nous gateway) has it.
DEFAULT_OPENAI_VOICE = "marin"
# The voice every OpenAI voice set has: tts-1, tts-1-hd and OpenAI-compatible servers.
PORTABLE_OPENAI_VOICE = "alloy"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
# DeepInfra base URL is resolved via hermes_cli.models.deepinfra_base_url (shared).
DEFAULT_DEEPINFRA_TTS_VOICE = "default"

# mittwald AI Hosting — Qwen3-TTS. ``voice`` is mandatory (no server-side default) and
# ``language`` takes a word form, not an ISO code ("de" is rejected with HTTP 400).
DEFAULT_MITTWALD_TTS_MODEL = "Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_MITTWALD_TTS_VOICE = "ryan"
MITTWALD_TTS_VOICES = (
    "aiden", "dylan", "eric", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian")
MITTWALD_TTS_LANGUAGES = (
    "Auto", "Beijing_Dialect", "Chinese", "English", "French", "German", "Italian", "Japanese",
    "Korean", "Portuguese", "Russian", "Sichuan_Dialect", "Spanish")
# ISO-639-1 -> the word form the endpoint expects. Anything else (including an already
# spelled-out language) is passed through unchanged rather than guessed at.
_MITTWALD_TTS_LANGUAGE_BY_ISO: dict[str, str] = {
    "zh": "Chinese", "en": "English", "fr": "French", "de": "German", "it": "Italian",
    "ja": "Japanese", "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "es": "Spanish"}
# Lower-cased word form -> its documented spelling, so a config value only differing in case
# still reaches the endpoint in the spelling it accepts.
_MITTWALD_TTS_LANGUAGE_BY_WORD: dict[str, str] = {
    language.lower(): language for language in MITTWALD_TTS_LANGUAGES}


def _mittwald_tts_language(value: Any) -> Optional[str]:
    """Word form for the ``language`` field, or None when nothing is configured.

    ISO-639-1 codes are translated; a word form is matched case-insensitively against the
    supported set and normalised to its documented spelling. Anything else is sent as-is
    (and rejected with HTTP 400 by the endpoint), with a warning naming the valid values.
    """
    text = str(value or "").strip()
    if not text:
        return None
    mapped = _MITTWALD_TTS_LANGUAGE_BY_ISO.get(text.lower())
    if mapped:
        return mapped
    canonical = _MITTWALD_TTS_LANGUAGE_BY_WORD.get(text.lower())
    if canonical:
        return canonical
    logger.warning("TTS: mittwald does not accept language %r; supported values are %s",
                   text, ", ".join(MITTWALD_TTS_LANGUAGES))
    return text


def _managed_openai_audio_route() -> Optional[tuple]:
    gateway = resolve_managed_tool_gateway("openai-audio")
    if gateway is None:
        return None
    return gateway.nous_user_token, urljoin(f"{gateway.gateway_origin.rstrip('/')}/", "v1"), True


def _resolve_openai_audio_client_config() -> tuple[str, str, bool]:
    """``(api_key, base_url, is_managed)`` for the OpenAI audio client (``is_managed`` = the restricted
    Nous proxy, so callers coerce the request). Strict on the stored ``tts`` selection: ``"nous"``
    → managed ONLY (error if unavailable); any other → direct credentials ONLY (``tts.openai.api_key``
    then ``VOICE_TOOLS_OPENAI_KEY``/``OPENAI_API_KEY``); unset → config key → env key → managed."""
    origin = _origin()
    openai_cfg = _section(origin._load_tts_config(), "openai")
    selected = read_selection("tts")
    if selected == NOUS_MANAGED_PROVIDER:
        route = _managed_openai_audio_route()
        if route is None:
            raise ValueError(selection_error(
                "tts", NOUS_MANAGED_PROVIDER,
                "the Nous Tool Gateway is not available (not entitled or unreachable)"))
        return route
    direct_api_key = openai_cfg.get("api_key") or resolve_openai_audio_api_key()
    if direct_api_key:
        return direct_api_key, openai_cfg.get("base_url") or DEFAULT_OPENAI_BASE_URL, False
    if selected is not None:
        raise ValueError(selection_error(
            "tts", selected,
            "neither tts.openai.api_key in config nor VOICE_TOOLS_OPENAI_KEY/OPENAI_API_KEY is set",
        ))
    route = _managed_openai_audio_route()
    if route is None:
        message = "Neither tts.openai.api_key in config nor VOICE_TOOLS_OPENAI_KEY/OPENAI_API_KEY is set"
        if managed_nous_tools_enabled():
            message += ". " + nous_tool_gateway_unavailable_message("managed OpenAI audio for TTS")
        raise ValueError(message)
    return route


def _has_openai_audio_backend() -> bool:
    """Return True when the selected OpenAI audio route is usable."""
    try:
        _resolve_openai_audio_client_config()
        return True
    except ValueError:
        return False


def _openai_extra_body(oai_config: dict[str, Any]) -> dict[str, Any]:
    """Optional ``tts.openai`` fields OpenAI-compatible servers read from the JSON body: ``language``
    (sent as ``lang_code``) and ``consent_attestation`` (cloned voices). Unset keys are omitted so
    the official API and strict servers never see unknown fields."""
    extra_body: dict[str, Any] = {}
    if oai_config.get("language"):
        extra_body["lang_code"] = oai_config["language"]
    if oai_config.get("consent_attestation"):
        extra_body["consent_attestation"] = oai_config["consent_attestation"]
    return extra_body


# The model family that reads ``instructions`` (tone, pace). tts-1 does not, and a compatible server
# with its own model names may reject an unknown field, so the configured default stays off there.
_INSTRUCTED_TTS_MODEL = re.compile(r"^gpt-.*tts", re.IGNORECASE)


def default_openai_voice(model: str, base_url: Optional[str], *, is_managed: bool = False) -> str:
    """The voice an unset ``tts.openai.voice`` speaks in: marin for gpt-*-tts and gpt-realtime-* on OpenAI
    itself or the Nous gateway (``is_managed``, its own URL), alloy for tts-1/tts-1-hd and any other server."""
    official = is_managed or urlparse(base_url or DEFAULT_OPENAI_BASE_URL).hostname == "api.openai.com"
    has_marin = _INSTRUCTED_TTS_MODEL.match(str(model or "")) or str(model or "").startswith("gpt-realtime")
    return DEFAULT_OPENAI_VOICE if official and has_marin else PORTABLE_OPENAI_VOICE


def openai_tts_instructions(oai_config: dict[str, Any], model: str) -> str:
    """``tts.openai.instructions`` when ``model`` reads it, else ``""``."""
    text = str(oai_config.get("instructions") or "").strip()
    return text if text and _INSTRUCTED_TTS_MODEL.match(str(model or "")) else ""


def _is_response_format_rejection(exc: Exception) -> bool:
    """True when a speech.create() error is a backend rejecting response_format.

    Several self-hosted OpenAI-compatible speech servers (Speaches/Kokoro,
    etc.) implement only ``mp3``/``wav``/``flac``/``pcm`` and 4xx a request for
    ``response_format="opus"`` outright — ``{"type": "literal_error", "loc":
    ["body", "response_format"], ...}`` with HTTP 400/422 — before any audio
    bytes exist. The post-synthesis ``_repair_ogg_container`` hook only helps
    backends that *ignore* the parameter and write playable bytes; a rejection
    never reaches it. This predicate is intentionally narrow so unrelated
    4xx errors still propagate.
    """
    status = getattr(exc, "status_code", None)
    if status not in (400, 422):
        return False
    return "response_format" in str(exc)


def _openai_speech_create_with_format_fallback(client, create_kwargs: dict[str, Any]):
    """Call ``audio.speech.create``; on an *opus* rejection, retry mp3.

    Native opus is always requested first (from a ``.ogg`` target), so backends
    that support it are unaffected. When the backend rejects opus, we retry
    exactly once as ``mp3`` — a format the OpenAI speech API contract
    guarantees — and let the downstream ``_repair_ogg_container`` step transcode
    those mp3 bytes into a real Ogg/Opus container. The retry carries a fresh
    idempotency key because it is a distinct request.

    The fallback is deliberately limited to ``opus``: ``_repair_ogg_container``
    only rewrites ``.ogg`` outputs, so retrying a rejected ``wav``/``flac``/
    ``pcm`` request as mp3 would leave mp3 bytes mislabeled under the requested
    extension. Those rejections propagate unchanged (#73470 review).
    """
    try:
        return client.audio.speech.create(**create_kwargs)
    except Exception as exc:
        requested = create_kwargs.get("response_format")
        if requested != "opus" or not _is_response_format_rejection(exc):
            raise
        logger.warning(
            "TTS backend rejected response_format=%r — retrying as 'mp3' "
            "(the .ogg container is rebuilt post-synthesis).",
            requested,
        )
        retry_kwargs = dict(create_kwargs, response_format="mp3")
        retry_kwargs["extra_headers"] = {"x-idempotency-key": str(uuid.uuid4())}
        return client.audio.speech.create(**retry_kwargs)


def _generate_openai_tts(
    text: str, output_path: str, tts_config: dict[str, Any], *, api_key: Optional[str] = None,
    base_url: Optional[str] = None, model: Optional[str] = None, voice: Optional[str] = None,
    speed: Optional[float] = None, instructions: Optional[str] = None,
    extra_body: Optional[dict[str, Any]] = None) -> str:
    """Generate audio via the OpenAI ``audio.speech.create`` SDK shape.

    Explicit kwargs let OpenAI-compatible backends (DeepInfra) supply credentials/model/voice
    and skip the managed-gateway resolution; otherwise the OpenAI auth chain and ``tts.openai``
    (speed falling back to ``tts.speed``) apply. ``instructions`` is forwarded only when truthy
    so ``tts-1`` and strict OpenAI-compatible servers that reject unknown kwargs are unaffected.
    ``extra_body`` replaces the ``tts.openai.language`` -> ``lang_code`` default for backends
    that spell the language field differently (mittwald)."""
    fallback_base: Optional[str] = None
    is_managed = False
    explicit_base_url = base_url is not None
    # tts.openai.instructions belongs to tts.openai's own model, not to a caller-chosen one (DeepInfra).
    configured_model = model is None
    if api_key is None:
        api_key, fallback_base, is_managed = _resolve_openai_audio_client_config()
    oai_config = _section(tts_config, "openai")
    if model is None:
        model = oai_config.get("model", DEFAULT_OPENAI_MODEL)
    config_base_url = oai_config.get("base_url")
    if base_url is None:  # config override beats the auth-chain fallback; explicit arg wins
        base_url = config_base_url or fallback_base or DEFAULT_OPENAI_BASE_URL
    if speed is None:
        speed_default = tts_config.get("speed", 1.0) if isinstance(tts_config, dict) else 1.0
        speed = float(oai_config.get("speed", speed_default))
    # The managed gateway only serves MANAGED_OPENAI_TTS_MODELS; coerce any other model
    # unless the user redirected base_url to their own endpoint.
    if is_managed and not explicit_base_url and not config_base_url and model not in MANAGED_OPENAI_TTS_MODELS:
        logger.warning(
            "TTS: managed OpenAI audio gateway does not support model %r; "
            "falling back to %s. Set VOICE_TOOLS_OPENAI_KEY or OPENAI_API_KEY "
            "to use %r directly.",
            model, DEFAULT_OPENAI_MODEL, model)
        model = DEFAULT_OPENAI_MODEL
    on_gateway = is_managed and not explicit_base_url and not config_base_url
    if voice is None:
        voice = oai_config.get("voice") or default_openai_voice(model, base_url, is_managed=on_gateway)
    create_kwargs: dict[str, Any] = {
        "model": model, "voice": voice, "input": text,
        "response_format": _tts_response_format_from_path(output_path),
        "extra_headers": {"x-idempotency-key": str(uuid.uuid4())}}
    if speed != 1.0:
        create_kwargs["speed"] = max(0.25, min(4.0, speed))
    instructions = instructions or (openai_tts_instructions(oai_config, model) if configured_model else "")
    if instructions:
        create_kwargs["instructions"] = instructions
    if extra_body is None:
        extra_body = _openai_extra_body(oai_config)
    if extra_body:
        create_kwargs["extra_body"] = dict(extra_body)

    def speak_realtime(realtime_model: str) -> str:
        pcm = b"".join(openai_realtime.stream_realtime_pcm(
            text, api_key=api_key, base_url=base_url, model=realtime_model, voice=voice, speed=speed,
            instructions=instructions or str(oai_config.get("instructions") or "").strip()))
        return _write_wav_bytes_as(_wrap_pcm_as_wav(pcm, openai_realtime.REALTIME_SAMPLE_RATE), output_path)

    if on_gateway and nous_speech.has_moved(model):
        return nous_speech.write_speech(text, output_path, voice)
    if realtime_model := openai_realtime.realtime_model_for(model, api_key, base_url):
        return speak_realtime(realtime_model)
    client = _origin()._import_openai_client()(api_key=api_key, base_url=base_url)
    try:
        _openai_speech_create_with_format_fallback(client, create_kwargs).stream_to_file(output_path)
        return output_path
    except Exception as exc:
        if on_gateway and nous_speech.note_refused(exc, model):
            return nous_speech.write_speech(text, output_path, voice)
        if not openai_realtime.note_retired(exc, model, api_key, base_url):
            raise
        return speak_realtime(openai_realtime.REALTIME_SPEECH_MODEL)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def _generate_deepinfra_tts(text: str, output_path: str, tts_config: dict[str, Any]) -> str:
    """Resolve DeepInfra credentials/model (live ``hermes_cli.models`` catalog, no hardcoded ids), then
    delegate to the OpenAI-compatible handler."""
    api_key = _origin()._resolve_provider_key("DEEPINFRA_API_KEY", "deepinfra")
    if not api_key:
        raise ValueError("DEEPINFRA_API_KEY not set. Run `hermes setup` to configure, or set the env var directly.")
    di_config = _section(tts_config, "deepinfra")
    from hermes_cli.models import deepinfra_base_url, deepinfra_model_ids
    model = di_config.get("model")
    if not isinstance(model, str) or not model.strip():
        candidates = deepinfra_model_ids("tts")
        if not candidates:
            raise ValueError(
                "No DeepInfra TTS model available. Pin one in config.yaml "
                "under tts.deepinfra.model, or check connectivity to "
                "api.deepinfra.com so the live catalog can be fetched.")
        model = candidates[0]
    return _origin()._generate_openai_tts(
        text, output_path, tts_config, api_key=api_key, base_url=deepinfra_base_url(di_config),
        model=model, voice=di_config.get("voice", DEFAULT_DEEPINFRA_TTS_VOICE),
        speed=float(di_config.get("speed", tts_config.get("speed", 1.0))))


def _generate_mittwald_tts(text: str, output_path: str, tts_config: dict[str, Any]) -> str:
    """Generate audio via mittwald AI Hosting (Qwen3-TTS), then delegate to the OpenAI-compatible handler."""
    origin = _origin()
    api_key = resolve_mittwald_api_key()
    if not api_key:
        raise ValueError("MITTWALD_LLM_API_KEY not set. Run `hermes setup` to configure, or set the env var directly.")
    mw_config = _section(tts_config, "mittwald")
    from hermes_cli.config import get_env_value
    from speech.transcription.settings import MITTWALD_STT_BASE_URL
    base_url = str(
        mw_config.get("base_url") or get_env_value("MITTWALD_BASE_URL") or MITTWALD_STT_BASE_URL
    ).strip().rstrip("/")
    language = _mittwald_tts_language(
        mw_config.get("language") or (tts_config.get("language") if isinstance(tts_config, dict) else None))
    return origin._generate_openai_tts(
        text, output_path, tts_config, api_key=api_key, base_url=base_url,
        model=mw_config.get("model") or DEFAULT_MITTWALD_TTS_MODEL,
        voice=mw_config.get("voice") or DEFAULT_MITTWALD_TTS_VOICE,
        speed=float(mw_config.get("speed", tts_config.get("speed", 1.0))),
        instructions=mw_config.get("instructions") or None,
        # {} (not None) so the shared handler cannot fall back to tts.openai.language/lang_code,
        # which this endpoint rejects.
        extra_body={"language": language} if language else {})
