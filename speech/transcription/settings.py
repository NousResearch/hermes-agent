"""Constants, result envelopes and tiny config readers shared by every STT module."""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Any, Dict, Optional

from speech.command_provider import _get_provider_section as _get_stt_section
from speech.transcription.languages import language_codes, single_language
from utils import base_url_host_matches, is_truthy_value

# Log-record parity with the origin module.
logger = logging.getLogger("speech.transcription.transcriber")

DEFAULT_PROVIDER = "local"
TINYASR_MODEL = "tinyasr"
DEFAULT_LOCAL_MODEL = TINYASR_MODEL
# What Whisper runs when no Whisper size was chosen: a language TinyASR lacks, or a whisper CLI.
DEFAULT_WHISPER_MODEL = "base"
DEFAULT_LOCAL_STT_LANGUAGE = "en"
DEFAULT_STT_MODEL = os.getenv("STT_OPENAI_MODEL", "whisper-1")
DEFAULT_GROQ_STT_MODEL = os.getenv("STT_GROQ_MODEL", "whisper-large-v3-turbo")
DEFAULT_MISTRAL_STT_MODEL = os.getenv("STT_MISTRAL_MODEL", "voxtral-mini-latest")
DEFAULT_ELEVENLABS_STT_MODEL = os.getenv("STT_ELEVENLABS_MODEL", "scribe_v2")
DEFAULT_GEMINI_STT_MODEL = "gemini-transcribe-1"
# Seconds for one STT HTTP request; shared by the OpenAI-SDK path and the QQ adapter so a
# self-hosted model's cold start is not cut off at the old fixed 30s (#112939).
DEFAULT_STT_TIMEOUT = 60.0
# /v1/stt's server default moved from grok-voice-transcribe-1.0 to 2.0 between Sep 17 and
# Sep 21 2026 and 1.0 is slated for retirement; naming the model keeps the wire deterministic
# and lets STT_XAI_MODEL / stt.xai.model pin 1.0 for a rollback.
XAI_STT_MODEL_ENV = "STT_XAI_MODEL"
LEGACY_XAI_STT_MODEL = "grok-stt"
LOCAL_STT_COMMAND_ENV = "HERMES_LOCAL_STT_COMMAND"
LOCAL_STT_LANGUAGE_ENV = "HERMES_LOCAL_STT_LANGUAGE"
COMMON_LOCAL_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")

# The vendors' own addresses. The env overrides are read per request, next to the key (``env_base_url``).
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
XAI_STT_BASE_URL = "https://api.x.ai/v1"
ELEVENLABS_STT_BASE_URL = "https://api.elevenlabs.io/v1"
GEMINI_STT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"  # stt.gemini.base_url overrides
# DeepInfra STT base URL is resolved via hermes_cli.models.deepinfra_base_url (shared).

SUPPORTED_FORMATS = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm", ".ogg", ".oga", ".opus", ".aac", ".flac", ".caf"}
LOCAL_NATIVE_AUDIO_FORMATS = {".wav", ".aiff", ".aif"}
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB

# Per-provider model catalogs keyed by ``stt.<provider>`` section, default first. This one table
# feeds the `hermes tools` picker, the dashboard selects and the auto-correction sets below.
# DeepInfra has no static list: its picker reads the live catalog.
STT_MODEL_CATALOG = {
    "local": [TINYASR_MODEL, "base", "tiny", "small", "medium", "large-v3", "turbo"],
    "groq": ["whisper-large-v3-turbo", "whisper-large-v3"],
    "openai": ["whisper-1", "gpt-4o-mini-transcribe", "gpt-4o-transcribe", "gpt-transcribe"],
    "mistral": ["voxtral-mini-latest", "voxtral-mini-2602"],
    "xai": ["grok-voice-transcribe-2.0", "grok-voice-transcribe-1.0"],
    "elevenlabs": ["scribe_v2", "scribe_v1"],
    "gemini": ["gemini-transcribe-1"]}
# ElevenLabs historically uses ``model_id`` instead of ``model``.
STT_MODEL_CONFIG_KEY = {"elevenlabs": "model_id"}

# Known model sets for auto-correction. Groq shut distil-whisper-large-v3-en down on
# 2025-08-23 (console.groq.com/docs/deprecations); a config still naming it is remapped.
OPENAI_MODELS = frozenset(STT_MODEL_CATALOG["openai"])
GROQ_MODELS = frozenset(STT_MODEL_CATALOG["groq"])
RETIRED_GROQ_MODELS = frozenset({"distil-whisper-large-v3-en"})
# OpenAI models that take a ``languages`` list, one code per item, instead of a single ``language``.
OPENAI_LANGUAGE_LIST_MODELS = frozenset({"gpt-transcribe", "gpt-live-transcribe"})
# OpenAI shuts these down on 2027-02-26 and names ``gpt-transcribe`` as the replacement
# (developers.openai.com/api/docs/deprecations). They keep being used until OpenAI refuses them.
RETIRING_OPENAI_MODELS = frozenset({"whisper-1", "gpt-4o-mini-transcribe", "gpt-4o-transcribe"})
OPENAI_SUCCESSOR_MODEL = "gpt-transcribe"

# Providers with native handlers. ``agent.transcription_registry`` rejects plugins registering
# under these names, and the dispatcher short-circuits them before command/plugin lookup.
# Each built-in STT provider and the one name users see for it: the Speech-to-Text picker rows
# (``hermes tools``, the desktop Voice settings) and every transcription error, on the relay and the
# desktop's client-direct path (``speech.voice.client_config`` ships the label), use it.
BUILTIN_STT_LABELS = {
    "local": "Local transcription", "local_command": "Local command", "groq": "Groq", "openai": "OpenAI",
    "mistral": "Mistral Voxtral", "xai": "xAI", "elevenlabs": "ElevenLabs Scribe", "deepinfra": "DeepInfra",
    "gemini": "Google Gemini"}
BUILTIN_STT_PROVIDERS = frozenset(BUILTIN_STT_LABELS)


def stt_provider_label(provider: str) -> str:
    """The name users see for an STT provider: a built-in's label, a plugin's registered
    ``display_name``, else the configured name as written."""
    key = str(provider or "").strip().lower()
    if key in BUILTIN_STT_LABELS:
        return BUILTIN_STT_LABELS[key]
    # get_provider is exported into the registry module at import (ProviderRegistry.export).
    from agent.transcription_registry import get_provider  # ty: ignore[missing-module-member]  # health: allow PLC0415 -- the registry imports this module
    registered = get_provider(key) if key else None
    return str(getattr(registered, "display_name", "") or provider)


# Built-in providers that upload audio to a remote API.
CLOUD_STT_PROVIDERS = frozenset(BUILTIN_STT_PROVIDERS - {"local", "local_command"})


def _error_result(error: str, **extra: Any) -> dict[str, Any]:
    """Standard failure envelope shared by every provider and validator."""
    return {"success": False, "transcript": "", "error": error, **extra}


class STTResponseError(ValueError):
    """A provider answered with a structured object carrying no transcript text.

    Raised by ``_extract_transcript_text`` when an SDK object or JSON body reports an
    ``error`` (or neither ``text`` nor ``error``) instead of a usable transcript. The
    message is the provider's own, so the STT failure paths surface it verbatim rather
    than stringifying the response object into its repr (#78098)."""


def normalize_xai_stt_model(model: Any) -> str:
    """Return a valid xAI STT model: blank or Hermes' old ``grok-stt`` alias -> ``STT_XAI_MODEL`` (read
    per call, so a profile's env applies), else the catalog default."""
    value = str(model or "").strip()
    if not value or value == LEGACY_XAI_STT_MODEL:
        return os.getenv(XAI_STT_MODEL_ENV, "").strip() or STT_MODEL_CATALOG["xai"][0]
    return value


def _ok_result(
    transcript: str, provider: str, *, language: object = None, language_probability: object = None,
) -> dict[str, Any]:
    """Success envelope. ``language`` is the provider's own code and ``language_probability`` how sure it was
    when it DETECTED that language; each key is present only when the provider reported it."""
    heard = {"language": language, "language_probability": language_probability}
    return {"success": True, "transcript": transcript, "provider": provider,
            **{key: value for key, value in heard.items() if value is not None}}


def _lazy_ensure_quietly(extra: str) -> None:
    """Best-effort ``pm.ensure_import(extra)``; failures are swallowed.
    Installs are gated by ``security.allow_lazy_installs`` inside pm."""
    try:
        import pm
        pm.ensure_import(extra)
    except Exception:
        pass


def _process_error_detail(exc: subprocess.CalledProcessError) -> str:
    """stderr > stdout > str(exc) for a failed helper binary."""
    for output in (exc.stderr, exc.stdout):
        if isinstance(output, bytes):
            detail = output.decode("utf-8", errors="replace").strip()
        else:
            detail = str(output or "").strip()
        if detail:
            return detail
    return str(exc)


def _log_prompt_unsupported(label: str) -> None:
    logger.debug("%s does not support transcription prompts — proceeding without the prompt.", label)


def openai_language_fields(model: str, language: Optional[str]) -> dict[str, Any]:
    """The request field carrying a language hint to *model*: every language named, or the only one."""
    if model in OPENAI_LANGUAGE_LIST_MODELS:
        return {"languages": codes} if (codes := language_codes(language)) else {}
    return {"language": code} if (code := single_language(language)) else {}


def elevenlabs_request_fields(cfg: dict[str, Any]) -> dict[str, str]:
    """The ``stt.elevenlabs`` switches as form fields, for the relay and the desktop's direct request alike.
    Always sent: ElevenLabs labels noises ("[clicking]") when ``tag_audio_events`` is missing."""
    return {key: str(is_truthy_value(cfg.get(key, False))).lower() for key in ("tag_audio_events", "diarize")}


def xai_request_fields(cfg: dict[str, Any], language: Optional[str]) -> dict[str, str]:
    """The ``stt.xai`` switches as form fields, for the relay and the desktop's direct request alike.
    ``format`` (inverse text normalization) requires ``language``; /v1/stt answers HTTP 400
    "Field 'language' is required when 'format' is true" otherwise, so with stt.language ""
    (auto-detect) the flag is dropped instead of failing every transcription."""
    flags = ((("format", True),) if language else ()) + (("diarize", False),)
    return {flag: "true" for flag, default in flags if is_truthy_value(cfg.get(flag, default))}


def env_base_url(env_var: str, default: str) -> str:
    """The address override in *env_var* right now, else *default*. Read by the key's own resolver, so a key
    added to a running process, or another profile's key, is never sent to an address it does not belong to."""
    from tools.tool_backend_helpers import resolve_provider_secret
    return resolve_provider_secret(env_var, "") or default


def is_managed_audio_gateway(base_url: Any) -> bool:
    """Is *base_url* the Nous gateway, which passes speech on to OpenAI?"""
    from tools.managed_tool_gateway import build_vendor_gateway_url
    return str(base_url or "").rstrip("/").startswith(build_vendor_gateway_url("openai-audio").rstrip("/"))


def serves_openai_models(base_url: Optional[str]) -> bool:
    """OpenAI itself or the Nous gateway to it, never someone's own OpenAI-compatible server."""
    return (base_url_host_matches(base_url or OPENAI_BASE_URL, "api.openai.com")
            or is_managed_audio_gateway(base_url))


def served_stt_model(provider: str, model: str, base_url: Optional[str]) -> str:
    """*model*, or the provider's default when *model* belongs to the other vendor or was shut down.
    Behind ``openai`` may be someone's own server, which can serve any name: replaced only for OpenAI itself and
    the Nous gateway to it."""
    if provider == "groq":
        foreign, default = OPENAI_MODELS, DEFAULT_GROQ_STT_MODEL
    elif provider == "openai" and serves_openai_models(base_url):
        foreign, default = GROQ_MODELS, DEFAULT_STT_MODEL
    else:
        return model
    if model not in foreign | RETIRED_GROQ_MODELS:
        return model
    logger.info("Model %s not available on %s, using %s", model, stt_provider_label(provider), default)
    return default


def _config_number(cfg: dict[str, Any], key: str, default, cast=float):
    """Read ``cfg[key]`` through *cast*, falling back to *default* on bad values."""
    try:
        return cast(cfg.get(key, default))
    except (TypeError, ValueError):
        return default
