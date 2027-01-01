"""Resolve the active profile's STT/TTS config for CLIENT-DIRECT voice.

Single resolver behind ``GET /api/audio/voice-config``: the desktop skips the
audio relay hop by calling providers directly with the profile's own
credentials, resolved through the exact chains of ``speech.transcription.transcriber``
and ``tools.tts_tool`` so the client gets byte-for-byte what the gateway uses.
Rules: same trust boundary as every REST route (keys never logged, never hit
client disk); relay is the floor, not an error (server-host-only providers and
resolution failures return ``{"mode": "relay"}``); no new key stores.
Config gate: ``voice.client_direct`` (default ``true``).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Wire shapes the desktop knows how to speak. Anything else → relay.
#   openai-multipart : POST {base_url}/audio/transcriptions (multipart, Bearer)
#   xai-stt          : POST {base_url}/stt (multipart, Bearer, model, format=true)
#   elevenlabs-stt   : POST {base_url}/speech-to-text (multipart, xi-api-key)
#   openai-speech    : POST {base_url}/audio/speech (JSON, Bearer) → audio bytes
#   elevenlabs-tts   : POST {base_url}/text-to-speech/{voice_id} (JSON, xi-api-key)
STT_WIRE_OPENAI = "openai-multipart"
STT_WIRE_XAI = "xai-stt"
STT_WIRE_ELEVENLABS = "elevenlabs-stt"
TTS_WIRE_OPENAI = "openai-speech"
TTS_WIRE_ELEVENLABS = "elevenlabs-tts"


def _client_direct_enabled() -> bool:
    try:
        from hermes_cli.config import load_config
        from hermes_cli.config_read_errors import FailedConfigRead
        config = load_config()
        # A file that could not be read is served from an older copy or the defaults: what it
        # says about the switch is unknown, and relay always works.
        if isinstance(config, FailedConfigRead):
            return False
        voice_cfg = config.get("voice")
        if voice_cfg is None:
            voice_cfg = {}
        if not isinstance(voice_cfg, dict):
            return False
        value = voice_cfg.get("client_direct", True)
    except Exception:
        return False
    if value is None:  # ``client_direct:`` with nothing after it is an unset key: the default
        return True
    if isinstance(value, (bool, int)):  # YAML ``1`` / ``0`` are the switch written as a number
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return False


# The Nous managed audio gateway answers no CORS preflight (a renderer fetch is blocked) and its
# bearer is the profile's rotating Nous token: the host speaks and transcribes through it instead.
MANAGED_GATEWAY_RELAY = "nous managed gateway (server-side)"


def _relay(reason: str) -> dict[str, Any]:
    """A relay verdict that tells the client WHY, without secrets."""
    return {"mode": "relay", "reason": reason}


def _section(config: Any, provider: str) -> dict[str, Any]:
    """The provider's own sub-dict of an STT/TTS config, shape-guarded."""
    section = config.get(provider) if isinstance(config, dict) else None
    return section if isinstance(section, dict) else {}


def _direct(wire: str, provider: str, base_url: Any, api_key: str, model: Any, **extra: Any) -> dict[str, Any]:
    return {"mode": "direct", "wire": wire, "provider": provider, "base_url": base_url,
            "api_key": api_key, "model": model, **extra}


def stt_hallucination_filter() -> dict[str, Any]:
    """The Whisper-silence hallucination contract the relay path applies
    (``transcribe_recording`` → ``is_whisper_hallucination``), shipped to the
    client so a client-direct transcription agrees with a relayed one instead
    of submitting "thank you" on silence as a real turn."""
    from speech.voice_mode_transcript import (
        _HALLUCINATION_REPEAT_RE, WHISPER_HALLUCINATIONS, _load_voice_stop_phrases)

    # ``keep``: a configured stop phrase ("bye") is a command, never silence.
    return {"phrases": sorted(WHISPER_HALLUCINATIONS), "repeat_regex": _HALLUCINATION_REPEAT_RE.pattern,
            "keep": list(_load_voice_stop_phrases())}


def _deepinfra_model(section: dict[str, Any], kind: str) -> Optional[str]:
    """Configured model, else the first catalog model of ``kind`` (stt/tts)."""
    from hermes_cli.models import deepinfra_model_ids
    return section.get("model") or next(iter(deepinfra_model_ids(kind)), None)


# ── STT ──
# provider -> (env var, default-model attr on transcription_common, base_url).
# ``base_url`` is the env var that overrides the vendor's address, or a literal URL.
_STT_KEYED: dict[str, tuple[str, str, str]] = {
    "groq": ("GROQ_API_KEY", "DEFAULT_GROQ_STT_MODEL", "GROQ_BASE_URL"),
    "mistral": ("MISTRAL_API_KEY", "DEFAULT_MISTRAL_STT_MODEL", "https://api.mistral.ai/v1"),
}


def _resolve_stt_client_config() -> dict[str, Any]:
    from speech.transcription import settings as tc
    from speech.transcription import transcriber as tt

    stt_config = tt._load_stt_config()
    if not tt.is_stt_enabled(stt_config):
        return _relay("stt disabled")
    provider = tt._get_provider(stt_config)
    # Server-host-only: local whisper, the env-var command escape hatch,
    # declared command providers, and anything plugin-registered.
    if tt._is_local_stt_provider(provider):
        return _relay("local provider")
    if provider not in tc.BUILTIN_STT_PROVIDERS:
        return _relay("command/plugin provider")

    language = tt._resolve_stt_language(
        provider, stt_config, extra_keys=("language_code",) if provider == "elevenlabs" else ())
    section = _section(stt_config, provider)
    # Same deadline the gateway's own transcription client applies
    # (``stt.openai.timeout``; riders such as groq/deepinfra inherit it), so a
    # slow endpoint fails the Desktop's direct request instead of hanging it.
    timeout_s = tc._config_number(_section(stt_config, "openai"), "timeout", 60.0)

    def direct(wire: str, base_url: Any, api_key: str, model: Any, fields: dict[str, str]) -> dict[str, Any]:
        # ``extra_fields``: form fields the desktop sends as they are, built by the relay's own functions.
        # Only these models take several languages; the desktop sends any other hint as one code.
        hint = language if model in tc.OPENAI_LANGUAGE_LIST_MODELS else tc.single_language(language)
        # ``label``: the name the desktop's own STT errors give the provider (one source with the relay's).
        return _direct(wire, provider, base_url, api_key, model, language=hint, timeout_s=timeout_s, extra_fields=fields,
                       hallucination_filter=stt_hallucination_filter(), label=tc.stt_provider_label(provider))

    def env_base_url(env_var: str, default: str) -> str:
        from hermes_cli.config import get_env_value
        return str(section.get("base_url") or get_env_value(env_var) or default).strip().rstrip("/")

    # The relay's static ``stt.prompt``; Mistral's API has no such field.
    prompt = stt_config.get("prompt")
    prompt = tt._enforce_prompt_length_limit(prompt, provider) if isinstance(prompt, str) and prompt.strip() else None
    prompt_field = {"prompt": prompt} if prompt else {}

    if provider in _STT_KEYED:
        env_var, default_model, base = _STT_KEYED[provider]
        if provider == "mistral":
            from speech.transcription.cloud import _resolve_mistral_context_bias
            if _resolve_mistral_context_bias():
                return _relay("mistral context_bias (sent by the server)")
        api_key = tt._resolve_provider_key(env_var, provider)
        if not api_key:
            return _relay("no credentials")
        base_url = tc.env_base_url(base, tc.GROQ_BASE_URL) if provider == "groq" else base
        return direct(STT_WIRE_OPENAI, base_url, api_key,
                      tc.served_stt_model(provider, section.get("model") or getattr(tc, default_model), base_url),
                      {} if provider == "mistral" else prompt_field)
    if provider == "openai":
        # Covers the Nous-managed selection too: the resolver returns the user's
        # own gateway token + managed base URL — exactly what the client should use.
        try:
            api_key, base_url = tt._resolve_openai_audio_client_config()
        except ValueError as exc:
            return _relay(f"openai resolution failed: {exc}")
        if tc.is_managed_audio_gateway(base_url):
            return _relay(MANAGED_GATEWAY_RELAY)
        return direct(STT_WIRE_OPENAI, base_url, api_key,
                      tc.served_stt_model(provider, section.get("model") or tc.DEFAULT_STT_MODEL, base_url),
                      prompt_field)
    if provider == "xai":
        # API key only: an xAI OAuth bearer refreshes server-side mid-session and
        # would strand the client on the first 401.
        from hermes_cli.auth_xai import _xai_validate_inference_base_url
        from hermes_cli.config import get_env_value
        api_key = str(get_env_value("XAI_API_KEY") or "").strip()
        if not api_key:
            return _relay("xai oauth (server-managed) or no credentials")
        shared_base = _xai_validate_inference_base_url(
            str(get_env_value("HERMES_XAI_BASE_URL") or get_env_value("XAI_BASE_URL") or ""),
            fallback=tc.XAI_STT_BASE_URL, allow_grok_proxy=False)
        return direct(STT_WIRE_XAI, env_base_url("XAI_STT_BASE_URL", shared_base), api_key,
                      tc.normalize_xai_stt_model(section.get("model")),
                      tc.xai_request_fields(section, tc.single_language(language)))
    if provider == "elevenlabs":
        api_key = tt._resolve_provider_key("ELEVENLABS_API_KEY", "elevenlabs")
        if not api_key:
            return _relay("no credentials")
        # ElevenLabs keys this ``model_id``, not ``model``: the same key the relay path reads.
        return direct(STT_WIRE_ELEVENLABS, env_base_url("ELEVENLABS_STT_BASE_URL", tc.ELEVENLABS_STT_BASE_URL),
                      api_key, section.get("model_id") or tc.DEFAULT_ELEVENLABS_STT_MODEL,
                      tc.elevenlabs_request_fields(section))
    if provider == "deepinfra":
        api_key = tt._resolve_provider_key("DEEPINFRA_API_KEY", "deepinfra")
        if not api_key:
            return _relay("no credentials")
        from hermes_cli.models import deepinfra_base_url
        model = _deepinfra_model(section, "stt")
        if not model:
            return _relay("no deepinfra stt model")
        return direct(STT_WIRE_OPENAI, deepinfra_base_url(section), api_key, model, prompt_field)
    if provider == "mittwald":
        # Not in ``_STT_KEYED``: the base URL honours ``stt.mittwald.base_url`` and the
        # provider-wide MITTWALD_BASE_URL override, which that table's lookup skips.
        from tools.tool_backend_helpers import resolve_mittwald_api_key
        api_key = resolve_mittwald_api_key()
        if not api_key:
            return _relay("no credentials")
        base_url = env_base_url(
            "MITTWALD_STT_BASE_URL", tc.env_base_url("MITTWALD_BASE_URL", tc.MITTWALD_STT_BASE_URL))
        return direct(STT_WIRE_OPENAI, base_url, api_key,
                      section.get("model") or tc.DEFAULT_MITTWALD_STT_MODEL, prompt_field)
    return _relay(f"provider {provider!r} has no client wire")


# ── TTS ──
def _resolve_tts_client_config() -> dict[str, Any]:
    from tools import tts_tool as tts
    from speech.synthesis import openai_compatible as tts_tool_openai, openai_realtime, providers as tts_tool_providers

    tts_config = tts._load_tts_config()
    provider = tts._get_provider(tts_config)
    if provider not in tts.BUILTIN_TTS_PROVIDERS:
        return _relay("command/plugin provider")
    # The desktop's client-direct sentence cutter honours the same tts.streaming.min_len as
    # the gateway/CLI chunkers, so a short CJK opener is spoken alone on every surface.
    from speech.synthesis.streaming import SentenceChunker
    min_len = SentenceChunker.from_config(tts_config).min_len

    if provider == "openai":
        # Covers the direct-key, custom-base_url, and Nous-managed selections.
        try:
            api_key, base_url, is_managed = tts_tool_openai._resolve_openai_audio_client_config()
        except ValueError as exc:
            return _relay(f"openai resolution failed: {exc}")
        if is_managed:
            return _relay(MANAGED_GATEWAY_RELAY)
        oai = _section(tts_config, "openai")
        model = oai.get("model") or tts_tool_openai.DEFAULT_OPENAI_MODEL
        config_base = oai.get("base_url")
        base_url = config_base or base_url
        # The managed gateway only proxies MANAGED_OPENAI_TTS_MODELS — same
        # coercion text_to_speech applies server-side.
        if is_managed and not config_base and model not in tts_tool_openai.MANAGED_OPENAI_TTS_MODELS:
            model = tts_tool_openai.DEFAULT_OPENAI_MODEL
        if openai_realtime.realtime_model_for(model, api_key, base_url):
            return _relay("realtime speech is synthesized on the host")
        speed_default = tts_config.get("speed", 1.0) if isinstance(tts_config, dict) else 1.0
        try:
            speed = float(oai.get("speed", speed_default))
        except (TypeError, ValueError):
            speed = 1.0
        instructions = tts_tool_openai.openai_tts_instructions(oai, model)
        # A compatible server may stream PCM at another rate; the renderer plays it at this one
        # unless the response reports its own, as the server's streaming path does.
        rate = str(oai.get("pcm_sample_rate", "")).strip()
        return _direct(TTS_WIRE_OPENAI, "openai", base_url, api_key, model,
                       pcm_sample_rate=int(rate) if rate.isdigit() and int(rate) > 0 else None,
                       voice=oai.get("voice") or tts_tool_openai.default_openai_voice(
                           model, base_url, is_managed=is_managed and not config_base), speed=speed,
                       extra_body={**tts_tool_openai._openai_extra_body(oai),
                                   **({"instructions": instructions} if instructions else {})},
                       min_len=min_len)
    if provider == "elevenlabs":
        api_key = tts._resolve_provider_key("ELEVENLABS_API_KEY", "elevenlabs")
        if not api_key:
            return _relay("no credentials")
        el = _section(tts_config, "elevenlabs")
        return _direct(TTS_WIRE_ELEVENLABS, "elevenlabs",
                       str(el.get("base_url") or "https://api.elevenlabs.io/v1").rstrip("/"),
                       api_key, el.get("model_id") or tts_tool_providers.DEFAULT_ELEVENLABS_MODEL_ID,
                       voice=el.get("voice_id") or tts_tool_providers.DEFAULT_ELEVENLABS_VOICE_ID, speed=None,
                       min_len=min_len)
    if provider == "deepinfra":
        api_key = tts._resolve_provider_key("DEEPINFRA_API_KEY", "deepinfra")
        if not api_key:
            return _relay("no credentials")
        from hermes_cli.models import deepinfra_base_url
        di = _section(tts_config, "deepinfra")
        model = _deepinfra_model(di, "tts")
        if not model:
            return _relay("no deepinfra tts model")
        return _direct(TTS_WIRE_OPENAI, "deepinfra", deepinfra_base_url(di), api_key, model,
                       voice=di.get("voice") or "af_bella", speed=None, min_len=min_len)
    if provider == "mittwald":
        from hermes_cli.config import get_env_value
        from tools.tool_backend_helpers import resolve_mittwald_api_key
        api_key = resolve_mittwald_api_key()
        if not api_key:
            return _relay("no credentials")
        from speech.transcription.settings import MITTWALD_STT_BASE_URL
        mw = _section(tts_config, "mittwald")
        return _direct(TTS_WIRE_OPENAI, "mittwald",
                       str(mw.get("base_url") or get_env_value("MITTWALD_BASE_URL")
                           or MITTWALD_STT_BASE_URL).rstrip("/"), api_key,
                       mw.get("model") or tts_tool_openai.DEFAULT_MITTWALD_TTS_MODEL,
                       voice=mw.get("voice") or tts_tool_openai.DEFAULT_MITTWALD_TTS_VOICE, speed=None,
                       min_len=min_len,
                       # Word form, not ISO — the client forwards it verbatim.
                       language=tts_tool_openai._mittwald_tts_language(
                           mw.get("language") or tts_config.get("language")))
    # edge / minimax / xai / mistral / gemini / neutts / kittentts / piper: server-host-only
    # engines or wire shapes the desktop doesn't speak yet; the relay path serves them.
    return _relay(f"provider {provider!r} has no client wire")


def resolve_client_voice_config(client_direct: bool = True) -> dict[str, Any]:
    """Resolve both directions for the CURRENT profile scope.

    Callers scope the profile via ``hermes_constants.set_hermes_home_override``
    (the web server's ``_config_profile_scope``) before calling — identical to
    how ``/api/audio/transcribe`` scopes ``transcribe_recording``.
    ``client_direct=False`` is the serving surface's verdict (a browser tab):
    both directions relay and no key is resolved.
    """
    out: dict[str, Any] = {}
    if not client_direct:
        out = {"stt": _relay("browser surface"), "tts": _relay("browser surface")}
    elif not _client_direct_enabled():
        out = {"stt": _relay("voice.client_direct disabled"), "tts": _relay("voice.client_direct disabled")}
    else:
        for key, resolver in (("stt", _resolve_stt_client_config), ("tts", _resolve_tts_client_config)):
            try:
                out[key] = resolver()
            except Exception:
                logger.exception("client voice-config %s resolution failed", key.upper())
                out[key] = _relay("resolution error")
    # Live dictation always goes through the host's /api/audio/transcribe-stream socket (keys stay
    # server-side), independent of client_direct; the verdict above remains the blob fallback.
    # `streaming_conversation` is the same wire for Voice Chat, gated by voice.streaming_stt.
    # `preview` / `preview_conversation`: no wire, but the host re-transcribes the utterance for
    # display-only live words (speech/transcription/preview.py).
    from speech.transcription.preview import preview_available
    from speech.transcription.streaming import streaming_available
    # Direct speech uses renderer HTTP, so only a relay needs the host's TTS dependencies. A client
    # that relays a direct entry after all reads `relay_available`: whether this host can synthesize.
    from tools.tts_tool import check_tts_requirements
    host_field = "available"
    if out["tts"]["mode"] == "direct":
        out["tts"]["available"] = True
        host_field = "relay_available"
    try:
        out["tts"][host_field] = bool(check_tts_requirements())
    except Exception:
        logger.debug("TTS availability probe failed", exc_info=True)
    try:
        out["stt"]["streaming"] = streaming_available()
        out["stt"]["streaming_conversation"] = streaming_available(purpose="conversation")
        out["stt"]["preview"] = preview_available()
        out["stt"]["preview_conversation"] = preview_available(purpose="conversation")
    except Exception:
        logger.debug("live STT capability probe failed", exc_info=True)
    return out
