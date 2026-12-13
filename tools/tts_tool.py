#!/usr/bin/env python3
"""Text-to-speech tool: config resolution, built-in provider dispatch, output policy, registration.

Built-ins: Edge (free default), ElevenLabs, OpenAI, DeepInfra, MiniMax, Mistral, Gemini, xAI,
local NeuTTS / KittenTTS / Piper; plus ``type: command`` providers under ``tts.providers.<name>``
and plugin-registered ones. Output is Opus (.ogg) on voice-bubble platforms, MP3 elsewhere.
Sibling ``tts_tool_*`` modules hold backends/delivery/lifecycle; they read the seams defined
here (config, provider resolution, lazy SDK importers) through ``_origin()`` at call time.
"""

from __future__ import annotations

from pm import install_hint
import asyncio
import contextlib
import datetime
import importlib
import importlib.util
import json
import logging
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Any, List, Optional

import copy

from agent.file_safety import get_write_denied_error, is_write_approval_required
from hermes_constants import display_hermes_home, get_hermes_dir
from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER
from utils import is_truthy_value

if TYPE_CHECKING:
    from speech.command_provider import (  # noqa: TC004 -- loaded lazily via _ensure_speech_imports()
        BUILTIN_TTS_PROVIDERS, _configured_command_tts_output_path, _generate_command_tts,
        _get_command_tts_output_format, _is_command_tts_voice_compatible, _resolve_command_provider_config,
    )
    from speech.synthesis.delivery import (  # noqa: TC004 -- loaded lazily via _ensure_speech_imports()
        _resolve_max_text_length, _build_audio_delivery_files, _convert_to_opus, _remove_quietly,
        _repair_ogg_container, _resolve_audio_delivery_profile, _split_text_for_tts,
    )
    from speech.synthesis.providers import (  # noqa: TC004 -- loaded lazily via _ensure_speech_imports()
        _generate_edge_tts, _generate_elevenlabs, _generate_gemini_tts, _generate_minimax_tts,
        _generate_mistral_tts, _generate_xai_tts, _resolve_minimax_tts_runtime,
    )
    from speech.synthesis.local import (
        _generate_kittentts, _generate_neutts, _generate_piper_tts,
    )
    from speech.synthesis.plugins import (  # noqa: TC004 -- loaded lazily via _ensure_speech_imports()
        _dispatch_to_plugin_provider, _plugin_provider_is_available, _plugin_provider_is_voice_compatible,
    )
    from speech.synthesis.openai_compatible import (  # noqa: TC004 -- loaded lazily via _ensure_speech_imports()
        _generate_deepinfra_tts, _generate_openai_tts, _has_openai_audio_backend,
    )

logger = logging.getLogger(__name__)


def _resolve_provider_key(env_var: str, provider_id: str) -> str:
    """Resolve a TTS provider API key via the shared voice-key resolver (config > env/.env > pool)."""
    from tools.tool_backend_helpers import resolve_provider_secret
    return resolve_provider_secret(env_var, provider_id)


_SPEECH_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    **{n: ("speech.command_provider", n) for n in (
        "BUILTIN_TTS_PROVIDERS", "_configured_command_tts_output_path", "_generate_command_tts",
        "_get_command_tts_output_format", "_is_command_tts_voice_compatible", "_resolve_command_provider_config",
    )},
    **{n: ("speech.synthesis.delivery", n) for n in (
        "_resolve_max_text_length", "_build_audio_delivery_files", "_convert_to_opus", "_remove_quietly",
        "_repair_ogg_container", "_resolve_audio_delivery_profile", "_split_text_for_tts",
    )},
    **{n: ("speech.synthesis.providers", n) for n in (
        "_generate_edge_tts", "_generate_elevenlabs", "_generate_gemini_tts", "_generate_minimax_tts",
        "_generate_mistral_tts", "_generate_xai_tts", "_resolve_minimax_tts_runtime",
    )},
    **{n: ("speech.synthesis.local", n) for n in (
        "_generate_kittentts", "_generate_neutts", "_generate_piper_tts",
    )},
    **{n: ("speech.synthesis.plugins", n) for n in (
        "_dispatch_to_plugin_provider", "_plugin_provider_is_available", "_plugin_provider_is_voice_compatible",
    )},
    **{n: ("speech.synthesis.openai_compatible", n) for n in (
        "_generate_deepinfra_tts", "_generate_openai_tts", "_has_openai_audio_backend",
    )},
}
_SPEECH_LAZY_KEYS = frozenset(_SPEECH_LAZY_IMPORTS)


def _ensure_speech_imports() -> None:
    g = globals()
    if _SPEECH_LAZY_KEYS <= g.keys():
        return
    mods: dict[str, Any] = {}
    for sym, (mod_name, attr) in _SPEECH_LAZY_IMPORTS.items():
        if sym not in g:
            mod = mods.get(mod_name)
            if mod is None:
                mod = mods[mod_name] = importlib.import_module(mod_name)
            g.setdefault(sym, getattr(mod, attr))


def __getattr__(name: str) -> Any:
    spec = _SPEECH_LAZY_IMPORTS.get(name)
    if spec is not None:
        mod_name, attr = spec
        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _command_provider_config(provider: str, tts_config: dict[str, Any]) -> Optional[dict[str, Any]]:
    fn = globals().get("_resolve_command_provider_config")
    if fn is not None:
        return fn(provider, tts_config)
    providers = tts_config.get("providers")
    if not isinstance(providers, dict) or not providers:
        return None
    _ensure_speech_imports()
    return _resolve_command_provider_config(provider, tts_config)


# Providers whose SDK pm installs on first use: provider -> (pm extra, the credential it needs
# REGARDLESS of the install; an install cannot conjure a key; None = none). The install belongs to
# synthesis (``_select_builtin_engine`` and the command/streaming paths), never to a requirement
# check, so a missing-but-installable SDK counts as READY there.
_SDK_ON_DEMAND: dict[str, tuple[str, Optional[str]]] = {
    "edge": ("edge-tts", None),
    "elevenlabs": ("tts-premium", "ELEVENLABS_API_KEY"),
    "mistral": ("mistral", "MISTRAL_API_KEY")}

# --- Lazy SDK importers -- providers import only when used (headless boxes lack PortAudio etc.) ---
def _sdk_importer(module: str, attr: Optional[str] = None, feature: Optional[str] = None) -> Callable[[], Any]:
    """Lazy SDK importer: returns ``module`` (or ``module.attr``), raising ImportError when absent.

    ``feature`` names a ``pm.ensure_import`` extra to best-effort install first (users who enabled
    a provider in config.yaml never ran the post-setup hook); any failure there falls through so
    the raw import still raises cleanly. sounddevice also raises OSError without PortAudio."""
    def _import():
        if feature:
            with contextlib.suppress(Exception):
                from pm import ensure_import as _pm_ensure
                _pm_ensure(feature)
        mod = importlib.import_module(module)
        return getattr(mod, attr) if attr else mod
    _import.__name__ = f"_import_{module.split('.')[0]}"
    return _import


_import_edge_tts = _sdk_importer("edge_tts", feature=_SDK_ON_DEMAND["edge"][0])
_import_elevenlabs = _sdk_importer("elevenlabs.client", "ElevenLabs", feature=_SDK_ON_DEMAND["elevenlabs"][0])
_import_openai_client = _sdk_importer("openai", "OpenAI")
_import_mistral_client = _sdk_importer("mistralai.client", "Mistral", feature=_SDK_ON_DEMAND["mistral"][0])


class PortAudioInitError(OSError):
    """PortAudio is installed but ``Pa_Initialize()`` failed (no reachable audio backend)."""


def _import_sounddevice() -> Any:
    """sounddevice, raising OSError when PortAudio is missing OR cannot start.

    sounddevice runs ``Pa_Initialize()`` at import; with no reachable audio backend (headless box,
    no PulseAudio server) that raises ``PortAudioError``, a plain ``Exception``. Every audio probe
    catches ``(ImportError, OSError)``, so it is re-raised as :class:`PortAudioInitError`."""
    try:
        return importlib.import_module("sounddevice")
    except (ImportError, OSError):
        raise
    except Exception as exc:  # health: allow BLE001 -- PortAudioError subclasses Exception only
        raise PortAudioInitError(f"PortAudio could not be initialized: {exc}") from exc


_import_kittentts = _sdk_importer("kittentts", "KittenTTS")
_import_piper = _sdk_importer("piper", "PiperVoice")  # piper-tts wheels embed espeak-ng


def _importable(importer: Callable[[], Any]) -> bool:
    try:
        importer()
        return True
    except ImportError:
        return False


def _package_installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _check_neutts_available() -> bool: return _package_installed("neutts")
def _check_kittentts_available() -> bool: return _package_installed("kittentts")
def _check_piper_available() -> bool: return _package_installed("piper")


# --- Defaults / config ---
DEFAULT_PROVIDER = "edge"


def _default_output_dir() -> str:
    """The active profile's audio output dir, resolved per call: long-lived multi-profile runtimes
    (dashboard console, TUI/Desktop backend, cron, kanban workers) import this module once under the
    launch HERMES_HOME and later scope requests to another profile via
    ``hermes_constants.set_hermes_home_override()`` (#98749)."""
    return str(get_hermes_dir("cache/audio", "audio_cache"))


def _load_tts_config() -> dict[str, Any]:
    """Return the ``tts`` config section ({} when unavailable)."""
    try:
        from hermes_cli.config import _load_config_ro  # health: allow PLC0415 -- hermes_cli.config is optional for standalone tts_tool
        from hermes_cli.config_env_refs import clone_config_data  # health: allow PLC0415 -- hermes_cli.config_env_refs is optional for standalone tts_tool
        tts = _load_config_ro().get("tts")
        return clone_config_data(tts) if tts else {}
    except ImportError:
        logger.debug("hermes_cli.config not available, using default TTS config")
    except Exception as e:
        logger.warning("Failed to load TTS config: %s", e, exc_info=True)
    return {}


def _get_provider(tts_config: dict[str, Any]) -> str:
    """Configured provider or the free default (inference credentials never imply consent to paid
    speech); ``nous`` is serviced by the OpenAI path through the managed openai-audio gateway.
    Legacy ``use_gateway: true`` is that same managed selection whatever ``provider`` says, as
    ``read_selection`` and the Nous status read it: synthesis must take the route status shows."""
    if is_truthy_value(tts_config.get("use_gateway"), default=False):
        return "openai"
    provider = (tts_config.get("provider") or DEFAULT_PROVIDER).lower().strip()
    return "openai" if provider == NOUS_MANAGED_PROVIDER else provider


# Platforms whose native voice-bubble delivery requires Ogg/Opus (MP3 renders broken there).
OPUS_VOICE_PLATFORMS = frozenset({"telegram", "matrix", "whatsapp", "signal"})


def wants_opus_voice(platform: str) -> bool:
    """Native voice bubbles on *platform* need Ogg/Opus: core's set, or a plugin entry declaring ``opus_voice``."""
    if platform in OPUS_VOICE_PLATFORMS:
        return True
    from gateway.platform_registry import registered_trait
    return bool(registered_trait(platform, "opus_voice", False))

# MEDIA:<path> is a line-level gateway protocol. A filename containing an anchored media
# directive forges a second attachment whenever the path is echoed into the tool result
# (media_tag / file_path fields, error text): the collector scans producer output with a
# bare MEDIA: matcher and cannot tell a filename from a directive. Mirrors the collector's
# grammar (gateway.platforms.base.MEDIA_TAG_CLEANUP_RE): an anchored path OR a quoted payload,
# which the collector accepts with no anchor and no extension.
_MEDIA_DIRECTIVE_RE = re.compile(r"media:\s*[`'\"*_]*(?:[`'\"]|[a-z]:[/\\]|~?/)", re.IGNORECASE)

# Built-ins that emit Opus natively when asked for .ogg; the rest need ffmpeg for voice bubbles.
_NATIVE_OPUS_PROVIDERS = frozenset({"openai", "elevenlabs", "mistral", "gemini"})
_FFMPEG_OPUS_PROVIDERS = frozenset({"edge", "neutts", "minimax", "xai", "kittentts", "piper"})


# --- Built-in provider dispatch ---
# provider -> (availability predicate or None, log label, generator name, "package missing" error).
# Predicates/generator names resolve module globals at call time so test monkeypatches apply.
_BUILTIN_DISPATCH: dict[str, tuple] = {
    "elevenlabs": (lambda: _importable(_import_elevenlabs), "ElevenLabs", "_generate_elevenlabs",
                   "ElevenLabs provider selected but 'elevenlabs' package not installed. Run: "
                   f"{install_hint('tts-premium')}"),
    "openai": (lambda: _importable(_import_openai_client), "OpenAI TTS", "_generate_openai_tts",
               "OpenAI provider selected but 'openai' package not installed."),
    "deepinfra": (lambda: _importable(_import_openai_client), "DeepInfra TTS", "_generate_deepinfra_tts",
                  "DeepInfra TTS uses the 'openai' SDK but it isn't installed."),
    "minimax": (None, "MiniMax TTS", "_generate_minimax_tts", None),
    "xai": (None, "xAI TTS", "_generate_xai_tts", None),
    "mistral": (lambda: _importable(_import_mistral_client), "Mistral Voxtral TTS", "_generate_mistral_tts",
                "Mistral provider selected but 'mistralai' package not installed. "
                "Run `hermes setup` to install Mistral support."),
    "gemini": (None, "Google Gemini TTS", "_generate_gemini_tts", None),
    "neutts": (lambda: _check_neutts_available(), "NeuTTS (local)", "_generate_neutts",
               "NeuTTS provider selected but neutts is not installed. "
               "Run hermes setup tts and choose NeuTTS; espeak-ng is also required."),
    "kittentts": (lambda: _importable(_import_kittentts), "KittenTTS (local, ~25MB)", "_generate_kittentts",
                  "KittenTTS provider selected but 'kittentts' package not installed. "
                  "Run 'hermes setup tts' and choose KittenTTS."),
    "piper": (lambda: _importable(_import_piper), "Piper (local)", "_generate_piper_tts",
              "Piper provider selected but 'piper-tts' package not installed. "
              "Run 'hermes tools' and select Piper under TTS.")}


def _error_json(message: str) -> str:
    return json.dumps({"success": False, "error": message}, ensure_ascii=False)


def _run_edge_tts(text: str, file_str: str, tts_config: dict[str, Any]) -> None:
    """Run the async Edge generator from sync code (worker thread; direct run if that fails)."""
    _ensure_speech_imports()
    run = lambda: asyncio.run(_generate_edge_tts(text, file_str, tts_config))
    try:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(run).result(timeout=60)
    except RuntimeError:
        run()


def _select_builtin_engine(provider: str) -> tuple:
    """SDK check -> ``(engine, None)`` or ``(provider, error_json)``. Unknown names take the Edge
    default; without edge-tts NeuTTS is the fallback (engine != provider)."""
    entry = _BUILTIN_DISPATCH.get(provider)
    if entry is not None:
        available, _label, _generator, missing_error = entry
        return provider, (_error_json(missing_error) if available is not None and not available() else None)
    if _importable(_import_edge_tts):
        return provider, None  # Edge default; the reported provider stays as configured
    if _check_neutts_available():
        logger.info("Edge TTS not available, falling back to NeuTTS (local)...")
        return "neutts", None
    return provider, _error_json(
        "No TTS provider available. Enable Edge TTS with: "
        f"{install_hint('edge-tts')} "
        "or run 'hermes setup tts' and choose NeuTTS for local synthesis.")


def _synthesize_builtin(engine: str, text: str, file_str: str, tts_config: dict[str, Any], instructions: Optional[str]) -> None:
    """Run the already-selected built-in *engine*."""
    _ensure_speech_imports()
    entry = _BUILTIN_DISPATCH.get(engine)
    logger.info("Generating speech with %s...", entry[1] if entry else "Edge TTS")
    if entry is None:
        _run_edge_tts(text, file_str, tts_config)
    elif engine == "openai":
        _generate_openai_tts(text, file_str, tts_config, instructions=instructions)
    else:
        globals()[entry[2]](text, file_str, tts_config)


def _finalize_voice_delivery(
    file_str: str, provider: str, command_provider_config: Optional[dict[str, Any]], want_opus: bool,
) -> tuple:
    """Voice-bubble eligibility (Opus-converting when needed) -> ``(path, voice_compatible)``.

    Command/plugin providers are documents unless they opt in via ``voice_compatible``; native-Opus
    built-ins qualify when the platform wants Opus and they wrote .ogg; MP3/WAV built-ins are
    ffmpeg-converted only when the platform needs Opus."""
    _ensure_speech_imports()
    if command_provider_config is not None:
        opted_in = _is_command_tts_voice_compatible(command_provider_config)
    elif provider not in BUILTIN_TTS_PROVIDERS:
        opted_in = _plugin_provider_is_voice_compatible(provider)
    elif want_opus and provider in _FFMPEG_OPUS_PROVIDERS and not file_str.endswith(".ogg"):
        opus_path = _convert_to_opus(file_str)
        return (opus_path, True) if opus_path else (file_str, False)
    else:
        native = provider in _NATIVE_OPUS_PROVIDERS
        return file_str, native and want_opus and file_str.endswith(".ogg")
    if not opted_in:
        return file_str, False
    # Plugin-registered provider (issue #30398). Voice-bubble delivery opts in via
    # ``TTSProvider.voice_compatible`` (mirrors the command-provider opt-in). Plugins that already write
    # Opus skip the ffmpeg conversion.
    if not file_str.endswith(".ogg"):
        file_str = _convert_to_opus(file_str) or file_str
    return file_str, file_str.endswith(".ogg")


# --- Main tool function ---
def _apply_call_overrides(tts_config: dict[str, Any], speed: Optional[float]):
    """Apply per-call ``speed`` (clamped, on a shallow copy so the cached config isn't mutated) and
    resolve the provider name. ``tts.provider`` in config.yaml is the only backend selector
    (#90109): there is no per-call override, so a leaked platform hint cannot reroute speech to
    another vendor behind the operator's back."""
    if speed is not None:
        tts_config = {**tts_config, "speed": max(0.25, min(4.0, float(speed)))}
    return tts_config, _get_provider(tts_config)


# ElevenLabs voice ids are short alphanumeric tokens; anything else never reaches the URL path.
_ELEVENLABS_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9]{8,64}$")


def elevenlabs_voice_selection_active(tts_config: Optional[dict[str, Any]] = None) -> bool:
    """Whether the model may pick voices: built-in ElevenLabs is the configured provider (gates
    the ``voice_id`` and ``find_voices`` schema fields, so other providers see neither)."""
    tts_config = _load_tts_config() if tts_config is None else tts_config
    return (_get_provider(tts_config) == "elevenlabs"
            and _command_provider_config("elevenlabs", tts_config) is None)


def _apply_voice_override(tts_config: dict[str, Any], provider: str, voice_id: Optional[str]):
    """Per-call ElevenLabs ``voice_id`` on a copy of the config -> ``(tts_config, error_json)``.
    Ignored (logged) on any other provider: a schema cached before a provider switch may still
    send it, and it must not fail the speech."""
    voice_id = (voice_id or "").strip()
    if not voice_id:
        return tts_config, None
    if provider != "elevenlabs" or not elevenlabs_voice_selection_active(tts_config):
        logger.warning("Ignoring per-call TTS voice_id; tts.provider is %r", provider)
        return tts_config, None
    if not _ELEVENLABS_VOICE_ID_RE.match(voice_id):
        return tts_config, tool_error(
            f"Invalid ElevenLabs voice_id {voice_id!r}: use a voice_id returned by find_voices.",
            success=False)
    section = dict(tts_config.get("elevenlabs") or {})
    section["voice_id"] = voice_id
    return {**tts_config, "elevenlabs": section}, None


def _find_voices(find: Any) -> str:
    """``text_to_speech(find_voices=...)``: one page of ElevenLabs voices to pick a voice_id from."""
    if not isinstance(find, dict):
        return tool_error("find_voices must be an object, e.g. {\"query\": \"orc\"}", success=False)
    tts_config = _load_tts_config()
    if not elevenlabs_voice_selection_active(tts_config):
        return tool_error("find_voices needs tts.provider: elevenlabs", success=False)
    api_key = _resolve_provider_key("ELEVENLABS_API_KEY", "elevenlabs")
    if not api_key:
        return tool_error("ELEVENLABS_API_KEY not set. Get one at https://elevenlabs.io/", success=False)
    from tools.tts_elevenlabs_voices import search_voices
    return search_voices(find, tts_config, api_key)


def _session_platform() -> tuple:
    """``(platform, wants_opus)`` — platforms delivering voice bubbles only as Ogg/Opus want Opus."""
    from gateway.session_context import get_session_env
    platform = get_session_env("HERMES_SESSION_PLATFORM", "").lower()
    return platform, wants_opus_voice(platform)


def _resolve_output_base(
    output_path: Optional[str], provider: str, command_provider_config: Optional[dict[str, Any]], want_opus: bool,
) -> tuple:
    """Pick the output file -> ``(Path, None)`` or ``(None, error_json)``.

    A caller path is rejected on ``..`` traversal (bug or prompt-injection; absolute is fine) and
    on protected credential/system locations. Default ``<audio cache>/tts_<timestamp>.<ext>``: the
    command format, ``.ogg`` for native-Opus providers on Opus platforms, else ``.mp3``."""
    if command_provider_config is not None:
        _ensure_speech_imports()
    if output_path:
        from utils.path_safety import has_traversal_component, has_unsafe_path_chars
        if has_unsafe_path_chars(output_path):
            return None, _error_json(
                "output_path contains control characters or line separators; "
                "use a plain filesystem path")
        # Must precede the traversal/protected checks: their error text echoes the path,
        # and a MEDIA: substring in it would forge a delivery tag downstream.
        if _MEDIA_DIRECTIVE_RE.search(output_path):
            return None, _error_json(
                "output_path must not contain a media directive (MEDIA:<path>)")
        if has_traversal_component(output_path):
            return None, _error_json(
                f"output_path contains '..' traversal component: {output_path}. "
                "Use an absolute path or one relative to the current directory without '..'.")
        file_path = Path(output_path).expanduser()
        if command_provider_config is not None:
            file_path = _configured_command_tts_output_path(file_path, command_provider_config)
        # The denial's own class (outside HERMES_WRITE_SAFE_ROOT, a credential file, needs
        # approval): one "protected credential" message for all of them misled the caller.
        denied = get_write_denied_error(str(file_path), verb="TTS write")
        if denied is None and is_write_approval_required(str(file_path)):
            denied = (f"TTS write denied: '{file_path}' requires explicit approval. "
                      "Choose a normal audio output location.")
        if denied is not None:
            return None, _error_json(denied)
    else:
        if command_provider_config is not None:
            ext = _get_command_tts_output_format(command_provider_config)
        else:
            ext = "ogg" if want_opus and provider in _NATIVE_OPUS_PROVIDERS else "mp3"
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        file_path = Path(_default_output_dir()) / f"tts_{timestamp}.{ext}"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path, None


def _media_tag(paths: list[str], voice_compatible: bool) -> str:
    """``MEDIA:<path>`` lines; the ``[[audio_as_voice]]`` marker asks the platform for a voice bubble."""
    media_tag = "\n".join(f"MEDIA:{path}" for path in paths)
    return f"[[audio_as_voice]]\n{media_tag}" if voice_compatible else media_tag


def _tool_failure(prefix: str, provider: str, exc: BaseException) -> str:
    """Log and wrap a synthesis failure as the standard error envelope (traceback except for config errors)."""
    error_msg = f"{prefix} ({provider}): {exc}"
    logger.error("%s", error_msg, exc_info=not isinstance(exc, ValueError))
    return tool_error(error_msg, success=False)


def _text_to_speech_single(
    text: str, file_str: str, *, provider: str, tts_config: dict[str, Any],
    command_provider_config: Optional[dict[str, Any]], want_opus: bool, instructions: Optional[str],
) -> str:
    """Synthesize one provider-safe chunk into *file_str*; returns the result envelope.

    Command providers resolve BEFORE built-in dispatch, but built-in names short-circuit so
    ``tts.providers.openai.command`` can't shadow OpenAI. Plugins fire only for names that are
    neither; a None return falls through to built-in dispatch (unknown -> Edge default)."""
    _ensure_speech_imports()
    try:
        if command_provider_config is not None:
            logger.info("Generating speech with command TTS provider '%s'...", provider)
            file_str = _generate_command_tts(
                text, file_str, provider, command_provider_config, tts_config)
        # Plugin-registered TTS backend (issue #30398). Fires when the configured provider is neither a
        # built-in nor a command-type entry, AND a plugin is registered under that name. The walrus binds
        # `_plugin_path` only when the dispatcher returns a path (i.e. a plugin was actually found); a None
        # return falls through to the built-in elif chain so unknown names hit the Edge TTS default at the
        # bottom. The dispatcher itself enforces built-ins-always-win + command-wins-over-plugin
        # defensively.
        elif provider not in BUILTIN_TTS_PROVIDERS and (
            _plugin_path := _dispatch_to_plugin_provider(text, file_str, provider, tts_config)
        ) is not None:
            file_str = _plugin_path
        else:
            provider, error = _select_builtin_engine(provider)
            if error:
                return error
            _synthesize_builtin(provider, text, file_str, tts_config, instructions)
        if not os.path.exists(file_str) or os.path.getsize(file_str) == 0:
            return _error_json(f"TTS generation produced no output (provider: {provider})")

        # Sniff once for every provider: MP3/WAV bytes in a .ogg path render as 0-second bubbles.
        file_str = _repair_ogg_container(file_str)
        file_str, voice_compatible = _finalize_voice_delivery(
            file_str, provider, command_provider_config, want_opus)
        logger.info("TTS audio saved: %s (%s bytes, provider: %s)", file_str, f"{os.path.getsize(file_str):,}", provider)
        return json.dumps({
            "success": True, "file_path": file_str, "media_tag": _media_tag([file_str], voice_compatible),
            "provider": provider, "voice_compatible": voice_compatible,
        }, ensure_ascii=False)
    except ValueError as e:
        return _tool_failure("TTS configuration error", provider, e)
    except FileNotFoundError as e:
        return _tool_failure("TTS dependency missing", provider, e)
    except Exception as e:
        return _tool_failure("TTS generation failed", provider, e)


class _ChunkFailed(Exception):
    """One chunk's synthesis returned an error envelope; message is the final tool error text."""


def _synthesize_chunks(chunks: list[str], base_path: Path, generated_artifacts: set, **single_kwargs) -> tuple:
    """Synthesize chunks into ``<base>.chunkNNN<ext>`` (or ``base`` alone) -> ``(encoded_paths, results)``.

    Every touched path lands in *generated_artifacts* for the caller's sweep. Raises
    :class:`_ChunkFailed` on a reported failure, ``RuntimeError`` on garbage or missing audio."""
    provider = single_kwargs["provider"]
    encoded_paths: list[str] = []
    chunk_results: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        chunk_path = base_path
        if len(chunks) > 1:
            chunk_path = base_path.with_name(f"{base_path.stem}.chunk{index:03d}{base_path.suffix}")
        if os.path.lexists(chunk_path):
            # A file we didn't create: synthesize beside it so a failed attempt can neither truncate
            # nor sweep it; on success the delivery step os.replace()s the audio over it (overwrite).
            chunk_path = chunk_path.with_name(f".{chunk_path.stem}.{uuid.uuid4().hex}{chunk_path.suffix}")
        generated_artifacts.add(str(chunk_path))
        raw_result = _text_to_speech_single(chunk, str(chunk_path), **single_kwargs)
        try:
            chunk_result = json.loads(raw_result)
        except (json.JSONDecodeError, TypeError):
            raise RuntimeError(f"TTS chunk {index} returned invalid JSON: {str(raw_result)[:200]}")
        if not chunk_result.get("success"):
            error_msg = chunk_result.get("error", "unknown error")
            raise _ChunkFailed(f"TTS chunk {index} failed ({provider}): {error_msg}")
        actual_path = str(chunk_result.get("file_path") or chunk_path)
        if not os.path.isfile(actual_path) or os.path.getsize(actual_path) <= 0:
            raise RuntimeError(f"TTS chunk {index} produced no final audio: {actual_path}")
        generated_artifacts.add(actual_path)
        encoded_paths.append(actual_path)
        chunk_results.append(chunk_result)
    return encoded_paths, chunk_results


def text_to_speech_tool(
    text: str, output_path: Optional[str] = None, speed: Optional[float] = None,
    instructions: Optional[str] = None,
    voice_id: Optional[str] = None, find_voices: Optional[dict[str, Any]] = None) -> str:
    """Convert text to speech with long-form chunking; returns the JSON result envelope.

    Text is normalized, split into provider-safe chunks (never silently truncated), synthesized
    sequentially, then packed against the platform's upload limit: a failed combine keeps the
    separate valid files and no over-limit artifact is ever returned. ``find_voices`` (ElevenLabs
    only) searches voices instead of speaking."""
    if find_voices is not None:  # {} = browse with the defaults
        return _find_voices(find_voices)
    if not text or not text.strip():
        return tool_error("Text is required", success=False)
    try:  # shared cleaner: markdown, emoji, think blocks, verifier footer, units, newlines
        from speech.synthesis.text_normalize import prepare_spoken_text
        text = prepare_spoken_text(text, max_chars=None)
    except Exception:
        text = text.strip()
    if not text:
        return tool_error("Text is empty after TTS cleanup", success=False)
    _ensure_speech_imports()
    tts_config, provider = _apply_call_overrides(_load_tts_config(), speed)
    tts_config, error = _apply_voice_override(tts_config, provider, voice_id)
    if error:
        return error
    command_provider_config = _resolve_command_provider_config(provider, tts_config)
    max_len = _resolve_max_text_length(provider, tts_config)
    chunks = _split_text_for_tts(text, max_len)
    if not chunks:
        return tool_error("Text is required", success=False)
    if len(chunks) > 1:
        logger.info("TTS text for provider %s split into %d chunks (input=%d chars, cap=%d)",
                    provider, len(chunks), len(text), max_len)
    platform, want_opus = _session_platform()
    delivery_profile = _resolve_audio_delivery_profile(platform, tts_config)
    base_path, error = _resolve_output_base(
        output_path, provider, command_provider_config, want_opus)
    if error:
        return error
    generated_artifacts: set[str] = set()
    final_paths: list[str] = []
    try:
        encoded_paths, chunk_results = _synthesize_chunks(
            chunks, base_path, generated_artifacts, provider=provider, tts_config=tts_config,
            command_provider_config=command_provider_config, want_opus=want_opus,
            instructions=instructions)
        voice_compatible = bool(chunk_results) and all(bool(r.get("voice_compatible")) for r in chunk_results)
        delivery_base = base_path.with_suffix(Path(encoded_paths[0]).suffix)
        final_paths, combined_chunks = _build_audio_delivery_files(
            encoded_paths, str(delivery_base), delivery_profile, voice_compatible=voice_compatible)
        for path in final_paths:
            logger.info("TTS audio saved: %s (%s bytes, provider: %s)", path, f"{os.path.getsize(path):,}", provider)
        return json.dumps({
            "success": True, "file_path": final_paths[0], "file_paths": final_paths,
            "media_tag": _media_tag(final_paths, voice_compatible),
            "provider": chunk_results[0].get("provider", provider), "voice_compatible": voice_compatible,
            "chunk_count": len(chunks), "delivery_file_count": len(final_paths),
            "combined_chunks": bool(combined_chunks),
            "delivery_profile": {
                "platform": delivery_profile.platform, "max_file_bytes": delivery_profile.max_file_bytes,
                "target_file_bytes": delivery_profile.target_file_bytes},
        }, ensure_ascii=False)
    except _ChunkFailed as exc:
        return tool_error(str(exc), success=False)
    except ValueError as exc:
        return _tool_failure("TTS delivery error", provider, exc)
    except Exception as exc:
        return _tool_failure("TTS long-form generation failed", provider, exc)
    finally:
        final_absolute = {os.path.abspath(path) for path in final_paths}
        for artifact in generated_artifacts:
            if os.path.abspath(artifact) not in final_absolute:
                _remove_quietly(artifact)


# --- check_fn ---
def _minimax_requirements() -> bool:
    _ensure_speech_imports()
    try:
        _resolve_minimax_tts_runtime(_load_tts_config())
        return True
    except ValueError:
        return False


def _xai_requirements() -> bool:
    try:
        from hermes_cli.auth_xai import resolve_xai_http_credentials  # health: allow PLC0415 -- inside the try: an auth failure reads as xAI unavailable
        # Same ordering as _generate_xai_tts / XAIStreamer: an explicit key wins over the
        # subscription OAuth bearer (which 403s on metered /v1/tts) — never touch the OAuth
        # pool for an availability probe when a key is configured. See #87045, #113727.
        return bool(resolve_xai_http_credentials(prefer_api_key=True).get("api_key"))
    except Exception:
        return False


# Must mirror text_to_speech_tool dispatch: unrelated cloud credentials never make the Edge
# default usable, and an explicit provider is checked on its own.
#
# PASSIVE ONLY: every entry answers from availability/credentials and never installs. The SDK
# importers (`_import_edge_tts`/`_import_elevenlabs`/`_import_mistral_client`) call
# ``pm.ensure_import`` on import, so reaching them from here turned ``check_tts_requirements``
# — the ``text_to_speech`` tool's ``check_fn`` — into an installer that ran during every tool
# listing.
_BUILTIN_REQUIREMENTS: dict[str, Callable[[], bool]] = {
    "edge": lambda: _pm_extra_available(_SDK_ON_DEMAND["edge"][0]) or _check_neutts_available(),
    "elevenlabs": lambda: _pm_extra_available(_SDK_ON_DEMAND["elevenlabs"][0]) and bool(_resolve_provider_key("ELEVENLABS_API_KEY", "elevenlabs")),
    "openai": lambda: _package_installed("openai") and (_ensure_speech_imports() or True) and _has_openai_audio_backend(),
    "deepinfra": lambda: _package_installed("openai") and bool(_resolve_provider_key("DEEPINFRA_API_KEY", "deepinfra")),
    "minimax": _minimax_requirements,
    "xai": _xai_requirements,
    "gemini": lambda: bool(_resolve_provider_key("GEMINI_API_KEY", "gemini") or _resolve_provider_key("GOOGLE_API_KEY", "gemini")),
    "mistral": lambda: _pm_extra_available(_SDK_ON_DEMAND["mistral"][0]) and bool(_resolve_provider_key("MISTRAL_API_KEY", "mistral")),
    "neutts": lambda: _check_neutts_available(),
    "kittentts": lambda: _check_kittentts_available(),
    "piper": lambda: _check_piper_available()}


def _pm_extra_available(extra: str) -> bool:
    """Whether the extra's anchor is importable, by pm's own answer for it.

    Not ``find_spec`` on a hand-written module name: ``pm.extras`` owns the extra→anchor table and
    counts a module already in ``sys.modules`` as installed, which is how every other feature in
    the tree reports availability.
    """
    try:
        from pm.extras import available
    except Exception:
        return False
    return bool(available(extra))


def _ready_after_first_use_install(provider: str) -> bool:
    """True when the SDK is absent but pm may install it at first synthesis AND this machine
    could actually get it (platform gate open) AND the provider's own credential is present.
    Installs nothing itself."""
    if provider not in _SDK_ON_DEMAND:
        return False
    feature, key_env = _SDK_ON_DEMAND[provider]
    if key_env and not _resolve_provider_key(key_env, provider):
        return False
    try:
        from pm.install import lazy_installs_allowed
        from pm.extras import extra_supported
    except Exception:
        return False
    return extra_supported(feature) and bool(lazy_installs_allowed())


def check_tts_requirements() -> bool:
    """Return whether the explicitly resolved TTS provider can run — now, or after the
    first-use SDK install that synthesis performs. This is the ``text_to_speech`` tool's
    ``check_fn``, so it runs on every tool listing and must never install."""
    tts_config = _load_tts_config()
    provider = _get_provider(tts_config)
    if _command_provider_config(provider, tts_config) is not None:
        return True
    check = _BUILTIN_REQUIREMENTS.get(provider)
    if check is not None:
        return bool(check()) or _ready_after_first_use_install(provider)
    _ensure_speech_imports()
    return _plugin_provider_is_available(provider)


# --- Registry ---
from tools.registry import registry, tool_error

def _output_path_description(home: str) -> str:
    return f"Optional custom file path to save the audio. Defaults to {home}/audio_cache/<timestamp>.mp3"


def _tts_schema_overrides() -> dict:
    """The ElevenLabs voice-selection surface, only while ElevenLabs is the configured provider."""
    params = copy.deepcopy(TTS_SCHEMA["parameters"])
    if not elevenlabs_voice_selection_active():
        return {"parameters": params}
    from tools.tts_elevenlabs_voices import FIND_VOICES_SCHEMA
    params["properties"]["voice_id"] = {
        "type": "string",
        "description": ("ElevenLabs voice for this audio (a voice_id from find_voices). "
                        "Omit to use the user's configured voice.")}
    params["properties"]["find_voices"] = copy.deepcopy(FIND_VOICES_SCHEMA)
    params["required"] = []  # a find_voices call carries no text
    return {"parameters": params, "description": TTS_SCHEMA["description"].replace(
        _CONFIGURED_VOICE_SENTENCE, _ELEVENLABS_VOICE_SENTENCE)}


_CONFIGURED_VOICE_SENTENCE = "Voice and provider are user-configured (built-in providers like edge/openai or custom command providers under tts.providers.<name>), not model-selected."
_ELEVENLABS_VOICE_SENTENCE = "The provider is user-configured (ElevenLabs); pick a voice per call with voice_id, found with find_voices (one character per voice, e.g. for game NPCs)."

TTS_SCHEMA: dict[str, Any] = {
    "name": "text_to_speech",
    "description": "Convert text to speech audio. Returns a MEDIA: path that the platform delivers as native audio. Compatible providers render as a voice bubble on Telegram; otherwise audio is sent as a regular attachment. In CLI mode, saves to ~/voice-memos/. " + _CONFIGURED_VOICE_SENTENCE,
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text to convert to speech. Provider-specific per-request character caps apply automatically (OpenAI 4096, xAI 15000, MiniMax 10000, ElevenLabs 5k-40k depending on model); longer input is split into ordered chunks without silent truncation."
            },
            "output_path": {
                "type": "string",
                "description": _output_path_description("the profile HERMES_HOME")
            },
            "speed": {
                "type": "number",
                "description": "Playback speed multiplier. 1.0 = normal, 0.5 = very slow (language learning), 2.0 = fast. Overrides the speed configured in config.yaml.",
                "minimum": 0.25,
                "maximum": 4.0,
            },
            "instructions": {
                "type": "string",
                "description": (
                    "Optional voice-design guidance: tone, emotion, pacing, accent, "
                    "whispering, impressions (e.g. 'Speak in a cheerful, excited whisper'). "
                    "Forwarded to the OpenAI backend (gpt-4o-mini-tts and OpenAI-compatible "
                    "voice-design servers). Silently ignored by backends that don't support it."
                )
            }
        },
        "required": ["text"]
    }
}

registry.register(
    name="text_to_speech",
    toolset="tts",
    schema=TTS_SCHEMA,
    handler=lambda args, **kw: text_to_speech_tool(
        text=args.get("text", ""),
        **{k: args.get(k) for k in ("output_path", "speed", "instructions", "voice_id", "find_voices")}),
    check_fn=check_tts_requirements,
    emoji="🔊",
    compat_args=("voice_id", "find_voices"),  # advertised per provider; find_voices needs no text
    dynamic_schema_overrides=_tts_schema_overrides)
