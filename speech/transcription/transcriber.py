#!/usr/bin/env python3
"""Speech-to-text transcription used by the gateway for voice messages.

Built-in providers: local (TinyASR, the free default, or a Whisper size the user picked), local_command, groq, openai
(also serves the managed ``nous`` selection), mistral, xai, elevenlabs, deepinfra, gemini; plus
user-declared command providers and plugin providers. ``transcribe_audio(path)`` returns
``{"success", "transcript", "error"?, "provider"?, "language"?, "language_probability"?}``. This module owns provider resolution,
the dispatcher and the cached local model + idle-unload state; backends live in
``transcription_{common,audio,local,cloud,command}``.
"""

import contextvars
import logging
import os
import shutil
import threading
import time
import importlib.util as _ilu
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Dict, Any

from hermes_cli.config_version_stamp import without_seeded_nous_stt, without_seeded_whisper
from tools.tool_backend_helpers import read_selection
from utils import is_truthy_value
from speech.transcription.settings import (
    BUILTIN_STT_PROVIDERS, CLOUD_STT_PROVIDERS, DEFAULT_ELEVENLABS_STT_MODEL, DEFAULT_GEMINI_STT_MODEL,
    DEFAULT_GROQ_STT_MODEL, DEFAULT_LOCAL_MODEL, DEFAULT_MISTRAL_STT_MODEL, DEFAULT_PROVIDER,
    DEFAULT_STT_MODEL, LOCAL_STT_COMMAND_ENV, LOCAL_STT_LANGUAGE_ENV, TINYASR_MODEL,
    normalize_xai_stt_model, _error_result, _get_stt_section, _ok_result)
from speech.transcription.languages import single_language
from speech.transcription.audio import (
    _convert_caf_to_wav, _prepare_audio_for_transcription, _trim_silence_for_cloud_stt,
    _validate_audio_file, _validate_audio_source_file)
from speech.transcription.chunking import exceeds_upload_limit, transcribe_oversized, upload_limit
from speech.transcription.local import (
    _get_idle_unload_seconds, _has_local_command, _join_confident_segments,
    _load_local_whisper_model, _normalize_local_model, cuda_failure_falls_back_to_cpu, keep_faulted_model,
    mark_cuda_unusable, refuse_faulted_model,
    _normalize_local_stt_language, _transcribe_local_command, _try_lazy_install_stt,
    _whisper_model, build_local_transcribe_kwargs, lazy_install_failure)
from speech.transcription import speech_check, tinyasr, whisper_cpp
# The ``_transcribe_<provider>`` handlers are looked up in this module's globals by _dispatch_stt_provider.
from speech.transcription.cloud import (
    _has_xai_stt_credentials, _normalize_openai_model, _resolve_openai_audio_client_config, _transcribe_deepinfra,
    _transcribe_elevenlabs, _transcribe_gemini, _transcribe_groq, _transcribe_mistral, _transcribe_openai,
    _transcribe_xai)
from speech.transcription.command import (
    _apply_pre_transcription_hook, _dispatch_to_plugin_provider, _enforce_prompt_length_limit,
    _resolve_command_stt_provider_config, _transcribe_command_stt, _unregistered_stt_provider_error)

logger = logging.getLogger(__name__)


def _resolve_provider_key(env_var: str, provider_id: str) -> str:
    """STT API key via the shared voice-key resolver (config > env/.env > credential pool); resolved per call."""
    from tools.tool_backend_helpers import resolve_provider_secret
    return resolve_provider_secret(env_var, provider_id)


def _safe_find_spec(module_name: str) -> bool:
    try:
        return _ilu.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return module_name in globals() or module_name in os.sys.modules


_HAS_FASTER_WHISPER, _HAS_OPENAI, _HAS_MISTRAL, _HAS_PILK = map(
    _safe_find_spec, ("faster_whisper", "openai", "mistralai", "pilk"))

# Local model singleton; the lock guards check-then-load against concurrent voice messages.
_local_model: Optional[object] = None
_local_model_name: Optional[str] = None
# See #24767.
_local_model_lock = threading.Lock()

# Idle unload: one daemon thread releases the model (hundreds of MB of RAM/VRAM) after a
# configurable idle period, then exits; the next voice message reloads and restarts it.
# _idle_unload_mgmt_lock serializes the start check so no duplicate watchers spawn.
_last_transcription_time: float = 0.0
_idle_unload_thread: Optional[threading.Thread] = None
_idle_unload_stop = threading.Event()
_idle_unload_mgmt_lock = threading.Lock()
# (context, fallback timeout) of the last caller that loaded or used the model: whose profile's
# stt.local.unload_after_idle_seconds the watcher applies. Guarded by _idle_unload_mgmt_lock.
_idle_unload_policy: tuple[contextvars.Context, int] = (contextvars.copy_context(), 0)
_IDLE_UNLOAD_CHECK_INTERVAL = 30  # seconds between idle checks


# ---- Config helpers -----------------------------------------------------
def runtime_stt_config(stt: dict) -> dict:
    """*stt* as this machine runs it, old defaults a migration has yet to unset left out. A seeded Whisper `base` stays while Whisper is installed and TinyASR
    can neither run nor be installed. Never save the result, or that fallback becomes a choice."""
    effective = without_seeded_whisper(stt)
    local = without_seeded_nous_stt(effective)
    if local is not effective:
        return local  # only where TinyASR takes over
    if effective is stt or not _HAS_FASTER_WHISPER:
        return effective
    try:
        # A missing local command never installs an engine on first use.
        available = tinyasr.engine_path() is not None or (
            tinyasr.installable() and stt.get("provider") != "local_command")
    except Exception:  # health: allow BLE001 -- a failed engine lookup must not discard the user's settings
        logger.debug("TinyASR lookup failed", exc_info=True)
        return stt
    return effective if available else stt


def _load_stt_config() -> dict:
    """Load the ``stt`` section from user config, falling back to defaults."""
    try:
        from hermes_cli.config import load_config
        return runtime_stt_config(load_config().get("stt") or {})
    except Exception:
        return {}


def is_stt_enabled(stt_config: Optional[dict] = None) -> bool:
    cfg = _load_stt_config() if stt_config is None else stt_config
    return is_truthy_value(cfg.get("enabled", True), default=True)


def _resolve_stt_language(
    provider_key: str, stt_config: Optional[dict[str, Any]] = None, *, extra_keys: tuple = ()
) -> Optional[str]:
    """Language hint for an STT provider, first non-empty wins (never ""): ``stt.<provider>.language``
    (plus *extra_keys* aliases, e.g. ``language_code``) > ``stt.language`` > ``HERMES_LOCAL_STT_LANGUAGE``
    env > None (provider auto-detects)."""
    if stt_config is None:
        stt_config = _load_stt_config()
    provider_cfg = _get_stt_section(stt_config, provider_key)
    candidates = [provider_cfg.get(key) for key in ("language", *extra_keys)]
    if isinstance(stt_config, dict):
        candidates.append(stt_config.get("language"))
    candidates.append(os.getenv(LOCAL_STT_LANGUAGE_ENV))
    return next((c.strip() for c in candidates if isinstance(c, str) and c.strip()), None)


def _openai_audio_unavailable_reason() -> Optional[str]:
    """None when OpenAI audio has usable credentials (config, env, or managed gateway); else the reason."""
    try:
        # Resolve directly instead of via the boolean probe: the probe flattens
        # _resolve_openai_audio_client_config's selection-specific ValueError into False, so a managed
        # openai-audio gateway outage would be logged as a generic "no API key" hint (#93045).
        _resolve_openai_audio_client_config()
        return None
    except ValueError as exc:
        return str(exc)


def _nous_stt_ready() -> bool:
    """Passive: is this profile signed in to a Nous account entitled to managed speech-to-text?
    The check every managed voice route shares (``nous_route_readiness``: no refresh, no request);
    fails closed."""
    # health: allow PLC0415 -- the gateway module pulls in auth; only resolution asks
    from tools.managed_tool_gateway import nous_route_readiness
    try:
        return nous_route_readiness("openai-audio").ready
    except Exception:  # an unreadable account is "not signed in": the free local default runs
        logger.debug("Nous account unreadable for STT resolution", exc_info=True)
        return False


def _is_local_stt_provider(provider: str) -> bool:
    """Whether *provider* is exempt from Hermes's remote upload cap."""
    return (provider or "").lower().strip() in {"local", "local_command"}


# ---- Provider resolution ------------------------------------------------
def _has_key(env_var: str, provider: str, *, needs_openai: bool = False, needs_mistral: bool = False):
    """Availability probe factory: optional SDK flag AND a resolvable API key."""
    def probe() -> bool:
        sdk_ok = (not needs_openai or _HAS_OPENAI) and (not needs_mistral or _HAS_MISTRAL)
        return sdk_ok and bool(_resolve_provider_key(env_var, provider))
    return probe


def _resolve_explicit_openai() -> str:
    if not _HAS_OPENAI:
        logger.warning("STT provider 'openai' configured but no API key available")
        return "none"
    # Resolved directly so a managed openai-audio gateway outage is logged with its real reason.
    reason = _openai_audio_unavailable_reason()
    if reason is None:
        return "openai"
    logger.warning("STT provider 'openai' configured but unavailable: %s", reason)
    return "none"


def _uses_tinyasr(stt_config: dict[str, Any]) -> bool:
    """Is TinyASR the engine for this config? Not when the user chose a Whisper size, or a language
    TinyASR cannot write (Whisper takes those)."""
    model = _normalize_local_model(_get_stt_section(stt_config, "local").get("model"))
    return model == TINYASR_MODEL and tinyasr.covers(stt_config)


def _detect_local_backend(stt_config: Optional[dict[str, Any]] = None) -> Optional[str]:
    """The user's own command > the engine their local model needs > a whisper CLI; None when none is installed.

    Resolution only — it must never install. Asking a status probe to resolve the provider used
    to run a full dependency sync here (``_try_lazy_install_stt`` → ``pm.ensure_import``) under
    the per-install lock, so ``wake.status`` and ``/voice status`` could hold a sibling profile's
    backend off its port for the length of a venv rebuild. A missing engine reports unavailable;
    the install happens on first transcription, in ``_transcribe_local``."""
    if _uses_tinyasr(_load_stt_config() if stt_config is None else stt_config):
        if os.getenv(LOCAL_STT_COMMAND_ENV, "").strip():
            return "local_command"
        if tinyasr.engine_path() is not None:
            return "local"
    elif _HAS_FASTER_WHISPER:
        return "local"
    return "local_command" if _has_local_command() else None


def _resolve_explicit_local() -> str:
    backend = _detect_local_backend()
    if not backend:
        logger.warning("STT provider 'local' configured but unavailable "
                       "(run `hermes tools` or set HERMES_LOCAL_STT_COMMAND)")
    return backend or "none"


def _resolve_explicit_local_command() -> str:
    if _has_local_command():
        return "local_command"
    if _detect_local_backend() == "local":
        logger.info("Local STT command unavailable, using the local model")
        return "local"
    logger.warning("STT provider 'local_command' configured but unavailable")
    return "none"


_has_groq_key = _has_key("GROQ_API_KEY", "groq", needs_openai=True)
_has_mistral_key = _has_key("MISTRAL_API_KEY", "mistral", needs_mistral=True)
_has_elevenlabs_key = _has_key("ELEVENLABS_API_KEY", "elevenlabs")
_has_deepinfra_key = _has_key("DEEPINFRA_API_KEY", "deepinfra", needs_openai=True)

# Where a user fixes an unready selection. Reasons stay one short sentence pair: Desktop shows a
# transcription failure's reason whole only when it fits a toast (store/notifications.ts).
_SETUP_HINT = "Set it up in this agent's Voice settings or with `hermes tools`."
LOCAL_STT_NOT_INSTALLED = f"Local transcription can't run: its engine is not installed. {_SETUP_HINT}"


def _local_stt_unavailable() -> str:
    """Why local transcription can't run: a failed on-demand install's own reason (e.g. it installed but
    needs a restart) when there is one, else the not-installed hint."""
    reason = lazy_install_failure()
    return f"Local transcription couldn't be set up: {reason}" if reason else LOCAL_STT_NOT_INSTALLED

def _has_gemini_key() -> bool:
    return bool(_resolve_provider_key("GEMINI_API_KEY", "gemini") or _resolve_provider_key("GOOGLE_API_KEY", "gemini"))

# Cloud providers run only when EXPLICITLY picked (autodetect never bills an API key):
#   name -> (selection probe, reason shown when the pick can't run). openai has its own resolver.
_CLOUD_PROVIDER_SPECS = {
    "groq": (_has_groq_key, f"Groq speech-to-text needs GROQ_API_KEY. {_SETUP_HINT}"),
    "openai": (None, None),
    "mistral": (_has_mistral_key,
                f"Mistral speech-to-text needs MISTRAL_API_KEY (and the mistralai package). {_SETUP_HINT}"),
    "xai": (_has_xai_stt_credentials, f"xAI speech-to-text needs an xAI sign-in or XAI_API_KEY. {_SETUP_HINT}"),
    "elevenlabs": (_has_elevenlabs_key, f"ElevenLabs speech-to-text needs ELEVENLABS_API_KEY. {_SETUP_HINT}"),
    "deepinfra": (_has_deepinfra_key, f"DeepInfra speech-to-text needs DEEPINFRA_API_KEY. {_SETUP_HINT}"),
    "gemini": (_has_gemini_key, f"Gemini speech-to-text needs GEMINI_API_KEY or GOOGLE_API_KEY. {_SETUP_HINT}")}

# Explicit selections whose resolution is more than a probe + warning.
_EXPLICIT_RESOLVERS = {
    "local": _resolve_explicit_local,
    "local_command": _resolve_explicit_local_command,
    "openai": _resolve_explicit_openai}


def _resolve_explicit_provider(provider: str) -> str:
    """Explicit ``stt.provider`` -> usable name or ``"none"``; unknown names pass through untouched
    so the dispatcher fails with the provider-not-registered message."""
    resolver = _EXPLICIT_RESOLVERS.get(provider)
    if resolver is not None:
        return resolver()
    spec = _CLOUD_PROVIDER_SPECS.get(provider)
    if spec is None or spec[0] is None or spec[0]():
        return provider
    logger.warning(spec[1])
    return "none"


def _explicit_stt_selection(stt_config: dict) -> Optional[str]:
    """The explicit ``stt.provider`` pick (``nous`` -> ``openai``), or None when auto-detecting."""
    if "provider" not in stt_config:
        return None
    provider = stt_config.get("provider", DEFAULT_PROVIDER)
    # The managed "Nous Subscription" selection is the OpenAI backend routed via the managed gateway.
    if isinstance(provider, str) and provider.strip().lower() == "nous":
        provider = "openai"
    if provider == "local":
        # Legacy DEFAULT_CONFIG seeded ``stt.provider: local`` on every install, so only a
        # raw config.yaml selection counts as explicit; otherwise autodetect (local-first anyway).
        if read_selection("stt") is None:
            return None
    return provider


def _get_provider(stt_config: dict) -> str:
    """Which STT provider to use: an explicit ``stt.provider`` is honoured (no silent fallback).
    Unset is the local model, for everyone. Only where it can never run (no engine for this machine, or
    installs switched off) does an entitled Nous sign-in serve it. An API key alone (Groq, OpenAI, ...)
    never selects its paid API."""
    if not is_stt_enabled(stt_config):
        return "none"
    explicit = _explicit_stt_selection(stt_config)
    if explicit is not None:
        return _resolve_explicit_provider(explicit)
    local = _detect_local_backend(stt_config)
    if local is None and _HAS_OPENAI and not _local_stt_installable(stt_config) and _nous_stt_ready():
        return "openai"  # the managed route: _resolve_openai_audio_client_config's unset rung
    return local or "none"


def _local_stt_installable(stt_config: dict[str, Any]) -> bool:
    """Passive: may the action path install the local engine here (supported target, lazy installs on)?"""
    if _uses_tinyasr(stt_config):
        return tinyasr.installable()
    # health: allow PLC0415 -- pm.install costs ~60 ms at import; only the action path asks
    from pm.extras import extra_supported
    from pm.install import lazy_installs_allowed  # health: allow PLC0415 -- same import-cost reason
    return bool((extra_supported("whisper") or whisper_cpp.supported()) and lazy_installs_allowed())


def _action_provider(stt_config: dict) -> str:
    """Provider an ACTION (transcription, warm-up) runs: resolution, plus the local model when it is the
    pick (explicit, or the local-first autodetect default) and only waits on its on-demand install.

    Resolution alone answers "none" for an uninstalled engine so status probes never install;
    without this the install ``_transcribe_local`` performs on first use was unreachable (#159425)."""
    provider = _get_provider(stt_config)
    if (provider == "none" and is_stt_enabled(stt_config)
            and _explicit_stt_selection(stt_config) in (None, "local") and _local_stt_installable(stt_config)):
        return "local"
    return provider


def auto_stt_provider(stt_config: dict) -> Optional[str]:
    """What an UNSET ``stt.provider`` runs right now, named as the picker's row value: the action
    resolver's own answer (``"none"`` when nothing can), ``"nous"`` when its ``openai`` answer rides
    the managed gateway rather than the user's own key, ``"disabled"`` when speech-to-text is off,
    or None when the user picked a provider. Passive: never installs."""
    if _explicit_stt_selection(stt_config) is not None:
        return None
    if not is_stt_enabled(stt_config):
        return "disabled"
    provider = _action_provider(stt_config)
    # Unset only resolves to openai through the managed gateway, so the picker row is Nous.
    return "nous" if provider == "openai" else provider


# ---- Provider: local (faster-whisper) -----------------------------------
def _unload_local_model() -> None:
    """Release the cached local whisper model. Thread-safe via the model lock."""
    global _local_model, _local_model_name
    with _local_model_lock:
        if _local_model is not None:
            logger.info("Unloading local whisper model '%s' after idle timeout", _local_model_name or "unknown")
            _local_model = None
            _local_model_name = None


def _configured_idle_unload_seconds() -> int:
    return _get_idle_unload_seconds(_load_stt_config().get("local") or {})


def _start_idle_unload_watcher(timeout_seconds: int) -> None:
    """Ensure the single idle-unload watcher thread is running, governed by the caller's profile.

    One process can serve several profiles, each with its own
    ``stt.local.unload_after_idle_seconds``, and they share the one cached model. The policy that
    governs it is the one of whoever last loaded or used it: every call records the caller's
    context (profile scope included) and the loop re-reads the setting inside that context each
    cycle, so config edits still apply within one interval and a watcher started under profile A
    stops applying A's policy once profile B warms or transcribes. ``timeout_seconds`` is the
    fallback when that read fails. Exits after unloading, when the timeout becomes 0, or when the
    model is gone."""
    global _idle_unload_thread, _idle_unload_policy
    with _idle_unload_mgmt_lock:
        _idle_unload_policy = (contextvars.copy_context(), timeout_seconds)
        if _idle_unload_thread is not None and _idle_unload_thread.is_alive():
            return

        def _watch():
            while not _idle_unload_stop.wait(_IDLE_UNLOAD_CHECK_INTERVAL) and _local_model is not None:
                with _idle_unload_mgmt_lock:
                    owner_context, fallback = _idle_unload_policy
                try:
                    # A copy: a Context can't be entered twice at once, and the owner's own
                    # request may still be running in the original.
                    timeout = owner_context.copy().run(_configured_idle_unload_seconds)
                except Exception:
                    timeout = fallback
                if timeout <= 0:
                    break  # unload disabled mid-flight — stand down
                if time.monotonic() - _last_transcription_time >= timeout:
                    _unload_local_model()
                    break
        _idle_unload_stop.clear()
        _idle_unload_thread = threading.Thread(target=_watch, name="hermes-stt-idle-unload", daemon=True)
        _idle_unload_thread.start()


def _touch_transcription_time() -> None:
    """Record transcription activity (resets the idle timer)."""
    global _last_transcription_time
    _last_transcription_time = time.monotonic()


def _get_or_load_local_model(model_name: str, local_cfg: dict[str, Any]):
    """Cached faster-whisper model, (re)loaded under a double-checked lock when needed. The returned
    strong reference stays valid even if the idle watcher nulls the global mid-transcription."""
    global _local_model, _local_model_name
    model = _local_model
    # Lazy-load the model (downloads on first use, ~150 MB for 'base'). Double-checked lock: concurrent
    # voice messages must not both download/load the model (#24767). ``model`` is a strong local reference
    # bound under the lock: the idle watcher may null the module global at any time, but this transcription
    # keeps using the instance it grabbed.
    if model is None or _local_model_name != model_name:
        with _local_model_lock:
            if _local_model is None or _local_model_name != model_name:
                logger.info("Loading faster-whisper model '%s' (first load downloads the model)...", model_name)
                # stt.local.device / compute_type pin a configuration where ``auto`` mis-detects.
                _local_model = _load_local_whisper_model(model_name, device=local_cfg.get("device", "auto"),
                                                         compute_type=local_cfg.get("compute_type", "auto"))
                _local_model_name = model_name
            model = _local_model
    return model


def _replace_cached_model_on_cpu(failed: object, model_name: str):
    """Evict *failed*; the cached CPU/int8 model replaces it (loaded once when recordings fail together)."""
    global _local_model, _local_model_name
    with _local_model_lock:
        if _local_model is failed:
            _local_model = _local_model_name = None
    return _get_or_load_local_model(model_name, {"device": "cpu", "compute_type": "int8"})


def _transcribe_local(
    file_path: str, model_name: str, *, language: Optional[str] = None, prompt: Optional[str] = None
) -> dict[str, Any]:
    """Transcribe on this machine (free): TinyASR, or faster-whisper for a Whisper size."""
    if model_name == TINYASR_MODEL:
        stt_config = _load_stt_config()
        if tinyasr.covers(stt_config, language):
            return tinyasr.transcribe(file_path, stt_config, language=language, prompt=prompt)
        model_name = _whisper_model(model_name)
    if not _HAS_FASTER_WHISPER and whisper_cpp.supported():
        try:
            import pm  # health: allow PLC0415 -- only the action path installs
            pm.ensure("whispercpp-cpu")
        except Exception as exc:  # health: allow BLE001 -- reported to the user, not raised
            return _error_result(f"Local transcription couldn't be set up: {getattr(exc, 'cause', None) or exc}",
                                 provider="local")
        return _transcribe_local_command(file_path, model_name, language=language, prompt=prompt)
    if not _HAS_FASTER_WHISPER and not _try_lazy_install_stt():
        return _error_result(_local_stt_unavailable(), provider="local")
    try:
        stt_config = _load_stt_config()
        local_cfg = stt_config.get("local") or {}
        # Reset the idle timer BEFORE loading so a long in-flight transcription isn't counted as idle.
        _touch_transcription_time()
        model = _get_or_load_local_model(model_name, local_cfg)
        if model is None:  # defensive: load failed without raising
            return _error_result("Local whisper model failed to load")
        # pre_transcription hook overrides win over config-resolved values.
        transcribe_kwargs = build_local_transcribe_kwargs(stt_config)
        effective_language = single_language(language) if language is not None else transcribe_kwargs.get("language")
        normalized_language = _normalize_local_stt_language(
            effective_language, getattr(model, "supported_languages", None))
        if normalized_language:
            transcribe_kwargs["language"] = normalized_language
        else:
            transcribe_kwargs.pop("language", None)
        if prompt:
            transcribe_kwargs["initial_prompt"] = prompt
        try:
            refuse_faulted_model(model)
            segments, info = model.transcribe(file_path, **transcribe_kwargs)
            # faster-whisper's transcribe() is lazy: the decode (and with it the
            # dlopen-on-first-use of the CUDA runtime on Windows) happens while
            # ITERATING segments, after this call has already returned (#103793).
            # Consume inside the guard so a first-use cuBLAS/cuDNN load failure
            # retries on CPU exactly like a load-time failure does.
            segments = list(segments)
        except Exception as exc:
            # CUDA libs can fail at dlopen-on-first-use, AFTER loading, and a CUDA fault poisons the
            # model: evict it, reload on CPU and retry once, else every later message fails.
            keep_faulted_model(model, exc)
            if not cuda_failure_falls_back_to_cpu(exc, local_cfg.get("device", "auto")):
                raise
            mark_cuda_unusable(exc)
            model = _replace_cached_model_on_cpu(model, model_name)
            segments, info = model.transcribe(file_path, **transcribe_kwargs)
            segments = list(segments)
        transcript = _join_confident_segments(segments, local_cfg)
        logger.info("Transcribed %s via local whisper (%s, lang=%s, %.1fs audio)",
                    Path(file_path).name, model_name, info.language, info.duration)
        _touch_transcription_time()
        idle_timeout = _get_idle_unload_seconds(local_cfg)
        if idle_timeout > 0:
            _start_idle_unload_watcher(idle_timeout)
        # Without a detection pass (language set, or an English-only model) faster-whisper answers a flat 1.
        detected = getattr(info, "all_language_probs", None)
        return _ok_result(transcript, "local", language=info.language,
                          language_probability=info.language_probability if detected else None)
    except Exception as e:
        logger.error("Local transcription failed: %s", e, exc_info=True)
        return _error_result(f"Local transcription failed: {e}")


# ---- Public API ---------------------------------------------------------
def _read_block_error(file_path: str) -> Optional[dict[str, Any]]:
    """Refuse to ship a credential store (auth.json, .env, OAuth tokens) to an STT provider.
    Mirrors the image-gen / video-gen read guards."""
    from agent.file_safety import get_read_block_error
    blocked = get_read_block_error(file_path)
    return _error_result(blocked) if blocked else None


def _transcribe_prepared_audio(
    file_path: str, model: Optional[str] = None, source: Optional[str] = None, *,
    route: Optional[tuple[str, dict[str, Any]]] = None, hands_free: bool = False) -> dict[str, Any]:
    """Transcribe a validated audio file with the configured STT provider. ``model`` overrides the
    config default; ``source`` is a caller-surface label (``"gateway"``, ``"voice_mode"``) forwarded
    to the ``pre_transcription`` hook only. ``route`` is a ``(provider, stt config)`` pair the caller
    already checked, used instead of resolving the profile's config again."""
    # Validate before provider resolution so invalid files can't trigger provider setup
    # or lazy installation; the remote-upload size cap applies to non-local only.
    error = _read_block_error(file_path) or _validate_audio_file(file_path, enforce_size_limit=False)
    if error:
        return error
    provider, stt_config = route or (None, _load_stt_config())
    if not is_stt_enabled(stt_config):
        return _error_result("STT is disabled in config.yaml (stt.enabled: false).")
    provider = provider or _action_provider(stt_config)
    # Which local engine runs is known only once the hints are resolved: see _dispatch_hands_free_local.
    if hands_free and provider not in ("local", "none") and (silent := _nobody_spoke(file_path, provider)):
        return silent
    remote = not _is_local_stt_provider(provider)
    with ExitStack() as cleanup:
        # Never overwrite a neighboring WAV or leave converted voice notes behind.
        if remote and Path(file_path).suffix.lower() == ".caf":
            work_dir = cleanup.enter_context(TemporaryDirectory(prefix="hermes-caf-", ignore_cleanup_errors=True))
            converted = _convert_caf_to_wav(file_path, work_dir)
            if not converted:
                return _error_result("CAF audio could not be converted to WAV.")
            file_path = converted
        # Best-effort pre-upload silence trim for built-in cloud providers.
        if provider in CLOUD_STT_PROVIDERS:
            trimmed = _trim_silence_for_cloud_stt(file_path, stt_config)
            if trimmed:
                file_path = trimmed
                cleanup.callback(shutil.rmtree, os.path.dirname(trimmed), ignore_errors=True)
        if remote:
            limit = upload_limit(provider, _limit_model_name(provider, stt_config, model))
            if exceeds_upload_limit(file_path, limit):
                # Hints are resolved once for the whole recording, not once per segment.
                hints = _resolve_dispatch_hints(file_path, provider, stt_config, model, source)
                return transcribe_oversized(
                    file_path, limit, lambda part: _route_stt_provider(part, provider, stt_config, *hints))
        if hands_free and provider == "local":
            return _dispatch_hands_free_local(file_path, stt_config, model, source)
        return _dispatch_stt_provider(file_path, provider, stt_config, model, source)


def _nobody_spoke(file_path: str, provider: str) -> Optional[dict[str, Any]]:
    """The ``no_speech`` answer when the voice detector is sure that nobody speaks in the clip."""
    if speech_check.speech_in(file_path) is not False:
        return None
    logger.info("No speech in %s; not transcribed", Path(file_path).name)
    return _error_result("No speech in the recording", provider=provider, no_speech=True)


def _limit_model_name(provider: str, stt_config: dict[str, Any], model: Optional[str]) -> Optional[str]:
    """Model whose duration cap applies to an upload (built-ins resolve config/defaults)."""
    return _builtin_model_name(provider, stt_config, model) if provider in _BUILTIN_MODEL_KEYS else model


# Built-in provider -> (stt section, config key, default, treat-empty-as-missing). "local_command"
# shares ``stt.local``; deepinfra uses the live catalog when empty.
_BUILTIN_MODEL_KEYS = {
    "local": ("local", "model", DEFAULT_LOCAL_MODEL, False),
    "local_command": ("local", "model", DEFAULT_LOCAL_MODEL, False),
    "groq": ("groq", "model", DEFAULT_GROQ_STT_MODEL, True),
    "openai": ("openai", "model", DEFAULT_STT_MODEL, False),
    "mistral": ("mistral", "model", DEFAULT_MISTRAL_STT_MODEL, False),
    "xai": ("xai", "model", "", True),  # blank -> normalize_xai_stt_model resolves env/default
    "elevenlabs": ("elevenlabs", "model_id", DEFAULT_ELEVENLABS_STT_MODEL, False),
    "deepinfra": ("deepinfra", "model", "", True),
    "gemini": ("gemini", "model", DEFAULT_GEMINI_STT_MODEL, True)}


def _builtin_model_name(provider: str, stt_config: dict[str, Any], model: Optional[str]) -> str:
    """Resolve the model for a built-in provider: caller override > ``stt.<provider>`` config > default."""
    if model:
        return model
    section, key, default, empty_is_missing = _BUILTIN_MODEL_KEYS[provider]
    cfg = _get_stt_section(stt_config, section)
    resolved = (cfg.get(key) or default) if empty_is_missing else cfg.get(key, default)
    return normalize_xai_stt_model(resolved) if provider == "xai" else resolved


def _resolve_dispatch_hints(
    file_path: str, provider: str, stt_config: dict[str, Any], model: Optional[str], source: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Model, language, generic prompt and explicit hook prompt for one recording."""
    # Static ``stt.prompt`` is the base; hook results mutate on top (last hook to set a field wins).
    prompt = stt_config.get("prompt")
    prompt = prompt if isinstance(prompt, str) and prompt.strip() else None
    # Fires after provider resolution and BEFORE any backend; ``language`` stays None unless a hook sets it.
    hook_fields: dict[str, str] = {}
    model, language, prompt = _apply_pre_transcription_hook(
        file_path=file_path, provider=provider, model=model,
        language=_get_stt_section(stt_config, provider).get("language"), prompt=prompt, source=source,
        field_overrides=hook_fields,
    )
    return model, language, prompt, hook_fields.get("prompt")


def _dispatch_stt_provider(
    file_path: str, provider: str, stt_config: dict[str, Any], model: Optional[str] = None,
    source: Optional[str] = None) -> dict[str, Any]:
    """Route *file_path* to the handler for *provider* (built-in > command > plugin)."""
    return _route_stt_provider(
        file_path, provider, stt_config, *_resolve_dispatch_hints(file_path, provider, stt_config, model, source))


def _dispatch_hands_free_local(
    file_path: str, stt_config: dict[str, Any], model: Optional[str], source: Optional[str]) -> dict[str, Any]:
    """A hands-free clip on the local provider. TinyASR runs the voice detector itself; Whisper does not, also
    when a caller's model or a hook's language sends the clip there."""
    hints = _resolve_dispatch_hints(file_path, "local", stt_config, model, source)
    engine = _normalize_local_model(_builtin_model_name("local", stt_config, hints[0]))
    checks_itself = engine == TINYASR_MODEL and tinyasr.covers(stt_config, hints[1])
    silent = None if checks_itself else _nobody_spoke(file_path, "local")
    return silent or _route_stt_provider(file_path, "local", stt_config, *hints)


def _route_stt_provider(
    file_path: str, provider: str, stt_config: dict[str, Any], model: Optional[str],
    language: Optional[str], prompt: Optional[str], hook_prompt: Optional[str] = None) -> dict[str, Any]:
    if provider in ("openai", "deepinfra"):
        model = _builtin_model_name(provider, stt_config, model)
        if provider == "openai":
            model = _normalize_openai_model(model)
        if model == "gpt-transcribe" or provider == "deepinfra":
            # The SDK client owns the actual endpoint. Defer defaults, validation and truncation
            # until it exists; None means unset, whereas "" must suppress every prompt fallback.
            # DeepInfra may also select its final model from the catalog inside its backend.
            handler = globals()[f"_transcribe_{provider}"]
            return handler(file_path, model, language=language,
                           prompt=hook_prompt, stt_config=stt_config)
    prompt = _enforce_prompt_length_limit(prompt, provider)
    if provider in BUILTIN_STT_PROVIDERS:
        # Looked up in this module at call time so tests may patch ``_transcribe_*``.
        handler = globals()[f"_transcribe_{provider}"]
        model_name = _builtin_model_name(provider, stt_config, model)
        if provider in ("local", "local_command"):
            model_name = _normalize_local_model(model_name)
        return handler(file_path, model_name, language=language, prompt=prompt)
    # Command providers: after built-ins (``stt.providers.openai.command`` can't override the
    # real handler) and BEFORE plugins, since config is more local than a plugin install.
    # User-declared command-type provider (``stt.providers.<name>: type: command``). See #17843.
    command_provider_config = _resolve_command_stt_provider_config(provider, stt_config)
    if command_provider_config is not None:
        return _transcribe_command_stt(file_path, provider, command_provider_config, stt_config,
                                       model_override=model, language_override=language, prompt=prompt)
    # Plugin backend: reads ``stt.<provider>`` like built-ins; the ``model`` argument overrides it.
    plugin_result = _dispatch_to_plugin_provider(
        file_path, provider, stt_config, model=model or _get_stt_section(stt_config, provider).get("model"),
        language=language or _resolve_stt_language(provider, stt_config), prompt=prompt)
    return plugin_result if plugin_result is not None else _no_provider_error(provider, stt_config)


def _no_provider_error(provider: str, stt_config: dict[str, Any]) -> dict[str, Any]:
    """Error envelope when nothing claimed *provider*: unregistered name > the explicit pick's own
    reason (missing key, engine not installed) > generic hint (auto-detect found nothing)."""
    provider_key = str(provider or "").strip().lower()
    if "provider" in stt_config and provider_key and provider_key not in BUILTIN_STT_PROVIDERS and provider_key != "none":
        return _unregistered_stt_provider_error(provider_key)
    explicit = _explicit_stt_selection(stt_config) if provider_key == "none" else None
    # An explicit openai selection flattened to "none" has a specific reason (e.g. managed gateway down).
    # Surface it — with its `hermes tools` remediation — instead of the all-provider setup hint (#93045).
    if explicit == "openai" and _HAS_OPENAI:
        reason = _openai_audio_unavailable_reason()
        if reason is not None:
            return _error_result(reason)
    whisper = not _uses_tinyasr(stt_config)
    if (whisper and explicit in (None, "local", "local_command") and not lazy_install_failure()
            and tinyasr.covers(stt_config) and (tinyasr.engine_path() is not None or tinyasr.installable())):
        return _error_result("Whisper can't be installed here. Use the default local engine instead: "
                             "`hermes config set stt.local.model tinyasr`", provider="local")
    if explicit in ("local", "local_command"):
        return _error_result(_local_stt_unavailable(), provider="local")
    reason = (_CLOUD_PROVIDER_SPECS.get(explicit or "") or (None, None))[1]
    if reason:
        return _error_result(reason, provider=explicit)
    engine = "Whisper, which your stt.local.model or language needs," if whisper else "Local transcription"
    return _error_result(
        f"No STT provider available: {engine} can't be installed here. "
        f"Configure {LOCAL_STT_COMMAND_ENV} or a local whisper CLI, sign in to Nous Portal, or pick "
        f"a cloud provider (Groq, OpenAI, Mistral, xAI, ElevenLabs, DeepInfra, Gemini). {_SETUP_HINT}")


def transcribe_audio(
    file_path: str, model: Optional[str] = None, source: Optional[str] = None, *,
    route: Optional[tuple[str, dict[str, Any]]] = None, hands_free: bool = False,
    provider: Optional[str] = None) -> dict[str, Any]:
    """Validate, preprocess supported inputs, and dispatch transcription. ``source`` is a caller-surface
    label (``"gateway"``, ``"voice_mode"``) forwarded to the ``pre_transcription`` hook only; ``route``
    pins a checked ``(provider, stt config)`` pair. Alternatively, ``provider`` selects one backend
    for this call using the current profile's STT config without changing its saved selection.
    ``hands_free`` marks an open microphone clip: if nobody spoke, return ``no_speech`` without transcribing.
    Leave it off for audio somebody chose to send."""
    from tools.context import host_feature_refusal
    if refusal := host_feature_refusal("transcription", "Transcription"):
        return {"success": False, "transcript": "", "error": refusal}
    # Secret-store refusal runs before ANY validation so the error names the real reason.
    blocked = _read_block_error(file_path)
    if blocked:
        return blocked
    # Cap .silk sources before the decoder runs; for other inputs the upload cap is
    # provider-scoped in _transcribe_prepared_audio so local whisper can take big files.
    is_silk = Path(file_path).suffix.lower() == ".silk"
    source_error = _validate_audio_source_file(file_path, enforce_size_limit=is_silk)
    if source_error:
        return source_error
    prepared_path, cleanup_dir, prep_error = _prepare_audio_for_transcription(file_path)
    if prep_error or prepared_path is None:
        return prep_error or _error_result("Audio preprocessing did not produce a file for transcription.")
    try:
        error = _validate_audio_file(prepared_path, enforce_size_limit=False)
        if error:
            return error
        if provider is None:
            return _transcribe_prepared_audio(prepared_path, model, source, route=route, hands_free=hands_free)
        if route is not None:
            return _error_result("Cannot override a checked transcription route.")
        provider = provider.strip().lower()
        if not provider:
            return _error_result("An explicit transcription provider cannot be empty.")
        try:
            return _transcribe_prepared_audio(
                prepared_path, model, source, route=(provider, _load_stt_config()), hands_free=hands_free)
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            logger.warning("Explicit transcription provider failed (%s)", type(exc).__name__)
            return _error_result(f"Transcription failed: {exc}", provider=provider)
    finally:
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)


def transcribe_audio_local_fallback(file_path: str, model: Optional[str] = None) -> dict[str, Any]:
    """Try an already-installed local STT backend without changing config: passive inbound-media
    recovery after the configured provider failed — never lazy-installs or falls through to cloud."""
    error = _validate_audio_file(file_path, enforce_size_limit=False)
    if error:
        return error
    stt_config = _load_stt_config()
    local_model = model or (stt_config.get("local") or {}).get("model", DEFAULT_LOCAL_MODEL)
    # A Whisper size asked for runs on Whisper where it is installed; TinyASR still answers where it is not.
    whisper_first = (_normalize_local_model(local_model) != TINYASR_MODEL
                     and (_HAS_FASTER_WHISPER or _has_local_command()))
    if not whisper_first and tinyasr.covers(stt_config) and tinyasr.engine_path() is not None:
        result = tinyasr.transcribe(file_path, stt_config, download=False)
        if result["success"]:
            return result
    if _HAS_FASTER_WHISPER:
        return _transcribe_local(file_path, _whisper_model(local_model))
    if _has_local_command():
        return _transcribe_local_command(file_path, _whisper_model(local_model))
    return _error_result("No installed local STT backend is available.", provider="local")


def second_opinion(file_path: str, first: dict[str, Any]) -> Optional[str]:
    """What an already installed TinyASR hears in a clip the configured engine found no words in, or None.
    Only TinyASR: it writes nothing for noise, where Whisper invents sentences. Never downloads or uses a cloud."""
    stt_config = _load_stt_config()
    if first.get("model") == TINYASR_MODEL or not tinyasr.covers(stt_config) or tinyasr.engine_path() is None:
        return None
    return tinyasr.transcribe(file_path, stt_config, download=False)["transcript"].strip() or None
