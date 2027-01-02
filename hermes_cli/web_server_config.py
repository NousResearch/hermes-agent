"""Dashboard config schema and model-assignment logic: CONFIG_SCHEMA construction, dynamic provider options, web<->config normalisation, main/aux model assignment.
"""

import logging
import os
import threading
from fastapi import HTTPException
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
from hermes_cli.config import (
    DEFAULT_CONFIG,
    cfg_get,
    clear_model_endpoint_credentials,
    find_provider_entry,
    read_raw_config,
)
from hermes_cli.config_backend import refusing_locked_omissions
from hermes_cli.config_route_guard import clear_aux_credentials_on_route_change
from hermes_cli.web_deps import late
from utils import same_base_url_origin

is_local_server = late("is_local_server", "agent.process_transport")
_discover_context_engines = late("_discover_context_engines", "hermes_cli.plugins_cmd_toggle")
configured_engine = late("configured_engine", "plugins.context_engine")
is_turned_off = late("is_turned_off", "plugins.context_engine")
_normalize_memory_provider_name = late("_normalize_memory_provider_name", "hermes_cli.web_server_memory")

if TYPE_CHECKING:
    from hermes_cli.model_switch import ModelSwitchResult

# Same logger the code used before extraction (record parity).
_log = logging.getLogger("hermes_cli.web_server")


# ---------------------------------------------------------------------------
# Config schema — auto-generated from DEFAULT_CONFIG
# ---------------------------------------------------------------------------

def _memory_provider_options() -> list[str]:
    """Discovered memory providers for the ``memory.provider`` select.

    Directory-scan only (no provider imports), so safe at module import time. ``""``
    (built-in only) is always first; a discovery failure leaves only that.
    The literal ``builtin`` alias is deliberately NOT offered — built-in memory is not a
    provider plugin; ``_normalize_memory_provider_name`` maps legacy aliases back to ``""``.

    See #49513.
    """
    options = [""]
    try:
        from plugins.memory import list_memory_provider_names

        options.extend(list_memory_provider_names())
    except Exception:
        _log.debug("memory provider discovery failed", exc_info=True)
    return list(dict.fromkeys(options))


def _timezone_options() -> list[str]:
    """Return sorted IANA timezone identifiers, cached at import time."""
    try:
        import zoneinfo
        return sorted(zoneinfo.available_timezones()) or ["UTC"]
    except Exception:  # pragma: no cover
        return ["UTC"]


def _select(description: str, *options: str, **extra: Any) -> dict[str, Any]:
    return {"type": "select", "description": description, "options": list(options), **extra}


_SCHEMA_LOCK = threading.RLock()


def _build_schema_overrides() -> dict[str, dict[str, Any]]:
    """Build manual overrides for fields that need select options or custom types.

    Built lazily on first schema access so importing ``web_server`` / ``web_server_config``
    does not eagerly import ``speech.*`` / ``plugins.*`` or walk the system timezone tree.
    """
    from speech.transcription.settings import STT_MODEL_CATALOG
    from speech.voice.elevenlabs_live import ELEVENLABS_LIVE_MODELS
    from speech.voice.live_auth import AUTH_MODES
    from speech.voice.live_engines import VOICE_CHAT_MODES
    from speech.wake_word.listener import _PROVIDER_PREFERENCE

    return {
        "timezone": _select(
            "IANA timezone (e.g. America/New_York). Blank uses the system timezone.",
            *_timezone_options(), searchable=True, clearable=True,
        ),
        "memory.provider": _select("Memory provider plugin", *_memory_provider_options()),
        "model": {
            "type": "string",
            "description": "Default model (e.g. anthropic/claude-sonnet-4.6)",
            "category": "general",
        },
        "model_context_length": {
            "type": "number",
            "description": "Context window override (0 = auto-detect from model metadata)",
            "category": "general",
        },
        "terminal.backend": _select(
            "Terminal execution backend",
            "local", "docker", "ssh", "modal", "daytona", "vercel_sandbox",
        ),
        # sync with _SUPPORTED_VERCEL_RUNTIMES in terminal_tool.py
        "terminal.vercel_image": {
            "type": "string",
            "description": "Vercel Sandbox image: a Vercel managed image (vercel/sandbox/universal:latest) or a VCR repository[:tag]",
        },
        "terminal.vercel_runtime": _select(
            "Legacy Vercel Sandbox runtime (deprecated by Vercel; a pinned runtime overrides the image; clear to use the image)",
            "node24", "node22", "python3.13", clearable=True),
        "terminal.modal_mode": _select("Modal sandbox mode", "sandbox", "function"),
        "proxy.enabled": {
            "type": "boolean",
            "description": (
                "Docker-only egress credential firewall. Requires `hermes egress setup` "
                "and `hermes egress start`; Modal/SSH/Daytona are not wired yet."
            ),
            "category": "security",
        },
        "proxy.credential_source": _select(
            "Where iron-proxy loads real upstream secrets at start time", "env", "bitwarden", category="security"
        ),
        "proxy.enforce_on_docker": {
            "type": "boolean",
            "description": "Refuse Docker sandboxes when egress is enabled but not configured/running",
            "category": "security",
        },
        "auth.adopt_external_logins": {
            "type": "boolean",
            "description": (
                "Borrow and refresh the Codex CLI / Claude Code logins when Hermes has no usable login of its own. "
                "Off: Hermes uses only its own logins (`hermes auth add <provider>`)."
            ),
            "category": "security",
        },
        "auth.inherit_default_logins": {
            "type": "boolean",
            "description": (
                "In a named profile, use the default profile's logins and stored API keys for a provider the profile "
                "has none for. Off: only the profile's own logins. No effect in the default profile."
            ),
            "category": "security",
        },
        "wake_word.provider": _select(
            "Wake engine. Auto selects a platform-supported engine; Porcupine requires PORCUPINE_ACCESS_KEY.",
            "auto", *_PROVIDER_PREFERENCE,
        ),
        "tts.provider": _select(
            "Text-to-speech provider",
            "edge", "elevenlabs", "openai", "xai", "minimax", "mistral", "gemini", "neutts", "kittentts", "piper",
            "deepinfra",
        ),
        "stt.provider": _select(
            "Speech-to-text provider", "local", "groq", "openai", "mistral", "xai", "elevenlabs", "deepinfra", "gemini"),
        "stt.local.model": _select("Local speech-to-text model", *STT_MODEL_CATALOG["local"]),
        "stt.groq.model": _select("Groq Whisper model", *STT_MODEL_CATALOG["groq"]),
        "stt.openai.model": _select("OpenAI transcription model", *STT_MODEL_CATALOG["openai"]),
        "stt.openai.streaming_model": _select("OpenAI live transcription model (stt.streaming)", "gpt-live-transcribe",
                                              "gpt-transcribe", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"),
        "stt.mistral.model": _select("Mistral Voxtral transcription model", *STT_MODEL_CATALOG["mistral"]),
        "stt.xai.model": _select("xAI transcription model", *STT_MODEL_CATALOG["xai"]),
        "stt.elevenlabs.model_id": _select("ElevenLabs Scribe model", *STT_MODEL_CATALOG["elevenlabs"]),
        "voice.voice_chat_mode": _select("Desktop voice conversation engine", *VOICE_CHAT_MODES),
        "voice.greeting": {
            "type": "boolean",
            "description": "The live voice greets you when a call connects",
        },
        "voice.gpt_live.auth": _select(
            "GPT-Live runs on: auto (ChatGPT sign-in first, then the OpenAI API key), subscription, or api_key",
            *AUTH_MODES),
        "voice.gpt_live.model": {
            "type": "string",
            "description": ("OpenAI GPT-Live voice model (unset: gpt-live-1.2 on Nous credits, gpt-live-1.1 on an "
                            "OpenAI key; a ChatGPT sign-in always runs gpt-live-1.1-codex)"),
        },
        "voice.gpt_live.voice": {
            "type": "string",
            "description": "OpenAI GPT-Live voice name",
        },
        "voice.gpt_live.instructions": {
            "type": "string",
            "description": "Extra persona instructions appended for GPT-Live",
        },
        "voice.grok_live.auth": _select(
            "Grok Voice runs on: auto (SuperGrok / X Premium+ sign-in first, then the xAI API key), subscription, "
            "or api_key", *AUTH_MODES),
        "voice.grok_live.model": {
            "type": "string",
            "description": "xAI Grok Voice realtime model",
        },
        "voice.grok_live.voice": {
            "type": "string",
            "description": "xAI Grok Voice voice name",
        },
        "voice.grok_live.instructions": {
            "type": "string",
            "description": "Extra persona instructions appended for Grok Voice",
        },
        "voice.gemini_live.model": {
            "type": "string",
            "description": "Google Gemini Live voice model",
        },
        "voice.gemini_live.voice": {
            "type": "string",
            "description": "Google Gemini Live prebuilt voice name",
        },
        "voice.gemini_live.instructions": {
            "type": "string",
            "description": "Extra persona instructions appended for Gemini Live",
        },
        "voice.gemini_live.google_search": {
            "type": "boolean",
            "description": "Allow Gemini Live built-in Google Search grounding",
        },
        "voice.elevenlabs_live.model": _select("ElevenLabs Realtime voice model", *ELEVENLABS_LIVE_MODELS),
        "voice.elevenlabs_live.voice": {
            "type": "string",
            "description": "ElevenLabs Realtime voice name",
        },
        "voice.elevenlabs_live.instructions": {
            "type": "string",
            "description": "Extra persona instructions appended for ElevenLabs Realtime",
        },
        "voice.gemini_live.turn_detection": _select(
            "Gemini Live end-of-speech turn detection sensitivity",
            "patient", "balanced", "snappy",
        ),
        "stt.gemini.model": _select("Gemini transcription model", *STT_MODEL_CATALOG["gemini"]),
        "stt.gemini.mode": _select("Gemini transcription mode (smart drops fillers and applies spoken corrections)",
                                   "verbatim", "smart"),
        "display.skin": _select("CLI visual theme", "default", "ares", "mono", "slate"),
        "dashboard.theme": _select(
            "Web dashboard visual theme", "default", "midnight", "ember", "mono", "cyberpunk", "rose"
        ),
        "display.resume_display": _select("How resumed sessions display history", "minimal", "full", "off"),
        "display.busy_input_mode": _select("Input behavior while agent is running", "interrupt", "queue", "steer"),
        "approvals.mode": _select("Dangerous command approval mode", "manual", "smart", "off"),
        "context.engine": _select("Context management engine", "compressor"),
        "human_delay.mode": _select("Simulated typing delay mode", "off", "typing", "fixed"),
        "logging.level": _select("Log level for agent.log", "DEBUG", "INFO", "WARNING", "ERROR"),
        "agent.service_tier": _select(
            "Fast mode: fast = always, auto = first N seconds of each turn, cold = first turn only",
            "", "normal", "fast", "auto", "cold",
        ),
        "delegation.reasoning_effort": _select(
            "Reasoning effort for delegated subagents",
            "", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
        ),
        "updates.non_interactive_local_changes": _select(
            "When the chat app / gateway updates Hermes (no terminal prompt), "
            "what to do with uncommitted local source edits. 'stash' keeps them "
            "and re-applies them after the update; 'discard' throws them away. "
            "Terminal updates always ask, regardless of this setting.",
            "stash", "discard",
        ),
        "updates.refresh_cua_driver": {
            "type": "boolean",
            "description": (
                "Refresh an already-installed cua-driver during hermes update. "
                "Disable this on non-admin macOS accounts where /Applications is "
                "not writable."
            ),
        },
        "browser.headed": {
            "type": "boolean",
            "description": "Run the local browser in headed mode (visible window). Also keeps the window open between turns; idle sessions are still reaped after browser.inactivity_timeout.",
        },
        "plugins.hook_callback_timeout": {
            "type": "number",
            "description": (
                "Wall-clock cap (seconds) for timeout-bounded in-process Python "
                "plugin hook callbacks (hot-path observers + pre_tool_call). "
                "Timed-out pre_tool_call fails closed. 0 disables the cap; "
                "values above 600 are clamped. Caller-thread hooks such as "
                "subagent_stop are never moved onto a timeout worker."
            ),
        },
        "plugins.load_timeout_seconds": {
            "type": "number",
            "description": (
                "Deadline (seconds) for one plugin's import + register() at load. A plugin that "
                "overruns it is skipped with the reason 'load timed out' and the rest keep loading. "
                "0 disables the deadline; values above 600 are clamped."
            ),
        },
    }

# Small categories fold into a bigger tab to avoid one-field orphan tabs. Several sources
# (models_dev, onboarding, mcp, computer_use, telemetry, plugins, doctor, runtime, session,
# nous, telegram) currently surface a single schema field each.
_CATEGORY_MERGE: dict[str, str] = {
    "privacy": "security",
    "context": "agent",
    "skills": "agent",
    "cron": "agent",
    "network": "agent",
    "models_dev": "agent",
    "checkpoints": "agent",
    "approvals": "security",
    "human_delay": "display",
    "dashboard": "display",
    "code_execution": "agent",
    "prompt_caching": "agent",
    "bot_mode": "agent",
    "goals": "agent",
    "updates": "general",
    "onboarding": "agent",
    "telegram": "discord",
    "mcp": "agent",
    "computer_use": "agent",
    "telemetry": "security",
    "plugins": "agent",
    "doctor": "general",
    # `runtime.nofile_soft_limit` (#78873) is the only schema-surfaced runtime field — fold it into the
    # agent tab rather than spawning a one-field orphan category.
    "runtime": "agent",
    "session": "general",
    "nous": "agent",
    "connections": "agent",
    "auth": "security",
    # `fallback.min_switch_reset_seconds` is the only schema-surfaced fallback field.
    "fallback": "agent",
}


_UI_TYPES = ((bool, "boolean"), (int, "number"), (float, "number"), (list, "list"), (dict, "object"))


def _infer_type(value: Any) -> str:
    """Infer a UI field type from a Python value."""
    return next((ui for py, ui in _UI_TYPES if isinstance(value, py)), "string")


def _build_schema_from_config(config: dict[str, Any], prefix: str = "") -> dict[str, dict[str, Any]]:
    """Walk DEFAULT_CONFIG and produce a flat dot-path → field schema dict."""
    schema: dict[str, dict[str, Any]] = {}
    for key, value in config.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if full_key == "_config_version":
            continue
        if isinstance(value, dict):
            schema.update(_build_schema_from_config(value, full_key))
            continue
        # Category: first path component for nested keys, "general" for top-level scalars.
        entry: dict[str, Any] = {
            "type": _infer_type(value),
            "description": full_key.replace(".", " → ").replace("_", " ").title(),
            "category": prefix.split(".")[0] if prefix else "general",
        }
        entry.update(_get_schema_overrides().get(full_key, {}))
        entry["category"] = _CATEGORY_MERGE.get(entry["category"], entry["category"])
        schema[full_key] = entry
    return schema


def _config_schema_with_virtual_fields() -> dict[str, dict[str, Any]]:
    """DEFAULT_CONFIG schema plus the virtual ``model_context_length`` field, inserted right
    after ``model`` so it renders adjacent in the frontend."""
    overrides = _get_schema_overrides()
    ordered: dict[str, dict[str, Any]] = {}
    for key, entry in _build_schema_from_config(DEFAULT_CONFIG).items():
        ordered[key] = entry
        if key == "model":
            ordered["model_context_length"] = overrides["model_context_length"]
    return ordered


def _get_schema_overrides() -> dict[str, dict[str, Any]]:
    existing = globals().get("_SCHEMA_OVERRIDES")
    if existing is not None:
        return existing
    with _SCHEMA_LOCK:
        existing = globals().get("_SCHEMA_OVERRIDES")
        if existing is None:
            existing = _build_schema_overrides()
            globals()["_SCHEMA_OVERRIDES"] = existing
        return existing


def _get_config_schema() -> dict[str, dict[str, Any]]:
    existing = globals().get("CONFIG_SCHEMA")
    if existing is not None:
        return existing
    with _SCHEMA_LOCK:
        existing = globals().get("CONFIG_SCHEMA")
        if existing is None:
            existing = _config_schema_with_virtual_fields()
            globals()["CONFIG_SCHEMA"] = existing
        return existing


def __getattr__(name: str) -> Any:
    if name == "CONFIG_SCHEMA":
        return _get_config_schema()
    if name == "_SCHEMA_OVERRIDES":
        return _get_schema_overrides()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_command_provider_block(value: Any) -> bool:
    """True when *value* declares a command-type voice provider.

    Mirrors the runtime discriminators (``speech.command_provider._is_command_provider_config`` /
    ``speech.transcription.command._is_command_stt_provider_config``) and the desktop's
    ``isCommandProvider``: ``type`` is OPTIONAL and case/space-insensitive (absent or
    normalizing to ``"command"``); ``command`` MUST be a non-empty string.
    """
    if not isinstance(value, dict):
        return False
    ptype = str(value.get("type") or "").strip().lower()
    if ptype and ptype != "command":
        return False
    command = value.get("command")
    return isinstance(command, str) and bool(command.strip())


def _custom_provider_options(kind: str, builtin_names: list[str], cfg: dict[str, Any]) -> list[str]:
    """Merged ``tts``/``stt`` provider options without hard-coding vendor names.

    Built-in display names first (original order), then, deduped case-insensitively:
    1. Command-type providers from canonical ``<kind>.providers.<name>`` and the legacy
       top-level ``<kind>.<name>`` — the runtime's dual resolution order. Names colliding
       with a RUNTIME built-in are excluded (the runtime rejects them before config lookup);
       the runtime sets are used rather than the display shortlist, which drifts.
    2. Plugin-registered names from the tts/transcription registries — the caller runs
       discovery first, reflecting the active profile's enabled plugins.
    3. The current ``<kind>.provider`` value, so a custom active name stays selectable.
    Guard semantics mirror the desktop's ``commandProviderNames`` so both surfaces agree.
    """
    names = [str(n) for n in builtin_names]
    seen = {n.strip().lower() for n in names}
    if kind == "tts":
        from tools.tts_tool import BUILTIN_TTS_PROVIDERS as _runtime_builtins
    else:
        from speech.transcription.settings import BUILTIN_STT_PROVIDERS as _runtime_builtins

    def _add(name: Any) -> None:
        stripped = name.strip() if isinstance(name, str) else ""
        if stripped and stripped.lower() not in seen:
            names.append(stripped)
            seen.add(stripped.lower())

    section = cfg.get(kind)
    if not isinstance(section, dict):
        section = {}
    providers_map = section.get("providers")
    candidate_blocks: list[Any] = [providers_map] if isinstance(providers_map, dict) else []
    candidate_blocks.append({k: v for k, v in section.items() if k != "providers"})
    for block in candidate_blocks:
        for name, value in block.items():
            if (
                isinstance(name, str)
                and name.strip().lower() not in _runtime_builtins
                and _is_command_provider_block(value)
            ):
                _add(name)

    try:
        if kind == "tts":
            from agent.tts_registry import list_providers as _list_voice_providers
        else:
            from agent.transcription_registry import list_providers as _list_voice_providers
        for _p in _list_voice_providers():
            _add(getattr(_p, "name", None))
    except Exception:  # pragma: no cover - registry import should not break schema
        pass

    # ``cfg_get`` takes *keys*, not dotted paths.
    _add(cfg_get(cfg, kind, "provider"))
    return names


def _memory_provider_schema_options(cfg: dict[str, Any]) -> list[str]:
    """Discovered memory providers plus the currently-configured one, so a value that is no
    longer discoverable (e.g. plugin removed from disk) never vanishes from the dropdown."""
    options = _memory_provider_options()
    memory = cfg.get("memory")
    current = _normalize_memory_provider_name(memory.get("provider") if isinstance(memory, dict) else None)
    if current and current not in options:
        options = [*options, current]
    return options


def _context_engine_schema_options(cfg: dict[str, Any]) -> list[str]:
    """The built-in compressor first, then every discovered engine (bundled, user-installed and
    plugin-registered: the `hermes plugins` picker's list) the loader would run — a user engine parked in
    ``plugins.disabled`` is left out — plus the configured one so an engine
    whose plugin was removed never vanishes from the select."""
    options = ["compressor", *(name for name, _desc in _discover_context_engines() if not is_turned_off(name))]
    # The configured engine, normalized so a legacy ``default`` reads as the compressor already listed.
    options.append(configured_engine(cfg))
    return list(dict.fromkeys(options))


def _schema_select_options(key: str) -> Optional[list[str]]:
    entry = _get_config_schema().get(key)
    options = entry.get("options") if isinstance(entry, dict) else None
    return options if isinstance(options, list) else None


def _schema_with_dynamic_provider_options() -> dict[str, dict[str, Any]]:
    """CONFIG_SCHEMA with per-request discovery-driven ``*.provider`` options merged.

    ``_SCHEMA_OVERRIDES`` freezes option lists on first build, so a provider installed after
    the server started never appears. Recomputing at request time reflects the CURRENT
    (possibly profile-scoped) config.yaml and mid-session plugin installs for every surface
    that reads the schema. ``CONFIG_SCHEMA`` is never mutated; changed entries are
    shallow-copied onto a copied mapping.
    """
    from hermes_cli.web_server_profiles import _plugin_terminal_backend_rows
    from hermes_cli.config import load_config
    config_schema = _get_config_schema()
    try:
        cfg = load_config()
    except Exception:  # pragma: no cover - schema must survive config errors
        return config_schema

    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent; plugin voice providers must be registered before the merge
    except Exception:  # health: allow BLE001 -- arbitrary plugin load errors; the schema must still serve
        _log.debug("plugin discovery failed; schema voice options omit plugin providers", exc_info=True)

    overlay: dict[str, dict[str, Any]] = {}

    def merge(key: str, options: list[str]) -> None:
        if _schema_select_options(key) is not None and options != config_schema[key]["options"]:
            overlay[key] = {**config_schema[key], "options": options}

    for kind in ("tts", "stt"):
        existing = _schema_select_options(f"{kind}.provider")
        if existing is not None:
            merge(f"{kind}.provider", _custom_provider_options(kind, list(existing), cfg))
        elif cfg_get(cfg, kind, "provider"):
            # ``stt.provider`` has no seeded default (unset = autodetect), so it is not in
            # CONFIG_SCHEMA. Once set, the frontends show it, so serve its merged options.
            base = _get_schema_overrides()[f"{kind}.provider"]
            overlay[f"{kind}.provider"] = {
                **base, "category": _CATEGORY_MERGE.get(kind, kind),
                "options": _custom_provider_options(kind, list(base["options"]), cfg)}

    merge("memory.provider", _memory_provider_schema_options(cfg))
    merge("context.engine", _context_engine_schema_options(cfg))

    tb_options = _schema_select_options("terminal.backend")
    if tb_options is not None:
        try:
            plugin_names = sorted({row["name"] for row in _plugin_terminal_backend_rows()} - set(tb_options))
        except Exception:
            plugin_names = []
        if plugin_names:
            merge("terminal.backend", [*tb_options, *plugin_names])

    return {**config_schema, **overlay} if overlay else config_schema


def _validated_main_model_selection(
    cfg: dict, provider: str, model: str, base_url: str = "", api_key: str = "",
    explicit_endpoint: Optional[bool] = None, saving_endpoint: bool = False,
) -> "ModelSwitchResult":
    """:func:`hermes_cli.model_assignment.validated_main_model_selection` for a dashboard route: a
    rejected pick is a 400 with the switch's reason."""
    from hermes_cli.model_assignment import ModelAssignmentRejected, validated_main_model_selection
    try:
        return validated_main_model_selection(cfg, provider, model, base_url, api_key, explicit_endpoint, saving_endpoint)
    except ModelAssignmentRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _normalize_config_for_web(config: dict[str, Any]) -> dict[str, Any]:
    """Flatten a dict-form ``model`` to its string form (the schema is built from
    DEFAULT_CONFIG where ``model`` is a string) and surface ``model_context_length``
    as a top-level field (0 = auto-detect)."""
    config = dict(config)
    model_val = config.get("model")
    if isinstance(model_val, dict):
        ctx_len = model_val.get("context_length", 0)
        config["model"] = model_val.get("default", model_val.get("name", ""))
        config["model_context_length"] = ctx_len if isinstance(ctx_len, int) else 0
    else:
        config["model_context_length"] = 0
    return config


# ---------------------------------------------------------------------------
# Model assignment — main slot or auxiliary slots. Mirrors the model.options
# JSON-RPC from tui_gateway but over REST so the Models page can drive it.
# ---------------------------------------------------------------------------

# Canonical auxiliary task slots. Keep in sync with DEFAULT_CONFIG["auxiliary"]
# in hermes_cli/config.py — listed here for deterministic ordering in the UI.
_AUX_TASK_SLOTS: tuple[str, ...] = (
    "vision", "compression", "approval", "mcp", "title_generation", "review", "voice_chat",
    "triage_specifier", "kanban_decomposer", "profile_describer", "curator",
)


def _plugin_aux_tasks() -> list[dict[str, Any]]:
    """Auxiliary tasks registered by plugins (``PluginContext.register_auxiliary_task``) for the
    Hermes home active in this context.

    Callers run inside ``_profile_scope`` / ``_config_profile_scope``, and ``get_plugin_manager()``
    keys its manager on the same context-local home, so a request for profile B enumerates
    B's plugins even though this process was started for profile A. Discovery failure is
    fail-soft: the built-in slots must keep working without plugins.
    """
    try:
        from hermes_cli.plugins import get_plugin_auxiliary_tasks
        return [dict(entry) for entry in get_plugin_auxiliary_tasks()
                if entry.get("key") and entry["key"] not in _AUX_TASK_SLOTS]
    except Exception:  # health: allow BLE001 -- plugin discovery must never break the built-in slots
        _log.debug("plugin auxiliary task lookup failed", exc_info=True)
        return []


def _aux_task_slots() -> tuple[str, ...]:
    """Every auxiliary slot the dashboard may read or assign: built-ins first (UI order), then
    plugin-registered keys. The picker in ``hermes model`` (``main_provider_setup._all_aux_tasks``)
    folds plugin tasks in the same way; the dashboard must not disagree with it."""
    return _AUX_TASK_SLOTS + tuple(entry["key"] for entry in _plugin_aux_tasks())


def _dashboard_code_skew_guard() -> Optional[str]:
    """Return a "restart required" message when this process runs stale code, else None.

    Long-lived dashboard / Desktop-owned ``hermes serve`` processes freeze ``sys.modules``
    at boot; after ``hermes update`` replaces the checkout, a first-time lazy import can
    resolve a fresh consumer module against a stale cached dependency -> ImportError.
    Mirrors the gateway's ``_model_switch_skew_guard``: refuse the risky call with an
    actionable message. Never a false positive (non-git installs return None).

    ``/api/model/options`` 500 after the update added ``agent.model_metadata.is_grok_46_family`` while the
    running process kept serving the pre-update module (#86207).
    """
    from gateway.code_skew import detect_code_skew

    skew = detect_code_skew()
    if not skew:
        return None
    boot_rev, disk_rev = skew
    return (
        f"This process is running code from {boot_rev} but the checkout on "
        f"disk is now {disk_rev}. The model picker would risk a stale-module "
        f"crash — {_dashboard_skew_restart_hint()}"
    )


def _dashboard_skew_restart_hint() -> str:
    """Restart advice matching how this process is owned — the same app backs the browser
    dashboard and Desktop-owned ``hermes serve``; naming a systemd unit would mislead
    macOS/launchd hosts and Desktop SSH backends.

    See #97046.
    """
    if os.environ.get("HERMES_SERVE_HEADLESS") == "1":
        return (
            "restart the Desktop-owned backend to load the new code "
            "(use Restart backend in Hermes Desktop, or quit and reopen the app)"
        )
    return (
        "restart this Hermes process to load the new code "
        "(hermes dashboard --port <port>, or the equivalent service restart for this install)"
    )


def _resolve_assignment_credentials(model_cfg: dict, provider: str, provider_entry: Any) -> None:
    """Carry the provider's credential POINTER (``key_env`` / raw ``${VAR}``) onto ``model_cfg``.

    ``provider_entry`` comes from ``load_config()``, which expands ``${VAR}`` to plaintext;
    copying that into ``model.api_key`` would write the SECRET into config.yaml (and recreate
    it on every re-apply). Prefer the raw template; fall back to the expanded value only when
    the raw yaml itself stores the key as a literal (no new exposure).
    """
    from hermes_cli.model_assignment import drop_model_key
    try:
        _stored, raw_entry = find_provider_entry(read_raw_config().get("providers"), provider)
    except Exception:
        raw_entry = None
    if not isinstance(raw_entry, dict):
        raw_entry = {}
    key_env = str(raw_entry.get("key_env") or "").strip()
    if key_env:
        model_cfg["key_env"] = key_env
        # #88990: carry the credential POINTER, never a resolved secret. Masked, not dropped, under
        # Remote Config: an inherited inline key outranks key_env at runtime.
        drop_model_key(model_cfg, "api_key")
    elif isinstance(provider_entry, dict) and provider_entry.get("api_key"):
        raw_key = str(raw_entry.get("api_key") or "").strip()
        model_cfg["api_key"] = raw_key if raw_key.startswith("${") and raw_key.endswith("}") else provider_entry["api_key"]


def _apply_nous_gateway_defaults(cfg: dict) -> list:
    """Mirror the CLI's post-model-selection behaviour when switching main to Nous: route
    *unconfigured* tools through the Nous Tool Gateway. Purely additive — tools with a direct
    key or explicit backend are skipped. Failures never block saving the assignment."""
    try:
        from hermes_cli.nous_subscription import apply_nous_managed_defaults
        from tools.toolsets import _get_platform_tools

        enabled = _get_platform_tools(cfg, "cli", include_default_mcp_servers=False)
        return sorted(apply_nous_managed_defaults(cfg, enabled_toolsets=enabled, force_fresh=True))
    except Exception:
        _log.debug("apply_nous_managed_defaults skipped", exc_info=True)
        return []


def _endpoint_known_to_config(cfg: dict, base_url: str) -> bool:
    """True when *base_url* is already an endpoint fact in *cfg*: the inline ``model.base_url``,
    a ``providers.<slug>`` entry, or a ``custom_providers`` row. Comparison is trailing-slash
    and case insensitive (``_save_custom_provider`` dedups the same way)."""
    wanted = str(base_url or "").strip().rstrip("/").lower()
    if not wanted:
        return False

    def _matches(value: Any) -> bool:
        return str(value or "").strip().rstrip("/").lower() == wanted

    model_cfg = cfg.get("model")
    if isinstance(model_cfg, dict) and _matches(model_cfg.get("base_url")):
        return True
    for section_key in ("providers", "custom_providers"):
        section = cfg.get(section_key)
        entries: Any = section if isinstance(section, list) else (
            list(section.values()) if isinstance(section, dict) else [])
        for entry in entries:
            if isinstance(entry, dict) and _matches(entry.get("base_url") or entry.get("url") or entry.get("api")):
                return True
    return False


def _register_custom_endpoint(base_url: str, api_key: str, model: str) -> None:
    """Register a named ``custom_providers`` entry for a custom/local endpoint (mirrors the
    ``hermes model`` custom flow) so the picker gets a proper ready row instead of a "needs
    setup" dead-end. Dedups by base_url; never blocks the already-persisted assignment.

    SKIPPED when the endpoint is already a fact in the config (#76324): the CLI gateway setup
    writes ``provider: custom`` with an inline ``base_url`` + ``api_mode``, and re-registering
    that same endpoint as a named ``custom:<slug>`` row on every dashboard re-save is what let
    the picker rewrite the CLI's shape into ``custom:<slug>`` + ``base_url: ''``. Only a
    GENUINELY new endpoint gets a named row. A ``${VAR}`` ``api_key`` (the main slot already
    saved the secret to ``.env``) becomes the row's ``key_env`` (#77471).
    """
    try:
        from hermes_cli.main_provider_setup import _auto_provider_name, _save_custom_provider

        from hermes_cli.config_secret_refs import is_env_reference
        key_env = api_key.strip()[2:-1] if is_env_reference(api_key) else ""
        _save_custom_provider(base_url, "" if key_env else api_key, model, name=_auto_provider_name(base_url),
                              key_env=key_env)
    except Exception:
        _log.debug("custom_providers registration skipped", exc_info=True)


def _stale_aux_pins(cfg: dict, new_provider: str) -> list:
    """Aux slots still pinned to a *different* provider than the new main one.

    Switching main never touches aux pins (independent, sticky per-task overrides) — a user
    leaving a now-unpaid provider keeps paying 402s on background calls until they reset
    them. We never auto-clear (pinning aux is legitimate) but report them so the UI can
    offer a "reset to main" nudge.
    """
    stale_aux: list[dict] = []
    aux_cfg = cfg.get("auxiliary", {})
    if not isinstance(aux_cfg, dict):
        return stale_aux
    for slot in _aux_task_slots():
        slot_cfg = aux_cfg.get(slot)
        if not isinstance(slot_cfg, dict):
            continue
        slot_provider = str(slot_cfg.get("provider", "") or "").strip()
        # "main" is an alias for the active main provider (auxiliary_client._normalize_aux_provider):
        # it follows the switch and is never a stale pin.
        if slot_provider and slot_provider.lower() not in {"auto", "", "main"} and slot_provider.lower() != new_provider:
            # A pin on a private/LAN endpoint (per-task base_url, e.g. a home Ollama box) never bills
            # a provider, so a main switch does not orphan it.
            if is_local_server(slot_cfg.get("base_url"), slot_provider):
                continue
            stale_aux.append({
                "task": slot, "provider": slot_provider, "model": str(slot_cfg.get("model", "") or ""),
            })
    return stale_aux


def _provider_entry(cfg: dict, provider: str) -> Any:
    providers_cfg = cfg.get("providers")
    return providers_cfg.get(provider) if isinstance(providers_cfg, dict) else None


def _prepare_main_assignment(cfg: dict, provider: str, model: str, base_url: str, api_key: str) -> "tuple[str, ModelSwitchResult]":
    """Validation half of a main-slot assignment: ``(effective base_url, switch result)``.
    ``switch_model`` fetches catalogs / probes endpoints, so callers run this BEFORE taking
    ``CONFIG_MUTATION_LOCK``; it writes nothing."""
    from hermes_cli.model_assignment import is_explicit_custom_endpoint, normalize_main_model_assignment
    if not provider or not model:
        raise HTTPException(status_code=400, detail="provider and model required for main")
    explicit_endpoint = is_explicit_custom_endpoint(provider, base_url)
    if explicit_endpoint:
        # The Local / custom endpoint wizard: the submitted URL IS the route. Normalizing would
        # recover a bare ``custom`` onto the first named custom provider and keep ITS URL (#145466).
        provider, model = provider.strip(), model.strip()
    else:
        provider, model = normalize_main_model_assignment(provider, model)
    provider_entry = _provider_entry(cfg, provider)
    if not base_url and isinstance(provider_entry, dict) and provider_entry.get("base_url"):
        base_url = str(provider_entry.get("base_url") or "").strip()
    return base_url, _validated_main_model_selection(
        cfg, provider, model, base_url, api_key, explicit_endpoint=explicit_endpoint)


def _apply_main_assignment_sync(cfg: dict, provider: str, model: str, base_url: str, api_key: str,
                                prepared: "Optional[tuple[str, ModelSwitchResult]]" = None) -> dict:
    from hermes_cli.config import save_config
    from hermes_cli.free_tier_bootstrap import reconcile_record
    from hermes_cli.model_assignment import (
        BARE_CUSTOM_SELECTORS, apply_main_model_assignment, entry_points_elsewhere, is_explicit_custom_endpoint,
    )
    from hermes_cli.model_switch_providers import alias_credential_on_disk
    # Recorded from the SUBMITTED args, before preparation fills a URL from a named entry.
    explicit_endpoint = is_explicit_custom_endpoint(provider, base_url)
    base_url, result = prepared or _prepare_main_assignment(cfg, provider, model, base_url, api_key)
    provider, model = result.target_provider, result.new_model
    provider_entry = _provider_entry(cfg, provider)
    # Snapshot BEFORE the new assignment overwrites cfg["model"]: this is the state the user
    # (CLI setup, a prior dashboard save) already had on disk, and it decides whether the
    # endpoint is genuinely NEW (register a named custom_providers row) or already known
    # (keep the existing shape — #76324).
    provider_lc = provider.strip().lower()
    endpoint_already_known = (
        provider_lc in BARE_CUSTOM_SELECTORS and bool(base_url) and _endpoint_known_to_config(cfg, base_url))
    # The submitted key goes to .env; model.api_key and the registered row hold only its reference.
    stored_key, env_name, shared_envs = api_key, "", []
    if api_key.strip():
        from hermes_cli.config_secret_refs import (
            endpoint_api_key_env, known_endpoint_key_env, secret_ref_for, shared_endpoint_key_envs,
        )
        shared_envs = shared_endpoint_key_envs(cfg, result.base_url)
        # A row already registered for this endpoint keeps its variable, so model.api_key and the
        # row read the same key instead of two copies drifting apart.
        env_name = known_endpoint_key_env(cfg, result.base_url) or endpoint_api_key_env(result.base_url)
        try:
            stored_key = secret_ref_for(env_name, api_key.strip(), result.base_url)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    model_cfg = apply_main_model_assignment(cfg.get("model", {}), result, stored_key)
    # A picked alias's own key pointer (applied by the canonical shape) outranks any entry's: another
    # ``providers:`` block at the alias URL hydrating here would relaunch the pick on that account.
    alias_credential = alias_credential_on_disk(None, result)
    alias_owned = bool(alias_credential) and all(model_cfg.get(k) == v for k, v in alias_credential.items())
    if not alias_owned and not (explicit_endpoint and entry_points_elsewhere(provider_entry, base_url)):
        # A submitted endpoint carries its own key (or none); a ``providers.custom`` block for
        # ANOTHER host shares the selector's name, and hydrating from it would pair the new URL with
        # that host's key. A block for the same host (its ``key_env``) still supplies the credential.
        _resolve_assignment_credentials(model_cfg, provider, provider_entry)
    cfg["model"] = model_cfg
    if shared_envs and stored_key != api_key:
        # This endpoint's rows (and the key_env just copied from one) leave the variable it shares
        # with another endpoint for the one holding the submitted key.
        from hermes_cli.config_secret_refs import repoint_endpoint_key_env
        for shared_env in shared_envs:
            repoint_endpoint_key_env(cfg, result.base_url, shared_env, env_name)

    new_provider = provider.strip().lower()
    gateway_tools = _apply_nous_gateway_defaults(cfg) if new_provider == "nous" else []
    # One route: a model.* key locked by the time the save runs (even after the preflight guard
    # above, or on its CAS retry) refuses the whole save instead of being omitted from it.
    with refusing_locked_omissions("model"):
        save_config(cfg)
    if new_provider in BARE_CUSTOM_SELECTORS and base_url and not endpoint_already_known:
        _register_custom_endpoint(base_url, stored_key, model)
    # The serve process's boot record may still say "nothing configured"; the chat gates on it.
    reconcile_record()

    return {
        "ok": True,
        "scope": "main",
        "provider": provider,
        "model": model,
        "base_url": model_cfg.get("base_url", ""),
        "gateway_tools": gateway_tools,
        "stale_aux": _stale_aux_pins(cfg, new_provider),
    }


# "Field omitted" sentinel for optional assignment fields whose None means "clear".
_UNSET: Any = object()


def _normalize_aux_reasoning_effort(value: Optional[str]) -> Optional[str]:
    """``auxiliary.<task>.reasoning_effort`` value for an assignment: None clears (inherit), else the
    canonical level (``none`` for a disable), 400 on an unknown level."""
    if value is None:
        return None
    from hermes_constants import parse_reasoning_effort
    parsed = parse_reasoning_effort(value)
    if parsed is None:
        from hermes_constants import VALID_REASONING_EFFORTS
        raise HTTPException(status_code=400,
                            detail=f"reasoning_effort must be one of: none, {', '.join(VALID_REASONING_EFFORTS)}")
    return "none" if parsed.get("enabled") is False else parsed["effort"]


def _aux_default_effort(slot: str) -> str:
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    block = (DEFAULT_CONFIG.get("auxiliary") or {}).get(slot)
    return str(block.get("reasoning_effort") or "") if isinstance(block, dict) else ""


def _refuse_unwritable_aux_keys(slots: list, api_key: str) -> None:
    """400 before ANY slot's key reaches ``.env`` when the write lock forbids one slot's variable,
    so an all-tasks save never leaves an earlier slot's line behind with config.yaml unsaved."""
    from hermes_cli.config import require_env_writable
    from hermes_cli.config_secret_refs import aux_api_key_env, is_env_reference, refs_supported
    if is_env_reference(api_key) or not refs_supported():
        return
    for slot in slots:
        try:
            require_env_writable(aux_api_key_env(slot), "set")
        except ValueError as exc:  # the refusal names the variable, never the key
            raise HTTPException(status_code=400, detail=str(exc)) from exc


def _apply_aux_assignment_sync(cfg: dict, provider: str, model: str, task: str, base_url: str, api_key: str,
                               reasoning_effort: Optional[str] = _UNSET) -> dict:
    from hermes_cli.config import save_config
    aux = cfg.get("auxiliary")
    if not isinstance(aux, dict):
        aux = {}

    def _slot(slot: str) -> dict:
        slot_cfg = aux.get(slot)
        return slot_cfg if isinstance(slot_cfg, dict) else {}

    effort = _normalize_aux_reasoning_effort(reasoning_effort) if reasoning_effort is not _UNSET else _UNSET
    slots = _aux_task_slots()

    if task == "__reset__":
        # Reset every slot to provider="auto", model="", no effort override — keeps other fields intact.
        for slot in slots:
            slot_cfg = _slot(slot)
            slot_cfg["provider"] = "auto"
            slot_cfg["model"] = ""
            slot_cfg.pop("reasoning_effort", None)
            slot_cfg.pop("base_url", None)
            clear_model_endpoint_credentials(slot_cfg)
            aux[slot] = slot_cfg
        cfg["auxiliary"] = aux
        save_config(cfg)
        return {"ok": True, "scope": "auxiliary", "reset": True}

    if not provider:
        raise HTTPException(status_code=400, detail="provider required for auxiliary")

    targets = [task] if task else list(slots)
    new_provider = provider.strip().lower()
    if base_url and api_key:
        _refuse_unwritable_aux_keys([slot for slot in targets if slot in slots], api_key)
    for slot in targets:
        if slot not in slots:
            raise HTTPException(status_code=400, detail=f"unknown auxiliary task: {slot}")
        slot_cfg = _slot(slot)
        prev_provider = str(slot_cfg.get("provider") or "").strip().lower()
        keeps_old_url = not base_url and (new_provider == prev_provider or new_provider == "custom")
        clear_aux_credentials_on_route_change(
            slot_cfg, provider, base_url or (slot_cfg.get("base_url") if keeps_old_url else ""))
        slot_cfg["provider"] = provider
        slot_cfg["model"] = model
        if base_url:
            # Sibling of the main-slot endpoint handling: an aux assignment for a custom/local
            # endpoint must carry its own base_url/api_key (the auxiliary resolver reads
            # auxiliary.<task>.base_url/api_key), or it silently rebinds to model.base_url and
            # breaks once the main slot switches away.
            # The auxiliary resolver already reads auxiliary.<task>.base_url/api_key
            # (_resolve_task_provider_model), so persisting them here is what actually wires the endpoint
            # in. See #65254.
            if not api_key and not same_base_url_origin(str(slot_cfg.get("base_url") or ""), base_url):
                # The slot's stored key was entered for its previous host, not this one.
                clear_model_endpoint_credentials(slot_cfg, clear_api_mode=False)
            slot_cfg["base_url"] = base_url
            if api_key:
                from hermes_cli.config_secret_refs import aux_api_key_env, secret_ref_for
                try:
                    slot_cfg["api_key"] = secret_ref_for(aux_api_key_env(slot), api_key)
                except ValueError as exc:  # .env write lock: the refusal names the variable, never the key
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
        elif not keeps_old_url:
            slot_cfg.pop("base_url", None)
        if effort is None:
            # "Inherit" is an explicit "" where the slot ships a default (voice_chat: none); popping
            # the key would bring that default straight back.
            if _aux_default_effort(slot):
                slot_cfg["reasoning_effort"] = ""
            else:
                slot_cfg.pop("reasoning_effort", None)
        elif effort is not _UNSET:
            slot_cfg["reasoning_effort"] = effort
        aux[slot] = slot_cfg

    cfg["auxiliary"] = aux
    save_config(cfg)
    result = {"ok": True, "scope": "auxiliary", "tasks": targets, "provider": provider, "model": model}
    if effort is not _UNSET:
        result["reasoning_effort"] = effort
    return result


def _apply_model_assignment_sync(
    scope: str, provider: str, model: str, task: str, base_url: str, api_key: str = "",
    reasoning_effort: Optional[str] = _UNSET, prepared: "Optional[tuple[str, ModelSwitchResult]]" = None,
):
    """Synchronous body of POST /api/model/set.

    Runs inside ``_profile_scope`` (worker thread) so every load_config/save_config lands in
    the requested profile. Raises HTTPException for validation errors. ``prepared`` is a
    ``_prepare_main_assignment`` result computed outside the config lock.
    """
    from hermes_cli.config import load_config
    cfg = load_config()
    if scope == "main":
        return _apply_main_assignment_sync(cfg, provider, model, base_url, api_key, prepared)
    return _apply_aux_assignment_sync(cfg, provider, model, task, base_url, api_key, reasoning_effort)


def _infer_provider_on_model_change(model_val: str, prev_provider: str) -> tuple[str, str]:
    """Infer which provider serves ``model_val`` when the flat Config-page Model field changes.

    Returns ``(provider, model)``; ``provider`` is empty when no switch is warranted. Signals,
    in order: curated-catalog detection (``detect_provider_for_model``), then the vendor-slug
    heuristic — a ``vendor/model`` slug cannot belong to a non-aggregator provider (e.g.
    ``ollama-local``), so return the sentinel ``"openrouter"``; the caller's
    ``model_assignment.normalize_main_model_assignment`` resolves the real aggregator (keeps the current one).
    """
    name = (model_val or "").strip()
    if not name:
        return "", name
    try:
        from hermes_cli.models import _AGGREGATOR_PROVIDERS, detect_provider_for_model, normalize_provider
    except Exception:
        return "", name

    try:
        detected = detect_provider_for_model(name, prev_provider)
    except Exception:
        detected = None
    if detected:
        return detected[0], detected[1]

    if "/" in name:
        try:
            from hermes_cli.models_detect import provider_has_credentials

            cur_is_aggregator = normalize_provider(prev_provider) in _AGGREGATOR_PROVIDERS
            # A vendor slug on a native provider is a guess at an aggregator; never guess one the
            # user has no key for — that silently writes a metered provider into config.yaml.
            if not cur_is_aggregator and provider_has_credentials("openrouter"):
                return "openrouter", name
        except Exception:
            pass
    return "", name


def _denormalize_config_from_web(config: dict[str, Any]) -> dict[str, Any]:
    """Reverse ``_normalize_config_for_web`` before saving.

    Reconstructs ``model`` as a dict from the on-disk config to recover subkeys (provider,
    base_url, api_mode, ...) the GET response stripped. When the model name actually changed,
    re-detects the serving provider and routes through the assignment chokepoints (a user
    picking an OpenRouter model while on ``ollama-local`` would otherwise keep the stale
    provider and 404); saving unrelated fields never overwrites an explicit provider.

    ``model_context_length`` is written back as ``context_length`` (0 = auto-detect, key
    removed). A partial update (Settings autosave diff) that OMITS the key means "unchanged"
    and must leave the on-disk override alone — not be treated as an explicit 0.
    """
    from hermes_cli.config import load_config
    config = dict(config)
    config.pop("_model_meta", None)

    ctx_sent = "model_context_length" in config
    ctx_override = config.pop("model_context_length", 0)
    if not isinstance(ctx_override, int):
        try:
            ctx_override = int(ctx_override)
        except (TypeError, ValueError):
            ctx_override = 0

    model_val = config.get("model")
    has_model = isinstance(model_val, str) and bool(model_val)
    if not (has_model or ctx_sent):
        return config
    try:
        disk_cfg = load_config()
    except Exception:
        return config  # can't read disk config — just use the string form
    # Only the disk READ has a fallback. A validation rejection below must propagate as its
    # HTTPException(400): swallowing it here left ``model`` a flat string, and the caller's
    # deep-merge then overwrote the whole on-disk ``model:`` dict (provider, base_url, slots).
    disk_model = disk_cfg.get("model")
    if isinstance(disk_model, dict):
        if has_model:
            prev_default = str(disk_model.get("default") or "").strip()
            prev_provider = str(disk_model.get("provider") or "").strip()
            if model_val != prev_default and prev_provider:
                new_provider, resolved_model = _infer_provider_on_model_change(model_val, prev_provider)
                if new_provider and new_provider.strip().lower() != prev_provider.lower():
                    from hermes_cli.model_assignment import apply_main_model_assignment, normalize_main_model_assignment
                    norm_provider, norm_model = normalize_main_model_assignment(new_provider, resolved_model)
                    result = _validated_main_model_selection(disk_cfg, norm_provider, norm_model)
                    disk_model = apply_main_model_assignment(disk_model, result)
                    model_val = result.new_model
            disk_model["default"] = model_val
        if ctx_sent:
            if ctx_override > 0:
                disk_model["context_length"] = ctx_override
            else:
                disk_model.pop("context_length", None)
        config["model"] = disk_model
    elif ctx_sent and ctx_override > 0:
        # Model was a bare string (or absent) — upgrade to a dict for the override.
        if has_model:
            default = model_val
        elif isinstance(disk_model, str) and disk_model:
            default = disk_model
        else:
            default = ""
        config["model"] = {"default": default, "context_length": ctx_override}
    return config
