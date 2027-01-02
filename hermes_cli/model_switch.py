"""Shared model-switching logic for the CLI and gateway /model commands.

Pipeline: parse flags -> alias resolution -> provider resolution -> credential resolution ->
normalize model name -> metadata lookup -> build result. Provider switching uses ``--provider``
exclusively; colons are reserved for OpenRouter variant suffixes (``:free``, ``:extended``)."""

from __future__ import annotations

import logging
import os
import re
import urllib.parse
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional

from hermes_cli.providers import (
    LLAMACPP_ALIASES, ProviderDef, custom_provider_aliases, determine_api_mode, get_label, managed_local_identity,
    host_mandated_api_mode, is_aggregator, moves_to_managed_local, normalize_provider, overlay_profile_id, resolve_provider_full)
from hermes_cli.model_normalize import normalize_model_for_provider, strip_ollama_prefix
from agent.models_dev import (
    ModelCapabilities, ModelInfo, get_model_capabilities, get_model_info, list_provider_models)
from utils import base_url_host_matches, base_url_hostname, base_url_origin
# Re-exported: callers/tests patch hermes_cli.model_switch.<name>.
from hermes_cli.model_switch_providers import (
    _extra_headers_from_config, _saved_entry_on_other_origin, alias_credential_on_disk, alias_route_provider,
    list_authenticated_providers, named_alias_needs_custom_route, user_alias_table)
from hermes_cli.route_identity import normalize_route_base_url


logger = logging.getLogger(__name__)


def _declared_model_ids(value: Any) -> list[str]:
    """Configured model IDs from ``{"id": {...}}``, ``["a", "b"]``, ``[{"id"|"name": ...}]`` or ``"a"``."""
    if isinstance(value, str):
        candidates: Any = [value]
    elif isinstance(value, dict):
        # Pre-fix Hermes wrote sentinel keys inside the user-facing ``models`` mapping.
        candidates = (k for k in value if k not in ("__explicit_model_allowlist__", "__discovered_model_catalog__"))
    elif isinstance(value, (list, tuple)):
        candidates = (_declared_item_id(item) if isinstance(item, dict) else item for item in value)
    else:
        return []
    ids: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue  # non-str items are dropped
        model_id = candidate.strip()
        if model_id and model_id.lower() not in seen:
            seen.add(model_id.lower())
            ids.append(model_id)
    return ids


def _declared_item_id(item: dict) -> Any:
    """``id`` of a ``[{"id": ...}]`` entry, falling back to ``name`` when blank/missing."""
    model_id = item.get("id")
    return model_id if isinstance(model_id, str) and model_id.strip() else item.get("name")


def _entry_models_discovered(entry: Any) -> bool:
    """True when the entry's ``models`` mapping was auto-discovered by Hermes.

    Current shape: entry-level ``models_discovered: true``. Older versions wrote an in-mapping
    ``__discovered_model_catalog__: true`` sentinel — accepted on read (the next save migrates it)."""
    if not isinstance(entry, dict):
        return False
    models = entry.get("models")
    return entry.get("models_discovered") is True or (
        isinstance(models, dict) and models.get("__discovered_model_catalog__") is True)


def _models_config_is_allowlist(value: Any, discovered: bool = False) -> bool:
    """True when ``models:`` is an intentional ID allowlist.

    A mapping like ``{model_id: {context_length: N}}`` is per-model *metadata* written by
    ``_save_custom_provider`` / the wizard, not a catalog narrow (treating it as one made GUI
    pickers show only the saved default for keyless Ollama while the CLI live-probed). List and
    string shapes remain allowlists for no-key endpoints; pin a dict catalog with
    ``discover_models: false``. A catalog Hermes itself persisted (``discovered``) is never a pin."""
    if discovered:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return bool(_declared_model_ids(value))
    return False  # None, dict (per-model metadata), or anything else


def _bare_custom_provider_def(current_base_url: str) -> Optional[ProviderDef]:
    """ProviderDef for a direct ``model.provider: custom`` endpoint."""
    base_url = _clean(current_base_url)
    if not base_url:
        return None
    return ProviderDef(
        id="custom", name="Custom endpoint", transport="openai_chat", api_key_env_vars=(),
        base_url=base_url, is_aggregator=False, auth_type="api_key", source="model-config")


# --- Non-agentic model warning

_HERMES_MODEL_WARNING = (
    "Nous Research Hermes 3 & 4 models are NOT agentic and are not designed "
    "for use with Hermes Agent. They lack the tool-calling capabilities "
    "required for agent workflows. Consider using an agentic model instead "
    "(Claude, GPT, Gemini, DeepSeek, etc.).")

# Match only the real Nous Research Hermes 3 / 4 chat families; a bare substring check
# false-positived on tool-capable local Modelfiles like ``hermes-brain:qwen3-14b-ctx16k``.
#   match:    NousResearch/Hermes-3-Llama-3.1-70B, hermes-4-405b, openrouter/hermes3:70b
#   no match: hermes-brain:qwen3-14b-ctx16k, qwen3:14b, claude-opus-4-6
_NOUS_HERMES_NON_AGENTIC_RE = re.compile(r"(?:^|[/:])hermes[-_ ]?[34](?:[-_.:]|$)", re.IGNORECASE)


# Opaque proxy model IDs (Palantir Foundry: ``ri.language-model-service..language-model.<slug>``)
# are noise in status output; the provider_label already carries the routing context. Stripped
# for DISPLAY ONLY — never for wire-side comparison, persistence, config writes or alias lookup.
_OPAQUE_MODEL_PREFIXES: tuple[str, ...] = ("ri.language-model-service..language-model.",)


def format_model_for_display(model_name: str) -> str:
    """Human-friendly form of *model_name* for CLI status output (display only, never wire-side)."""
    for prefix in _OPAQUE_MODEL_PREFIXES:
        if model_name and model_name.startswith(prefix):
            return model_name[len(prefix):] or model_name
    return model_name


def is_nous_hermes_non_agentic(model_name: str) -> bool:
    """True if *model_name* is a real Nous Hermes 3/4 chat model (single owner; cli.py uses it too)."""
    return bool(model_name and _NOUS_HERMES_NON_AGENTIC_RE.search(model_name))


def _check_hermes_model_warning(model_name: str) -> str:
    """Warning string if *model_name* is a Nous Hermes 3/4 chat model, else ""."""
    return _HERMES_MODEL_WARNING if is_nous_hermes_non_agentic(model_name) else ""


# --- Model aliases -- short names -> (vendor, family) with NO version numbers,
# resolved dynamically against the live models.dev catalog.

class ModelIdentity(NamedTuple):
    """Vendor slug and family prefix used for catalog resolution."""
    vendor: str
    family: str


MODEL_ALIASES: dict[str, ModelIdentity] = {
    "sonnet":    ModelIdentity("anthropic", "claude-sonnet"),
    "opus":      ModelIdentity("anthropic", "claude-opus"),
    "haiku":     ModelIdentity("anthropic", "claude-haiku"),
    "claude":    ModelIdentity("anthropic", "claude"),
    "gpt5":      ModelIdentity("openai", "gpt-5"),
    "gpt":       ModelIdentity("openai", "gpt"),
    "codex":     ModelIdentity("openai", "codex"),
    "o3":        ModelIdentity("openai", "o3"),
    "o4":        ModelIdentity("openai", "o4"),
    "gemini":    ModelIdentity("google", "gemini"),
    "deepseek":  ModelIdentity("deepseek", "deepseek-chat"),
    "grok":      ModelIdentity("x-ai", "grok"),
    "llama":     ModelIdentity("meta-llama", "llama"),
    "qwen":      ModelIdentity("qwen", "qwen"),
    "minimax":   ModelIdentity("minimax", "minimax"),
    "nemotron":  ModelIdentity("nvidia", "nemotron"),
    "kimi":      ModelIdentity("moonshotai", "kimi"),
    "glm":       ModelIdentity("z-ai", "glm"),
    "step":      ModelIdentity("stepfun", "step"),
    "mimo":      ModelIdentity("xiaomi", "mimo"),
    "trinity":   ModelIdentity("arcee-ai", "trinity")}


# --- Direct aliases — exact model+provider+base_url for endpoints outside the
# models.dev catalog (Ollama Cloud, local servers). Checked BEFORE catalog
# resolution; loaded from config.yaml ``model_aliases:`` / ``model.aliases``.

class DirectAlias(NamedTuple):
    """Exact model mapping that bypasses catalog resolution.

    ``api_key`` / ``key_env`` carry the alias endpoint's OWN credential. Without them the switch
    would keep the *default* provider's key, which 401s against the alias host and sends that
    provider's secret to an unrelated third party. Both default so positional
    ``DirectAlias(model, provider, base_url)`` keeps working.

    See #83612.
    """
    model: str
    provider: str
    base_url: str
    api_key: str = ""
    key_env: str = ""


# Built-in direct aliases (extended via config.yaml model_aliases:)
_BUILTIN_DIRECT_ALIASES: dict[str, DirectAlias] = {}


def _clean(value: Any) -> str:
    """``str(value or "").strip()`` — the config-field normaliser used throughout this module."""
    return str(value or "").strip()

# Merged dict (builtins + user config); populated by _load_direct_aliases()
DIRECT_ALIASES: dict[str, DirectAlias] = {}


def _load_direct_aliases(cfg: Optional[dict] = None) -> dict[str, DirectAlias]:
    """Load direct aliases from config.yaml (or from the caller's *cfg* snapshot).

    ``model_aliases:`` entries are dicts (``model``, ``provider``, ``base_url``, optional
    ``api_key`` — literal or ``"${VAR}"`` — / ``key_env``); with neither credential field the key
    is resolved from the alias HOST, never from the previously active provider. ``model.aliases``
    never overrides ``model_aliases``; its string entries (``ds-flash: deepseek/deepseek-v4-flash``)
    take the provider from the ``provider/`` prefix, else the current provider.

    See #83612.
    """
    merged = dict(_BUILTIN_DIRECT_ALIASES)
    try:
        if cfg is None:
            from hermes_cli.config import load_config
            cfg = load_config()
        model_section = cfg.get("model", {})
        current_provider = model_section.get("provider", "") if isinstance(model_section, dict) else ""
        for key, (section, value) in user_alias_table(cfg, merged).items():
            if section == "model_aliases":
                merged[key] = DirectAlias(
                    model=value.get("model", ""), provider=value.get("provider", "custom"),
                    base_url=value.get("base_url", ""), api_key=_clean(value.get("api_key", "")),
                    key_env=_clean(value.get("key_env", "")))
            elif isinstance(value, dict):
                merged[key] = DirectAlias(
                    model=_clean(value.get("model")), provider=_clean(value.get("provider")) or current_provider or "custom",
                    base_url=_clean(value.get("base_url", "")), api_key=_clean(value.get("api_key", "")),
                    key_env=_clean(value.get("key_env", "")))
            else:
                val = value.strip()
                provider, model = val.split("/", 1) if "/" in val else (current_provider, val)
                merged[key] = DirectAlias(model=model.strip(), provider=provider.strip() or current_provider, base_url="")
    except Exception:
        pass
    return merged


# Identity of the config the cached aliases were built from. The cache is process-global but its
# source is profile-local: unkeyed, the first profile to resolve an alias would pin its definitions
# — and, since entries carry `api_key`, its credentials — for every later profile. Same shape
# `load_config()` keys on, so a profile switch (path) and a key rotation (mtime/size) both invalidate.
_DIRECT_ALIAS_IDENTITY: Optional[tuple] = None
# Copy of what the loader last produced. Callers and tests seed DIRECT_ALIASES both by rebinding
# and by editing in place, so only comparing against what we wrote tells our stale cache from
# someone else's contents.
_DIRECT_ALIAS_LOADED: Optional[dict] = None


def _direct_alias_source_identity() -> Optional[tuple]:
    """Identity of the active profile's alias source; None means "do not reuse the cache"."""
    try:
        from hermes_constants import get_config_path
        path = get_config_path()
    except Exception:
        return None
    from hermes_cli.config_backend import config_cache_version
    try:
        version = config_cache_version(path)
    except OSError:
        # A missing config is still a definite identity for this profile.
        return (str(path), None)
    except Exception:
        return None
    return (str(path), version)


def _ensure_direct_aliases() -> None:
    """Load direct aliases for the ACTIVE profile, caching per config identity.

    Mutates DIRECT_ALIASES in place (never rebinds) so ``from ... import DIRECT_ALIASES``
    references in callers stay valid."""
    global _DIRECT_ALIAS_IDENTITY, _DIRECT_ALIAS_LOADED
    identity = _direct_alias_source_identity()
    if DIRECT_ALIASES and (
        # Contents are not what we loaded — seeded or edited by a caller. Not ours to discard.
        DIRECT_ALIASES != _DIRECT_ALIAS_LOADED
        # Ours, and still the same config file at the same signature.
        or (identity is not None and identity == _DIRECT_ALIAS_IDENTITY)):
        return
    loaded = _load_direct_aliases()
    DIRECT_ALIASES.clear()
    DIRECT_ALIASES.update(loaded)
    _DIRECT_ALIAS_IDENTITY = identity
    _DIRECT_ALIAS_LOADED = dict(loaded)


def direct_alias_api_key(alias: DirectAlias) -> str:
    """Resolve a direct alias's own credential, or "" when it has none.

    Precedence: ``api_key: "${VAR}"`` (env indirection) > literal ``api_key`` > ``key_env``.
    Env reads go through the per-profile secret scope: a raw ``os.environ`` read hands this
    profile whatever key the process env holds — another profile's, under the multiplexed gateway."""
    raw = (alias.api_key or "").strip()
    if raw.startswith("${") and raw.endswith("}"):
        return _scoped_key_env(raw[2:-1].strip())
    if raw:
        return raw
    return _scoped_key_env((alias.key_env or "").strip())


def direct_alias_runtime_request(alias: DirectAlias) -> tuple[str, Optional[str]]:
    """``(requested_provider, explicit_api_key)`` for resolving *alias*.

    Single owner of the invariant that a URL-bearing direct alias resolves its credential for
    the alias HOST, never for its provider label: a label like ``anthropic`` on an unrelated URL
    would otherwise reach that provider's explicit-runtime branch and put the live vendor token
    on the foreign wire. Bare ``custom`` is host-gated, so an authoritative URL still resolves
    its vendor key and a foreign one resolves none. An alias with no base_url keeps its label —
    there is no foreign host, and the label is the only routing information.

    See #28660.
    """
    return ("custom" if alias.base_url else (alias.provider or "custom")), direct_alias_api_key(alias) or None


# Hosts where plaintext HTTP is not a downgrade — no network hop to intercept.
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def _may_reuse_session_credential(session_base_url: str, alias_base_url: str) -> bool:
    """Whether the session's key may follow a switch to *alias_base_url*.

    Same hostname is NOT sufficient: ``http://h`` and ``https://h:8443`` are different trust
    boundaries, and an alias that drops the scheme would put a live bearer secret on the wire in
    the clear. Require an identical (scheme, host, port) and refuse plaintext outside loopback."""
    session = base_url_origin(session_base_url)
    alias = base_url_origin(alias_base_url)
    if not session[1] or session != alias:
        return False
    scheme, hostname, _ = alias
    return scheme == "https" or hostname in _LOOPBACK_HOSTS


class StartupModelRoute(NamedTuple):
    """Model/provider pair resolved before an agent is constructed."""
    model: str
    provider: str = ""
    base_url: str = ""
    api_key: str = ""


def resolve_startup_model_route(
    raw_model: str, *, explicit_provider: str = "", current_provider: str = "", pinned_provider: str = "",
    user_providers: Optional[dict] = None,
    custom_providers: Optional[list] = None, alias_config: Optional[dict] = None) -> Optional[StartupModelRoute]:
    """Resolve aliases, ``provider:model`` and configured ``provider/model`` input at startup.

    ``HermesCLI`` is constructed before the interactive ``/model`` pipeline runs; resolving here
    keeps startup from attaching the configured default provider to an explicitly requested
    model. ``provider/model`` strings are consumed only for providers present in user config. When
    ``current_provider`` is a routing aggregator and the raw string is an aggregator-native slug
    (``anthropic/claude-opus-4.6`` on OpenRouter) the input stays on the aggregator — a
    ``providers:`` block for the same vendor must not steal the route. ``alias_config`` is a
    caller's config snapshot to read aliases from instead of the process-global cache. ``pinned_provider``
    is a config-sourced model's provider: a prefix naming another provider (not ``custom:``/``moa:``) stays
    in the model id, as ``hf:`` must on some endpoints, and the runtime refuses an unknown pin (#125578)."""
    raw = _clean(raw_model)
    if not raw:
        return None

    if alias_config is None:
        _ensure_direct_aliases()
    aliases = DIRECT_ALIASES if alias_config is None else _load_direct_aliases(alias_config)
    direct = aliases.get(raw.lower())
    if direct is not None:
        if explicit_provider:
            # An explicit --provider wins over the alias's own label; the alias contributes
            # model/base_url only.
            return StartupModelRoute(model=direct.model, provider=explicit_provider, base_url=direct.base_url)
        alias_provider, alias_key = direct_alias_runtime_request(direct)
        return StartupModelRoute(
            model=direct.model, provider=alias_provider, base_url=direct.base_url, api_key=alias_key or "")

    if explicit_provider:
        return None
    # ``custom:<name>:<model>`` / ``<provider>:<model>`` — the same qualified form ``/model``
    # accepts. Left undecoded, the configured default provider receives the unsplit string as
    # the model name and the whole prompt goes to its endpoint before it 404s (#73943). The
    # configured ids come from the caller's config, the same source the ``/`` branch below uses.
    from hermes_cli.models import parse_model_input
    from hermes_cli.providers import custom_provider_slug, provider_identity, resolve_user_provider
    custom_ids = {custom_provider_slug(str(entry.get("name") or key), str(key))
                  for key, entry in (user_providers or {}).items() if isinstance(entry, dict)}
    custom_ids.update(custom_provider_slug(str(entry.get("name") or ""))
                      for entry in (custom_providers or []) if isinstance(entry, dict) and _clean(entry.get("name")))
    qualified_provider, qualified_model = parse_model_input(raw, "", custom_ids=custom_ids)
    pin = provider_identity(pinned_provider) if _clean(pinned_provider) else "auto"
    from hermes_cli.runtime_provider_custom import custom_endpoint_source
    if _clean(pinned_provider).lower() == "custom" and not (custom_endpoint_source() or resolve_user_provider("custom", user_providers or {})):
        pin = "auto"  # bare custom without an endpoint is the OpenRouter rung, not a pinned endpoint
    if (qualified_provider and pin != "auto" and raw.split(":", 1)[0].strip().lower() not in ("custom", "moa")
            and provider_identity(qualified_provider) != pin):
        return StartupModelRoute(model=raw)
    if qualified_provider:
        return StartupModelRoute(model=qualified_model, provider=qualified_provider)
    if "/" not in raw:
        return None
    prefix, model = (part.strip() for part in raw.split("/", 1))
    if not prefix or not model:
        return None

    if current_provider:
        try:
            from hermes_cli.providers import is_routing_aggregator, normalize_provider as _norm_prov
            if is_routing_aggregator(_norm_prov(current_provider)):
                from hermes_cli.models import _find_openrouter_slug
                if _find_openrouter_slug(raw):
                    return None
        except Exception:
            pass

    configured = {str(name).strip().lower() for name in (user_providers or {}) if str(name).strip()}
    configured.update(
        f"custom:{entry.get('name', '').strip().lower()}"
        for entry in (custom_providers or [])
        if isinstance(entry, dict) and _clean(entry.get("name")))
    try:
        from hermes_cli.models import normalize_provider
        canonical = normalize_provider(prefix)
    except Exception:
        canonical = prefix.lower()

    if prefix.lower() in configured:
        provider = prefix
    elif canonical.lower() in configured:
        provider = canonical
    else:
        return None
    return None if is_aggregator(canonical) else StartupModelRoute(model=model, provider=provider)


# --- Result dataclasses

@dataclass
class ModelSwitchResult:
    """Result of a model switch attempt."""
    success: bool
    new_model: str = ""
    target_provider: str = ""
    provider_changed: bool = False
    api_key: str = ""
    base_url: str = ""
    api_mode: str = ""
    request_overrides: Optional[dict] = None
    error_message: str = ""
    warning_message: str = ""
    provider_label: str = ""
    resolved_via_alias: str = ""
    capabilities: Optional[ModelCapabilities] = None
    runtime_capabilities: Optional[dict[str, bool]] = None
    model_info: Optional[ModelInfo] = None
    is_global: bool = False
    # The resolved direct alias's own ``base_url`` (and its credential) replaced the provider's route. ``resolved_via_alias``
    # alone is also set by a built-in shortcut, an endpointless entry or a process provider's declared id (a plain pick).
    alias_endpoint_applied: bool = False
    local_pick_failed: str = ""  # the managed local server was picked; what failed: "model", "server", "other"


@dataclass(frozen=True)
class ModelFlagParseResult:
    """Parsed flags for a /model command."""
    model_input: str
    explicit_provider: str = ""
    reasoning_effort: str = ""
    is_global: bool = False
    force_refresh: bool = False
    is_session: bool = False
    is_once: bool = False


# --- Flag parsing

_BOOL_FLAGS = {"--global": "is_global", "--session": "is_session", "--refresh": "force_refresh", "--once": "is_once"}
_VALUE_FLAGS = {"--provider": "explicit_provider", "--reasoning": "reasoning_effort"}


def parse_model_flags_detailed(raw_args: str) -> ModelFlagParseResult:
    """Parse /model flags: ``--provider X``, ``--reasoning <level>``, ``--global``, ``--session``,
    ``--refresh``, ``--once``.

    ``--once`` is parsed here but interpreted by each caller (each frontend has its own
    live-session restore hook). ``is_global`` / ``is_session`` are raw flag presences; the
    effective persistence decision belongs to :func:`resolve_persist_behavior`. ``reasoning_effort``
    is the raw level word (validated by :func:`hermes_constants.parse_reasoning_effort` at apply
    time) so a model pick and its effort travel as ONE request on every surface."""
    # Telegram/iOS auto-convert ``--`` to an em/en dash: normalize a single Unicode dash before
    # a flag keyword.
    raw_args = re.sub(r'[\u2012\u2013\u2014\u2015](provider|reasoning|global|session|refresh|once)', r'--\1', raw_args)

    # Hand-rolled: model IDs may contain colons/slashes and the historical parser did not
    # require shell quoting.
    flags: dict[str, bool] = dict.fromkeys(_BOOL_FLAGS.values(), False)
    values: dict[str, str] = dict.fromkeys(_VALUE_FLAGS.values(), "")
    filtered: list[str] = []
    tokens = iter(raw_args.split())
    for tok in tokens:
        if tok in _BOOL_FLAGS:
            flags[_BOOL_FLAGS[tok]] = True
        elif tok in _VALUE_FLAGS and (value := next(tokens, None)) is not None:
            values[_VALUE_FLAGS[tok]] = value
        else:
            filtered.append(tok)  # a trailing bare ``--provider`` stays part of the model text
    return ModelFlagParseResult(model_input=" ".join(filtered).strip(), **values, **flags)


def resolve_persist_behavior(
    is_global: bool, is_session: bool, is_once: bool = False, explicit_provider: str = "") -> bool:
    """Decide whether a ``/model`` switch should persist to ``config.yaml``.

    Order: ``--once`` / ``--session`` -> False; ``--global`` -> True; no default configured yet
    (neither ``model.default`` nor ``model.provider`` — a fresh install's first pick) -> True, so
    the pick does not evaporate into whatever ``*_API_KEY`` is lying around on the next launch;
    ``model.persist_switch_by_default`` -> True (the user's explicit opt-in to persistence);
    ``--provider`` without a persist flag -> False (exploratory). A flat-string ``model`` IS a configured
    default; an unreadable config -> False.

    1. ``--once`` explicitly opts out → ``False`` (next turn only). 2. ``--session`` explicitly opts out →
    ``False`` (this session only). 3. 4. Applies to every surface (CLI, gateway, Desktop picker) so no
    client has to hardcode ``--global``. 5. ``model.persist_switch_by_default: true`` also covers provider picks (a pick between two providers sharing one ``base_url`` is tenant selection on the same backend, not exploration;
    session-scoping it silently serves the next chat with the other twin's key). 6. Without that opt-in, provider switches stay exploratory — the user is trying a different backend for this conversation, not reconfiguring the default. The key defaults to ``False`` (a plain ``/model <name>`` affects only the current session); users who want the old persist-by-default behavior can set it to ``true``; a one-off ``--global`` always persists, and ``--session`` / ``--once`` always opt out. See #86414.
    """
    if is_once or is_session:
        return False
    if is_global:
        return True
    try:
        from hermes_cli.config import load_config
        model_cfg = load_config().get("model")
    except Exception:
        return False
    if isinstance(model_cfg, dict):
        if not (model_cfg.get("default") or model_cfg.get("provider")):
            return True
        if bool(model_cfg.get("persist_switch_by_default", False)):
            return True
        if explicit_provider:
            return False
        return False
    return not model_cfg


# --- Single-owner /model request parsing + effective-model resolution. Surfaces
# (cli.py, gateway/slash_commands.py, tui_gateway/server.py, api_server.py)
# map error codes to their own copy but never re-derive the semantics.

# Error codes emitted by parse_model_switch_args().
MODEL_SWITCH_ERR_ONCE_WITH_GLOBAL = "once_with_global"
MODEL_SWITCH_ERR_ONCE_REQUIRES_TARGET = "once_requires_target"
MODEL_SWITCH_ERR_BAD_REASONING = "bad_reasoning"
MODEL_SWITCH_ERR_RESET_WITH_FLAGS = "reset_with_flags"

# Canonical (surface-neutral) error copy. Surfaces prepend their own decoration ("  ✗ " in the
# CLI, "❌ " in the gateway) but MUST NOT change the core sentence — it is shared user-visible copy.
MODEL_SWITCH_ERROR_TEXT = {
    MODEL_SWITCH_ERR_ONCE_WITH_GLOBAL: "/model --once cannot be combined with --global",
    MODEL_SWITCH_ERR_ONCE_REQUIRES_TARGET: "/model --once requires a model or provider.",
    MODEL_SWITCH_ERR_BAD_REASONING: "/model --reasoning takes none, minimal, low, medium, high, xhigh, max, ultra or persistent.",
    MODEL_SWITCH_ERR_RESET_WITH_FLAGS: (
        "/model reset takes no flags — it clears this session's model override so the "
        "configured default applies again.")}

# ``/model reset`` clears the session's /model override instead of switching to a model named
# "reset". Deliberately NOT aliased to "default": MoA's default preset is literally named
# "default", so ``/model default`` keeps resolving through exact_moa_preset_name(). A model whose
# bare id is "reset" stays reachable by its qualified slug (``vendor/reset``, ``vendor:reset``).
MODEL_SWITCH_RESET_TOKEN = "reset"


@dataclass(frozen=True)
class ModelSwitchRequest:
    """A fully parsed /model command request.

    ``scope`` is the *requested* persistence scope from the flags alone: ``"once"`` |
    ``"session"`` | ``"global"`` | ``"default"`` (the effective decision then belongs to
    :func:`resolve_persist_behavior`). ``errors`` carries ``MODEL_SWITCH_ERR_*`` codes rendered
    via :data:`MODEL_SWITCH_ERROR_TEXT`. ``model_input`` keeps it a drop-in for
    :class:`ModelFlagParseResult` consumers."""
    raw: str
    target: str
    explicit_provider: str = ""
    reasoning_effort: str = ""
    is_global: bool = False
    is_session: bool = False
    is_once: bool = False
    force_refresh: bool = False
    scope: str = "default"
    errors: tuple = ()

    @property
    def model_input(self) -> str:
        return self.target

    def error_messages(self) -> list:
        """Canonical (undercorated) error strings for this request."""
        return [MODEL_SWITCH_ERROR_TEXT[code] for code in self.errors]

    @property
    def is_reset(self) -> bool:
        """``/model reset`` with no flags: clear the session override, keep the conversation."""
        return self.target.strip().lower() == MODEL_SWITCH_RESET_TOKEN and not self.errors


def parse_model_switch_args(raw: str) -> ModelSwitchRequest:
    """The ONE parser for every /model surface: tokenization plus flag-conflict validation.

    ``--once`` + ``--global`` -> ``MODEL_SWITCH_ERR_ONCE_WITH_GLOBAL``; ``--once`` with neither
    a model nor ``--provider`` -> ``MODEL_SWITCH_ERR_ONCE_REQUIRES_TARGET``; an unknown
    ``--reasoning`` level -> ``MODEL_SWITCH_ERR_BAD_REASONING``; ``reset`` with any flag ->
    ``MODEL_SWITCH_ERR_RESET_WITH_FLAGS`` (see :attr:`ModelSwitchRequest.is_reset`). Targets pass through
    untouched (bare names, ``vendor/model``, ``vendor:model``) for :func:`switch_model`."""
    raw = str(raw or "")
    parsed = parse_model_flags_detailed(raw)

    errors: list = []
    if parsed.is_once and parsed.is_global:
        errors.append(MODEL_SWITCH_ERR_ONCE_WITH_GLOBAL)
    if parsed.is_once and not parsed.model_input and not parsed.explicit_provider:
        errors.append(MODEL_SWITCH_ERR_ONCE_REQUIRES_TARGET)
    if parsed.reasoning_effort:
        from hermes_constants import parse_reasoning_effort
        if parse_reasoning_effort(parsed.reasoning_effort) is None:
            errors.append(MODEL_SWITCH_ERR_BAD_REASONING)
    if parsed.model_input.strip().lower() == MODEL_SWITCH_RESET_TOKEN and (
            parsed.explicit_provider or parsed.reasoning_effort or parsed.is_global
            or parsed.is_session or parsed.is_once):
        errors.append(MODEL_SWITCH_ERR_RESET_WITH_FLAGS)
    # First matching flag wins: once > session > global > default.
    scope = next((name for name, on in (("once", parsed.is_once), ("session", parsed.is_session),
                                        ("global", parsed.is_global)) if on), "default")
    return ModelSwitchRequest(
        raw=raw, target=parsed.model_input, scope=scope, errors=tuple(errors),
        **{f: getattr(parsed, f)
           for f in ("explicit_provider", "reasoning_effort", "is_global", "is_session", "is_once", "force_refresh")})


def _effective_model_candidate(value: Any) -> str:
    """Extract a model-name candidate from a str / dict / attr-object."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return _clean(value.get("model"))
    model_attr = getattr(value, "model", None)
    return _clean(model_attr) if model_attr is not None else ""


def resolve_effective_model(
    session_overrides: Any = None, channel_config: Any = None, global_config: Any = "") -> str:
    """Resolve the effective model: session override > channel > global.

    Single owner of the precedence rule gateway/run.py and api_server.py each used to encode.
    Each argument may be a model string, a dict with a ``"model"`` key, or an object with a
    ``.model`` attribute; empty entries fall through to the next tier."""
    for tier in (session_overrides, channel_config, global_config):
        candidate = _effective_model_candidate(tier)
        if candidate:
            return candidate
    return ""


# --- Alias resolution

def _model_sort_key(model_id: str, prefix: str) -> tuple:
    """Sort key preferring higher versions after the family prefix, then ranked suffix tokens.

    With prefix ``"mimo"``: ``mimo-v2.5-pro`` -> (-2.5, 0, 'pro'), ``mimo-v2.5`` -> (-2.5, 1, ''),
    ``mimo-v2-omni`` -> (-2.0, 1, 'omni')."""
    # Strip the prefix (and optional "/" separator for aggregator slugs)
    rest = model_id[len(prefix):].removeprefix("/").lstrip("-").strip()
    nums, suffix_buf = _split_version_suffix(rest)
    suffix = suffix_buf.lower().strip("-_.").strip()

    # YYYYMMDD date stamps (claude-opus-4-20250514) are snapshot markers, not version components,
    # and would dwarf real point versions; keep them as a trailing tiebreaker so bare IDs sort
    # before their dated snapshots and newer snapshots before older. The 19_000_101 threshold
    # reclassifies only 8-digit stamps (mistral-large-2411, gpt-4-0613 keep sorting as versions).
    version_key = tuple(-n for n in nums if n < 19_000_101)  # negate: higher sorts first
    date_stamp = max((n for n in nums if n >= 19_000_101), default=0.0)
    date_key = (0.0, 0.0) if date_stamp == 0.0 else (1.0, -date_stamp)

    # Suffix quality: pro/max/plus/turbo (0) > no suffix / omni / flash / mini (1). "sol" is the
    # flagship tier of the GPT-5.6 series (sol > terra > luna); without it `/model gpt` would
    # tiebreak alphabetically onto luna, the cheapest. GPT-6 put "astra" above "sol": both rank 0 and
    # the alphabetical tiebreak lands on astra, so `/model gpt` still resolves to the flagship.
    suffix_rank = 0 if suffix in ("pro", "max", "plus", "turbo", "sol", "astra") else 1
    return version_key + (suffix_rank, suffix) + date_key


def _split_version_suffix(rest: str) -> tuple[list[float], str]:
    """``"v2.5-pro"`` -> ``([2.5], "pro")``; ``"-omni"`` -> ``([], "omni")``.

    Version tokens are ``v``-optional digit/dot runs separated by ``-``/``_``; a second dot inside
    a run starts a new component; the first character that is neither starts the suffix."""
    nums: list[float] = []
    run, pos = "", 0

    def _flush() -> None:
        nonlocal run
        try:
            nums.append(float(run.rstrip(".")))
        except ValueError:
            pass
        run = ""

    while pos < len(rest):
        ch = rest[pos]
        if ch in "-_.":
            pos += 1
            continue
        if not (ch in "vV" or ch.isdigit()):
            break
        if ch in "vV":
            pos += 1
        while pos < len(rest) and (rest[pos].isdigit() or rest[pos] == "."):
            if rest[pos] == "." and "." in run:
                _flush()
            else:
                run += rest[pos]
            pos += 1
        _flush()
        if pos < len(rest) and rest[pos] not in "-_":
            break
    return nums, rest[pos:]


class AmbiguousAliasError(Exception):
    """Alias family-matches multiple catalog models; caller must disambiguate.

    Raised by :func:`resolve_alias` instead of silently picking one via version-sort heuristics.
    ``candidates`` is sorted best-guess-first (see :func:`_model_sort_key`) for display only."""
    def __init__(self, alias: str, provider: str, candidates: list[str]):
        self.alias = alias
        self.provider = provider
        self.candidates = candidates
        super().__init__(f"alias {alias!r} matches {len(candidates)} models on {provider}")


def _ambiguous_alias_message(err: AmbiguousAliasError) -> str:
    """User-facing disambiguation list for an ambiguous alias."""
    shown = err.candidates[:10]
    lines = "\n".join(f"  {i}. {m}" for i, m in enumerate(shown, 1))
    hidden = len(err.candidates) - len(shown)
    more = f"\n  … and {hidden} more" if hidden > 0 else ""
    return (
        f"'{err.alias}' matches {len(err.candidates)} models on "
        f"{err.provider} — not switching automatically:\n{lines}{more}\n"
        f"Pick one with /model <exact-model-name>.")


def _provider_identity(name: str, user_providers: Optional[dict] = None,
                       custom_providers: Optional[list] = None) -> str:
    """Id a provider name routes to, e.g. ``custom:<name>`` for a legacy ``custom_providers``
    entry, so an alias naming it by its bare name compares equal to the resolved provider."""
    pdef = resolve_provider_full(name, user_providers, custom_providers) if name else None
    return pdef.id if pdef is not None else normalize_provider(name or "")


def match_direct_alias(
        key: str, current_provider: str, aliases: dict[str, DirectAlias], user_providers: Optional[dict] = None,
        custom_providers: Optional[list] = None) -> Optional[tuple[str, DirectAlias]]:
    """``(alias name, alias)`` a typed *key* stands for: an alias name, else the full model id of one."""
    if key in aliases:
        return key, aliases[key]
    # Reverse lookup so full names ("kimi-k2.5") route through direct aliases instead of
    # falling through to the catalog/OpenRouter. Several aliases may expose one model id on
    # different providers: prefer the one served by current_provider, since insertion order is
    # not a routing decision and the wrong alias hands back another provider's base_url.
    matches = [(name, da) for name, da in aliases.items() if da.model.lower() == key]
    current_id = _provider_identity(current_provider, user_providers, custom_providers) if matches else ""
    return next((m for m in matches if _provider_identity(m[1].provider, user_providers, custom_providers) == current_id),
                matches[0] if matches else None)


def resolve_alias(raw_input: str, current_provider: str, user_providers: Optional[dict] = None,
                  custom_providers: Optional[list] = None) -> Optional[tuple[str, str, str]]:
    """Resolve a short alias against the current provider's catalog.

    Direct aliases (and reverse lookup by exact model id) win; then :data:`MODEL_ALIASES` is
    matched against the provider's models.dev catalog by ``vendor/family`` prefix (``family``
    for non-aggregators). Returns ``(provider, resolved_model_id, alias_name)`` or None; raises
    :class:`AmbiguousAliasError` when several catalog models match."""
    key = raw_input.strip().lower()

    _ensure_direct_aliases()
    direct = match_direct_alias(key, current_provider, DIRECT_ALIASES, user_providers, custom_providers)
    if direct is not None:
        return (direct[1].provider, direct[1].model, direct[0])

    process_catalog, process_aliases = _external_process_catalog(current_provider)
    if process_catalog:
        # Process providers own their model IDs and aliases (models.dev knows nothing about
        # them); a typed id or family alias that they declare must not leave the provider.
        declared = _external_process_match(process_catalog, process_aliases, key, provider=current_provider)
        if declared is not None:
            return (current_provider, declared, key)

    identity = MODEL_ALIASES.get(key)
    if identity is None:
        return None

    vendor, family = identity

    if process_catalog:
        declared = _external_process_match(process_catalog, process_aliases, family, provider=current_provider)
        return (current_provider, declared, key) if declared else None

    # models.dev catalog merged with static _PROVIDER_MODELS entries it may be missing.
    catalog = list_provider_models(current_provider)
    try:
        from hermes_cli.models import static_catalog
        seen = {m.lower() for m in catalog}
        catalog.extend(m for m in static_catalog(current_provider) if m.lower() not in seen)
    except Exception:
        pass

    prefix = f"{vendor}/{family}" if is_aggregator(current_provider) else family
    matches = [mid for mid in catalog if mid.lower().startswith(prefix.lower())]
    if not matches:
        return None

    # Version-sort for display, but NEVER silently pick among multiple candidates: the
    # heuristics have repeatedly guessed wrong (dated snapshots outranking point releases,
    # suffix tiebreaks landing on the cheapest tier).
    matches.sort(key=lambda m: _model_sort_key(m, prefix))
    if len(matches) > 1:
        raise AmbiguousAliasError(key, current_provider, matches)
    return (current_provider, matches[0], key)


def _external_process_catalog(provider: str) -> tuple[list[str], dict[str, str]]:
    """``(declared model ids, own aliases)`` of an ``external_process`` profile, else empty."""
    from providers import get_provider_profile
    profile = get_provider_profile(provider)
    if profile is None or profile.auth_type != "external_process":
        return [], {}
    return list(profile.fallback_models), {k.lower(): v for k, v in profile.model_aliases.items()}


def _external_process_match(catalog: list[str], aliases: dict[str, str], typed: str, *, provider: str) -> str | None:
    """Provider alias, exact id, else the single declared id that extends it (``claude-opus-5``
    -> ``claude-opus-5[1m]``); several candidates raise so nothing is picked silently."""
    wanted = typed.strip().lower()
    if wanted in aliases:
        return aliases[wanted]
    exact = next((m for m in catalog if m.lower() == wanted), None)
    if exact is not None:
        return exact
    matches = [m for m in catalog if m.lower().startswith(wanted)]
    if len(matches) > 1:
        raise AmbiguousAliasError(wanted, provider, matches)
    return matches[0] if matches else None


def get_authenticated_provider_slugs(
    current_provider: str = "", user_providers: dict | None = None, custom_providers: list | None = None
) -> list[str]:
    """Slugs of providers that have credentials (models.dev in-memory cache + disk catalog cache;
    stale catalogs warm in the background, never in this call)."""
    try:
        return [p["slug"] for p in list_authenticated_providers(
            current_provider=current_provider, user_providers=user_providers,
            custom_providers=custom_providers, max_models=0, non_blocking_catalogs=True)]
    except Exception:
        return []


def _resolve_alias_fallback(
    raw_input: str, authenticated_providers: list[str] = (), user_providers: Optional[dict] = None,
    custom_providers: Optional[list] = None) -> Optional[tuple[str, str, str]]:
    """Resolve an alias on the user's authenticated providers (``("openrouter", "nous")`` when none given).

    AmbiguousAliasError propagates: the alias exists on this provider, the user just has to
    choose — trying the next provider would silently switch them somewhere they didn't ask for."""
    results = (resolve_alias(raw_input, p, user_providers, custom_providers)
               for p in authenticated_providers or ("openrouter", "nous"))
    return next((r for r in results if r is not None), None)


def effective_context_pin(
    config_context_length: int | None, model: str, provider: str, base_url: str = "",
    configured_model: str | None = None, configured_provider: str | None = None,
    configured_base_url: str | None = None) -> int | None:
    """The ``model.context_length`` pin that still applies to ``model`` on this route, or None when the
    route changed from the configured one (the pin belongs to that model). Fail-closed: None on error."""
    if config_context_length is None or not (configured_model or configured_provider or configured_base_url):
        return config_context_length
    try:
        from hermes_cli.route_identity import should_clear_context_pin
        clear = should_clear_context_pin(
            configured_model, model, configured_base_url, base_url, configured_provider, provider)
    except Exception:  # any route-identity failure drops the pin, as resolve_display_context_length always did
        logger.debug("context pin route check failed for %s", model, exc_info=True)
        return None
    return None if clear else config_context_length


def resolve_display_context_length(
    model: str, provider: str, base_url: str = "", api_key: str = "",
    model_info: Optional[ModelInfo] = None, custom_providers: list | None = None,
    config_context_length: int | None = None, configured_model: str | None = None,
    configured_provider: str | None = None,
    configured_base_url: str | None = None) -> Optional[int]:
    """Context length to show in /model output.

    models.dev reports per-vendor context but provider-enforced limits can be lower (Codex OAuth
    caps gpt-5.5 at 272k), so ``agent.model_metadata.get_model_context_length`` is authoritative
    (it also honors ``custom_providers[].models.<id>.context_length``); ``model_info.context_window``
    is the fallback. A ``config_context_length`` pin is dropped when the route changed.

    When ``custom_providers`` is provided, per-model ``context_length`` overrides from
    ``custom_providers[].models.<id>.context_length`` are honored — this closes #15779 where ``/model``
    switch ignored user-set overrides.
    """
    config_context_length = effective_context_pin(
        config_context_length, model, provider, base_url, configured_model, configured_provider, configured_base_url)
    try:
        from agent.model_metadata import get_model_context_length
        ctx = get_model_context_length(
            model, base_url=base_url or "", api_key=api_key or "", provider=provider or None,
            custom_providers=custom_providers, config_context_length=config_context_length)
        if ctx:
            return int(ctx)
    except Exception:
        pass
    if model_info is not None and model_info.context_window:
        return int(model_info.context_window)
    return None


async def resolve_display_context_length_async(model: str, provider: str, **kwargs) -> Optional[int]:
    """Thread-offloaded :func:`resolve_display_context_length` (same keyword arguments) — the sync
    version runs blocking provider probes that async gateway handlers must not run on the loop."""
    import asyncio
    return await asyncio.to_thread(resolve_display_context_length, model, provider, **kwargs)


# --- Configured-provider detection for typed model names

def _configured_provider_matches(
    model_name: str, user_providers: Optional[dict], custom_providers: Optional[list]
) -> dict[str, str]:
    """``{provider_slug: canonical_model_id}`` for every configured provider whose declared models
    (``models``, ``model``, ``default_model`` — exact, case-insensitive, never fuzzy) contain
    ``model_name``, so a typed name routes to the provider that declares it instead of being
    soft-accepted by the current provider (openai-codex) as an unknown hidden model.

    Used by :func:`switch_model` to route a *typed* model name to the provider that actually declares it in
    user/custom provider config, instead of leaving it on the current provider. See #45006.
    """
    if not model_name or not model_name.strip():
        return {}
    target = model_name.strip().lower()

    candidates: list[tuple[str, dict]] = []
    if isinstance(user_providers, dict):
        candidates += [(slug, cfg) for slug, cfg in user_providers.items()
                       if isinstance(slug, str) and isinstance(cfg, dict)]
    # Callers (gateway, TUI, CLI) pass both ``providers:`` and the compat ``custom_providers`` view,
    # which re-lists every ``providers.<slug>`` row as ``custom:<name>``; a hand-migrated config may
    # also keep the same endpoint in both sections. Either is one provider, not two (#112788) — but
    # the duplicate is folded at the MATCH level, not dropped as a candidate: a model only the legacy
    # row declares still routes to the shared endpoint instead of falling through to the current
    # provider.
    rows = {slug: _configured_provider_identity(slug, cfg) for slug, cfg in candidates}
    entries = [(f"custom:{e['name']}", e) for e in _custom_entries(custom_providers)
               if isinstance(e.get("name"), str) and e["name"].strip()]

    matches: dict[str, str] = {}
    for slug, cfg in candidates + entries:
        hit = next((mid for key in ("models", "model", "default_model")
                    for mid in _declared_model_ids(cfg.get(key)) if mid.lower() == target), None)
        if hit:
            owner = _duplicates_configured_row(slug, cfg, rows) if slug not in rows else None
            matches.setdefault(owner or slug, hit)  # first declaration wins
    return matches


def _configured_provider_identity(slug: str, cfg: dict) -> tuple[str, str, str, str]:
    """``(name, endpoint, credential, api_mode)`` of one configured provider, read through the same
    normalizer that builds the compat view, so a ``providers.<slug>`` row, its ``custom:<name>``
    projection and a legacy duplicate of the same endpoint reduce to one tuple. Any difference in
    endpoint, credential identity or wire protocol keeps two rows distinct."""
    from hermes_cli.config_providers import _canonical_api_mode, _normalize_custom_provider_entry
    # ``provider_key`` is the compat view's stamp, not a config key: drop it so the normalizer does
    # not warn about it as unknown.
    entry = _normalize_custom_provider_entry({k: v for k, v in cfg.items() if k != "provider_key"},
                                             provider_key="" if slug.startswith("custom:") else slug) or cfg
    name = (_clean(entry.get("name")).lower() or slug.removeprefix("custom:").lower()).replace(" ", "-")
    base_url = _clean(entry.get("base_url") or entry.get("url") or entry.get("api")).rstrip("/").lower()
    api_key, key_env = _clean(entry.get("api_key")), _clean(entry.get("key_env") or entry.get("api_key_env"))
    if api_key.startswith("${") and api_key.endswith("}"):
        api_key, key_env = "", api_key[2:-1].strip()
    credential = (f"key:{api_key}" if api_key else f"env:{key_env}" if key_env
                  else f"cmd:{_clean(entry.get('key_cmd'))}" if _clean(entry.get("key_cmd")) else "")
    api_mode = _clean(entry.get("api_mode") or entry.get("transport"))
    return name, base_url, credential, _canonical_api_mode(api_mode).lower() if api_mode else ""


def _duplicates_configured_row(
        slug: str, entry: dict, rows: dict[str, tuple[str, str, str, str]]) -> Optional[str]:
    """Slug of the ``providers.<slug>`` row a ``custom_providers`` entry is a second view of, else
    None: the row's compat projection (``provider_key`` names the slug AND it points at the same
    endpoint with the same credential — on the raw-list fallback a hand-written provider_key aimed
    at another endpoint or another key stays a candidate) or a legacy duplicate with the same
    provider identity."""
    identity = _configured_provider_identity(slug, entry)
    provider_key = _clean(entry.get("provider_key")).lower()
    return next((row_slug for row_slug, row in rows.items()
                 if identity == row or (provider_key == row_slug.lower() and identity[1:3] == row[1:3])), None)


def _current_provider_match(st: _Switch, cfg_matches: dict[str, str]) -> Optional[str]:
    """The slug in *cfg_matches* the session already runs on: an exact hit, or — for a session on
    the compat projection slug (``custom:relay``) of ``providers.relay`` — that row's slug, so a
    same-provider switch keeps the caller's slug instead of flipping it (#112788)."""
    if st.current_provider in cfg_matches:
        return st.current_provider
    current = _clean(st.current_provider).lower()
    providers = st.user_providers if isinstance(st.user_providers, dict) else {}
    return next((slug for slug in cfg_matches if isinstance(providers.get(slug), dict)
                 and current in custom_provider_aliases(str(providers[slug].get("name") or ""), slug)), None)


def _resolve_named_custom_model_id(model_name: str, target_provider: str, custom_providers: Optional[list]) -> str:
    """Map a picker-prefixed custom model selection (``prefix/model``) to its configured ID."""
    provider = _clean(target_provider).lower()
    if not provider.startswith("custom:") or "/" not in model_name:
        return model_name

    prefix, candidate = (part.strip() for part in model_name.split("/", 1))
    if not prefix or not candidate:
        return model_name
    for entry in _custom_entries(custom_providers):
        entry_slugs = _entry_aliases(entry)
        if provider in entry_slugs and f"custom:{prefix.lower()}" in entry_slugs:
            for model_id in _declared_model_ids(entry.get("models")):
                if model_id.lower() == candidate.lower():
                    return model_id
    return model_name


def _custom_entries(custom_providers: Any) -> list[dict]:
    """The dict-shaped entries of a ``custom_providers:`` list (anything else is ignored)."""
    return [e for e in custom_providers if isinstance(e, dict)] if isinstance(custom_providers, list) else []


def _entry_aliases(entry: dict) -> frozenset[str]:
    return custom_provider_aliases(str(entry.get("name") or ""), str(entry.get("provider_key") or ""))


# --- Core model-switching pipeline

def _entry_configured_key(cfg: dict, read_env) -> str:
    """Inline ``api_key`` (a ``${VAR}`` template resolves via *read_env*), else
    ``key_env``/``api_key_env`` via *read_env*."""
    key = _clean(cfg.get("api_key", ""))
    if key.startswith("${") and key.endswith("}"):
        key = read_env(key[2:-1])
    if not key:
        key_env = _clean(cfg.get("key_env") or cfg.get("api_key_env"))
        key = read_env(key_env) if key_env else ""
    return key


def _ollama_configured_base() -> tuple[dict, str]:
    from hermes_cli.models import _get_provider_config_dict
    cfg = _get_provider_config_dict("ollama")
    return cfg, _clean(cfg.get("base_url") or cfg.get("api") or cfg.get("url"))


def _unknown_provider_message(explicit_provider: str) -> str:
    from hermes_cli.left_core_migration import provider_install_hint
    if moved := provider_install_hint(explicit_provider):
        return f"Unknown provider '{explicit_provider}'. {moved}"
    msg = (
        f"Unknown provider '{explicit_provider}'. Check 'hermes model' for available "
        f"providers, or define it in config.yaml under 'providers:'.")
    try:  # Surface common config issues that cause provider resolution failures
        from hermes_cli.config import validate_config_structure
        issues = validate_config_structure(hooks=False)
        if issues:
            msg += "\n\nRun 'hermes doctor' — config issues detected:" + "".join(f"\n  • {ci.message}" for ci in issues[:3])
    except Exception:
        pass
    return msg


def _aggregator_alias_error(
    explicit_provider: str, target_provider: str, current_provider: str, user_providers, custom_providers,
) -> str:
    """Guard against silent aggregator hops: a vendor alias like bare "openai" resolves to an
    aggregator ("openrouter"); if that aggregator has no credentials, refuse instead of switching
    the user onto an unauthed endpoint (HTTP 401) and point at the real direct provider."""
    from hermes_cli.models import _AGGREGATOR_PROVIDERS
    from hermes_cli.providers import ALIASES
    explicit_norm = explicit_provider.strip().lower()
    alias_target = ALIASES.get(explicit_norm)
    if not (
        alias_target and alias_target == target_provider and target_provider != explicit_norm
        and target_provider in _AGGREGATOR_PROVIDERS):
        return ""
    authed = get_authenticated_provider_slugs(
        current_provider=current_provider, user_providers=user_providers, custom_providers=custom_providers)
    if target_provider in authed:
        return ""
    suggestions = [s for s in authed if s.startswith(explicit_norm) and s != explicit_norm]
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    return (
        f"Provider '{explicit_norm}' is an alias that routes "
        f"through {get_label(target_provider)}, which "
        f"has no credentials configured.{hint}")


def _aggregator_catalog_match(new_model: str, catalog: list) -> str | None:
    """Exact (case-insensitive) match on full id, then on the bare part after ``vendor/``."""
    wanted = new_model.lower()
    return next((mid for mid in catalog if mid.lower() == wanted), None) or next(
        (mid for mid in catalog if "/" in mid and mid.split("/", 1)[1].lower() == wanted), None)


def _normalize_route_url(url: str) -> str:
    """Comparable form of an endpoint: scheme/host case and a trailing path slash are not route
    changes. Path and query values keep their case (RFC 3986 §6.2.2.1 folds only the scheme and
    host), and the trailing-slash fold touches the path alone, never a query value."""
    text = str(url or "").strip()
    parts = urllib.parse.urlsplit(text)
    if not parts.scheme or not parts.netloc:
        # Not an absolute URL: no scheme/host to fold; compare the bare string as-is.
        return text
    userinfo, sep, hostport = parts.netloc.rpartition("@")
    netloc = f"{userinfo}@{hostport.lower()}" if sep else hostport.lower()
    return urllib.parse.urlunsplit(
        (parts.scheme.lower(), netloc, parts.path.rstrip("/"), parts.query, parts.fragment))


def _provider_route_identities(name: str) -> frozenset[str]:
    """Every spelling one provider name answers to: the raw form, the registry-canonical form
    (``fw`` -> ``fireworks``), and the ``custom:<slug>``/bare-slug pair."""
    from hermes_cli.providers import ALIASES, custom_provider_aliases
    raw = str(name or "").strip().lower()
    if not raw:
        return frozenset()
    return frozenset({raw, ALIASES.get(raw, raw)} | set(custom_provider_aliases(raw, raw)))


def _resolve_declared_endpoint(declared_provider: str, user_providers, custom_providers) -> str:
    """The endpoint a provider declaration routes through when it carries no ``base_url`` of its
    own: the user's named ``providers:``/``custom_providers:`` block, else the registry default.
    A bare ``custom`` resolves nowhere — the first-entry fallback exists to heal corrupt saved
    state, not to let a bare declaration borrow a named endpoint."""
    raw = str(declared_provider or "").strip().lower()
    if not raw:
        return ""
    if user_providers:
        cfg = user_providers.get(raw)
        if isinstance(cfg, dict):
            url = str(cfg.get("base_url") or "").strip()
            if url:
                return url
    if custom_providers and raw != "custom":
        for entry in _custom_entries(custom_providers):
            if raw in _entry_aliases(entry):
                url = str(entry.get("base_url") or "").strip()
                if url:
                    return url
    from hermes_cli.providers import ALIASES, get_provider
    pdef = get_provider(ALIASES.get(raw, raw), allow_network=False)
    return str(pdef.base_url or "").strip() if pdef else ""


def _declared_default_route() -> Optional[tuple[str, str, str]]:
    """``model.default`` resolved into its route ``(model_id, provider, base_url)``, or None.

    Read from the USER'S raw config: merged application defaults must not masquerade as a
    declaration, and an unreadable file fails closed (the merged loader would serve a
    last-known-good copy and re-authorize the override). Raw reads also skip the load/save
    normalization, so the precedence rules are mirrored here: ``default`` > ``model`` > ``name``,
    a dict-shaped value flattens (nested provider wins over an empty/``auto`` outer one), and
    ``api_base`` aliases ``base_url``. A direct-alias name expands to the alias's own route — the
    alias, not the surrounding keys, carries the identity."""
    from hermes_cli.config import FailedConfigRead, read_raw_config_readonly, split_model_config_default
    try:
        cfg = read_raw_config_readonly()
    except Exception:  # health: allow BLE001 -- tri-state read: any raw-config failure means "not declared"
        return None
    if isinstance(cfg, FailedConfigRead) or not isinstance(cfg, dict):
        return None
    model_cfg = cfg.get("model")
    if isinstance(model_cfg, str):
        model_cfg = {"default": model_cfg}
    if not isinstance(model_cfg, dict):
        return None
    for key in ("default", "model", "name"):
        raw_value = model_cfg.get(key)
        if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
            continue
        declared_id, nested_provider = split_model_config_default(raw_value)
        if not declared_id:
            continue
        outer_provider = str(model_cfg.get("provider") or "").strip()
        declared_provider = (
            nested_provider if nested_provider and (not outer_provider or outer_provider.lower() == "auto")
            else outer_provider)
        declared_base = str(model_cfg.get("base_url") or model_cfg.get("api_base") or "").strip()
        _ensure_direct_aliases()
        direct = DIRECT_ALIASES.get(declared_id.lower()) if declared_id else None
        if direct is not None:
            declared_id = direct.model
            declared_provider = direct.provider or declared_provider
            declared_base = direct.base_url or declared_base
        return declared_id, declared_provider, declared_base
    return None


def _model_default_declares_model(
    new_model: str, target_provider: str, base_url: str, user_providers, custom_providers) -> bool:
    """``model.default`` is the most explicit declaration a user can make: the runtime serves the
    id and the picker renders it as current, so the switch validator must not reject it just
    because no remote/curated listing carries the id (account-level router ids; #138261). The
    declaration is scoped to its whole route: the model id, the provider (by any of its
    spellings), and — so an endpoint-A declaration cannot wave an endpoint-B listing rejection
    through — the endpoint the declaration resolves to, matched against the actual ``base_url``.
    A bare ``model.default`` without a provider, or one on ``auto``, routes via the resolver
    instead and stays rejected; the override is not simply weakened."""
    declared_id, declared_provider, declared_base = _declared_default_route() or ("", "", "")
    if not new_model or not declared_id or declared_id != new_model:
        return False
    if not declared_provider or declared_provider.strip().lower() == "auto":
        return False
    if not (_provider_route_identities(declared_provider) & _provider_route_identities(target_provider)):
        return False
    declared_endpoint = declared_base or _resolve_declared_endpoint(
        declared_provider, user_providers, custom_providers)
    if not declared_endpoint or not str(base_url or "").strip():
        return False
    try:
        return _normalize_route_url(declared_endpoint) == _normalize_route_url(base_url)
    except ValueError:
        # urlsplit raises on a malformed bracketed host ('https://[broken/v1'). An unparseable
        # endpoint must decline the override, not raise — and two invalid URLs never compare
        # equal through a shared empty sentinel.
        return False


def _config_declares_model(
    new_model: str, target_provider: str, base_url: str, user_providers, custom_providers) -> bool:
    """A model declared in the user's ``providers:``/``custom_providers:`` config — or named by
    ``model.default`` — is accepted even when the remote /v1/models does not list it
    (cloud/aliased models). Custom entries match by slug alias or by base_url."""
    if _model_default_declares_model(new_model, target_provider, base_url, user_providers, custom_providers):
        return True
    if user_providers:
        from hermes_cli.config import is_provider_enabled
        cfg = user_providers.get(target_provider)
        if isinstance(cfg, dict) and is_provider_enabled(cfg) and new_model in _declared_model_ids(cfg.get("models", {})):
            return True
    for entry in _custom_entries(custom_providers):
        if (target_provider.lower() in _entry_aliases(entry) or entry.get("base_url", "") == base_url) and (
            new_model == entry.get("model", "") or new_model in _declared_model_ids(entry.get("models", {}))
        ):
            return True
    return False


def _apply_direct_alias_endpoint(st: _Switch, da: DirectAlias) -> None:
    """Route a direct alias to its own base_url and decide its credential (mutates ``st``).

    Credentials were resolved against the DEFAULT provider; carrying that key onto the alias
    endpoint both 401s and ships the default provider's secret to an unrelated host. The alias's
    own endpoint decides: its declared key; else the session key only for the SAME ORIGIN; else a
    fresh resolution against the alias base_url (env-key fallbacks are host-gated: OLLAMA_API_KEY
    resolves for ollama.com, OPENROUTER_API_KEY never reaches an unrelated host)."""
    from hermes_cli.models_local import _same_ollama_native_root
    from hermes_cli.runtime_provider import resolve_runtime_provider
    alias_key = direct_alias_api_key(da)
    same_host = _may_reuse_session_credential(st.base_url, da.base_url)
    if alias_key:
        st.base_url, st.api_key = da.base_url, alias_key
    elif st.api_key and st.api_key != "no-key-required" and same_host:
        # Same origin: the key is host-appropriate and re-resolving would only repeat the work.
        st.base_url = da.base_url
    else:
        try:
            req, explicit = direct_alias_runtime_request(da)
            alias_runtime = resolve_runtime_provider(
                requested=req, explicit_api_key=explicit, explicit_base_url=da.base_url, target_model=st.new_model)
        except Exception:
            alias_runtime = {}
        st.base_url = alias_runtime.get("base_url", "") or da.base_url
        # The resolver reports "no key found" as the `no-key-required` placeholder; normalise so
        # a same-host credential still outranks it.
        resolved_key = alias_runtime.get("api_key", "")
        if resolved_key == "no-key-required":
            resolved_key = ""
        st.api_key = resolved_key or (st.api_key if same_host else "") or "no-key-required"

    # providers.ollama refinement: pick up the configured key only for the configured native
    # root; drop key and provider-level headers for any other origin. Skipped when the alias
    # declared its own credential (explicit api_key/key_env outranks a provider-level config key).
    if not alias_key and st.target_provider.strip().lower() == "ollama":
        ollama_cfg, ollama_cfg_base = _ollama_configured_base()
        if ollama_cfg_base and _same_ollama_native_root(st.base_url, ollama_cfg_base):
            configured_key = _entry_configured_key(ollama_cfg, _scoped_key_env)
            if configured_key:
                st.api_key = configured_key
        else:
            # Different origin, or no configured root to safely associate the headers with.
            st.validation_headers, st.suppress_ollama_headers, st.api_key = {}, True, "no-key-required"
    st.api_key = st.api_key or "no-key-required"
    st.api_mode = ""  # clear so determine_api_mode re-detects from URL


def _moa_default_preset() -> str:
    try:
        from hermes_cli.config import load_config
        from hermes_cli.moa_config import normalize_moa_config
        return normalize_moa_config(load_config().get("moa") or {})["default_preset"]
    except Exception:
        return "default"


@dataclass
class _Switch:
    """Mutable state threaded through the ``switch_model`` steps.

    The routing steps settle ``target_provider`` / ``new_model`` / ``resolved_alias`` (and may
    promote a config-routed ``providers.<slug>`` to ``explicit_provider`` so the credential step
    resolves its block); the credential step fills ``api_key`` / ``base_url`` / ``api_mode`` /
    ``validation_headers``."""
    raw_input: str
    current_provider: str
    current_model: str
    current_base_url: str
    current_api_key: str
    is_global: bool
    explicit_provider: str
    user_providers: Optional[dict]
    custom_providers: Optional[list]
    new_model: str = ""
    target_provider: str = ""
    resolved_alias: str = ""
    alias_endpoint_applied: bool = False
    provider_label: str = ""
    api_key: str = ""
    base_url: str = ""
    api_mode: str = ""
    validation_headers: dict = field(default_factory=dict)
    suppress_ollama_headers: bool = False
    trust_config: bool = True
    validation: dict = field(default_factory=dict)

    def fail(self, message: str, **fields) -> ModelSwitchResult:
        return ModelSwitchResult(success=False, is_global=self.is_global, error_message=message, **fields)

    def fail_on_target(self, message: str) -> ModelSwitchResult:
        """Failure carrying the already-settled ``target_provider`` / ``provider_label``."""
        return self.fail(message, target_provider=self.target_provider, provider_label=self.provider_label)

    @property
    def provider_changed(self) -> bool:
        return self.target_provider != self.current_provider

    def resolve_runtime(self, **kwargs) -> None:
        """Fill api_key / base_url / api_mode / validation_headers from ``resolve_runtime_provider``
        for ``new_model``; headers keep their current value when the resolver returns none."""
        from hermes_cli.runtime_provider import resolve_runtime_provider
        rt = resolve_runtime_provider(target_model=self.new_model, **kwargs)
        self.api_key, self.base_url, self.api_mode = (rt.get(k, "") for k in ("api_key", "base_url", "api_mode"))
        if self.target_provider in LLAMACPP_ALIASES and rt.get("requested_provider") == "custom":
            self.target_provider = "custom"  # an alias with an address of its own: the user's own server
        self.validation_headers = rt.get("extra_headers") or self.validation_headers


def _route_explicit_provider(st: _Switch) -> Optional[ModelSwitchResult]:
    """PATH A (``--provider`` given): resolve the provider, auto-detect a model from a local
    endpoint when none was typed, then resolve the alias on the TARGET provider."""
    pdef = resolve_provider_full(st.explicit_provider, st.user_providers, st.custom_providers)
    if pdef is None and st.explicit_provider.strip().lower() == "custom":
        pdef = _bare_custom_provider_def(st.current_base_url)
    if pdef is None:
        return st.fail(_unknown_provider_message(st.explicit_provider))

    # pdef.id is an overlay's models.dev key (github-copilot); save the provider's own id (#157658).
    st.target_provider, st.provider_label = overlay_profile_id(pdef.id), pdef.name  # label re-derived later
    if st.target_provider == "moa" and not st.new_model:
        st.new_model = _moa_default_preset()

    agg_err = _aggregator_alias_error(
        st.explicit_provider, st.target_provider, st.current_provider, st.user_providers, st.custom_providers)
    if agg_err:
        return st.fail_on_target(agg_err)

    if not st.new_model:
        if not pdef.base_url:
            return st.fail_on_target(
                f"Provider '{pdef.name}' has no base URL configured. "
                f"Specify a model: /model <model-name> --provider {st.explicit_provider}")
        from hermes_cli.runtime_provider import _auto_detect_local_model
        st.new_model = _auto_detect_local_model(pdef.base_url)
        if not st.new_model:
            return st.fail_on_target(
                f"No model detected on {pdef.name} ({pdef.base_url}). "
                f"Specify the model explicitly: /model <model-name> --provider {st.explicit_provider}")

    try:
        alias_result = resolve_alias(st.new_model, st.target_provider, st.user_providers, st.custom_providers)
    except AmbiguousAliasError as err:
        return st.fail(_ambiguous_alias_message(err), target_provider=st.target_provider)
    if alias_result is not None:
        alias_provider, st.new_model, alias_name = alias_result
        # Adopt the alias (its url/key) only if it is the named provider's, else it borrows this identity.
        if (_provider_identity(alias_provider, st.user_providers, st.custom_providers)
                == _provider_identity(st.target_provider, st.user_providers, st.custom_providers)):
            st.resolved_alias = alias_name
            if (da := DIRECT_ALIASES.get(alias_name)) and normalize_provider(da.provider) == "custom" and (
                    normalize_route_base_url(da.base_url) not in ("", normalize_route_base_url(pdef.base_url))):
                st.target_provider = "custom"  # bare `custom` -> model.base_url's entry; elsewhere is its own route
    return None


def _route_alias_fallback(st: _Switch, key: str) -> Optional[ModelSwitchResult]:
    """Step b: the alias exists but not on the current provider -> try the user's authenticated providers."""
    authed = get_authenticated_provider_slugs(
        current_provider=st.current_provider, user_providers=st.user_providers, custom_providers=st.custom_providers,
    )
    try:
        fallback_result = _resolve_alias_fallback(st.raw_input, authed, st.user_providers, st.custom_providers)
    except AmbiguousAliasError as err:
        return st.fail(_ambiguous_alias_message(err))
    if fallback_result is None:
        identity = MODEL_ALIASES[key]
        return st.fail(
            f"Alias '{key}' maps to {identity.vendor}/{identity.family} "
            f"but no matching model was found in any provider catalog. "
            f"Try specifying the full model name.")
    st.target_provider, st.new_model, st.resolved_alias = fallback_result
    logger.debug(
        "Alias '%s' resolved via fallback to %s on %s", st.resolved_alias, st.new_model, st.target_provider)
    return None


def _convert_vendor_colon_slug(st: _Switch) -> None:
    """Step c: ``vendor:model`` -> ``vendor/model``. Only without a slash: with one, the colon is
    a variant tag (:free, :extended, :fast) that must be preserved.

    On an aggregator every ``left:right`` is a slug. Elsewhere the colon is converted only when
    ``left`` names a provider Hermes knows, so ``/model alibaba:qwen3.6-plus`` routes like
    ``alibaba/qwen3.6-plus`` (#9748) while Ollama-style tags (``qwen3.5:4b``) stay intact."""
    raw_input = st.raw_input
    colon_pos = raw_input.find(":")
    cur_norm = str(st.current_provider).strip().lower()
    if colon_pos <= 0 or "/" in raw_input or cur_norm.startswith("custom") or cur_norm == "ollama":
        return
    left = raw_input[:colon_pos].strip().lower()
    right = raw_input[colon_pos + 1:].strip()
    if not left or not right:
        return
    if not is_aggregator(st.current_provider) and not _names_known_provider(left, st):
        return
    st.new_model = f"{left}/{right}"
    logger.debug("Converted vendor:model '%s' to slug '%s'", raw_input, st.new_model)


def _names_known_provider(name: str, st: _Switch) -> bool:
    """Whether ``name`` is a built-in provider id/alias or a provider the user configured."""
    from hermes_cli.providers import get_provider
    if resolve_provider_full(name, st.user_providers, st.custom_providers) is not None:
        return True
    try:
        return get_provider(name, allow_network=False) is not None
    except Exception:
        return False


def _route_configured_provider(st: _Switch) -> Optional[ModelSwitchResult] | bool:
    """Step d.5: a model declared in user/custom provider config routes there BEFORE
    detect_provider_for_model() guesses from static catalogs and before a soft-accepting current
    provider (openai-codex) can swallow it as an unknown hidden model. Returns a failure result,
    ``True`` when routed, else ``False``."""
    cfg_matches = _configured_provider_matches(st.new_model, st.user_providers, st.custom_providers)
    if not cfg_matches:
        return False
    current_slug = _current_provider_match(st, cfg_matches)
    if current_slug is not None:
        st.new_model = cfg_matches[current_slug]
        return True
    match_slugs = sorted(cfg_matches)
    if len(match_slugs) > 1:
        return st.fail(
            f"'{st.new_model}' is declared by multiple configured "
            f"providers ({', '.join(match_slugs)}). Re-run with "
            f"--provider <slug> to choose which one to use.")
    st.target_provider = match_slugs[0]
    st.new_model = cfg_matches[st.target_provider]
    logger.debug("Configured-provider detection routed '%s' to %s", st.new_model, st.target_provider)
    # A built-in-named entry with its own base_url is the user's endpoint (custom:<key>, #151775);
    # a tuning-only one (no base_url) keeps the built-in. One predicate decides both.
    if isinstance(st.user_providers, dict) and st.target_provider in st.user_providers:
        from hermes_cli.runtime_provider_custom import persisted_provider_id
        persisted = persisted_provider_id(st.target_provider, st.user_providers)
        if persisted != st.target_provider:
            st.target_provider = persisted
        else:
            st.explicit_provider = st.target_provider
    return True


def _route_from_model_input(st: _Switch) -> Optional[ModelSwitchResult]:
    """PATH B (no ``--provider``): MoA preset / alias on the current provider (a) -> alias
    fallback (b) or ``vendor:model`` conversion (c) -> aggregator catalog search (d) ->
    configured-provider match (d.5) -> detect_provider_for_model() as last resort (e)."""
    from hermes_cli.models import detect_provider_for_model
    raw_input, current_provider = st.raw_input, st.current_provider
    try:
        from hermes_cli.config import load_config
        from hermes_cli.moa_config import exact_moa_preset_name, normalize_moa_config
        moa_match = exact_moa_preset_name(normalize_moa_config(load_config().get("moa") or {}), raw_input)
    except Exception:
        moa_match = None  # MoA config unreadable: fall through to plain alias resolution
    if moa_match:
        st.target_provider, st.new_model, st.resolved_alias = "moa", moa_match, ""
    else:
        try:
            alias_result = resolve_alias(raw_input, current_provider, st.user_providers, st.custom_providers)
        except AmbiguousAliasError as err:
            return st.fail(_ambiguous_alias_message(err))
        if alias_result is not None:
            st.target_provider, st.new_model, st.resolved_alias = alias_result
            logger.debug("Alias '%s' resolved to %s on %s", st.resolved_alias, st.new_model, st.target_provider)
        elif raw_input.strip().lower() in MODEL_ALIASES:
            fail = _route_alias_fallback(st, raw_input.strip().lower())
            if fail is not None:
                return fail
        else:
            _convert_vendor_colon_slug(st)

    # Step d: if the CURRENT provider's live catalog resolved the model, step e must not
    # second-guess and switch providers — flat-namespace resellers (opencode-go/zen) return bare
    # ids that coincidentally match native providers' static catalogs.
    resolved_in_current_catalog = False
    if is_aggregator(st.target_provider) and not st.resolved_alias:
        catalog = list_provider_models(st.target_provider)
        if catalog:
            matched = _aggregator_catalog_match(st.new_model, catalog)
            if matched is not None:
                st.new_model, resolved_in_current_catalog = matched, True

    # Steps d.5 / e only apply while the request is still unrouted on the current provider.
    if st.resolved_alias or resolved_in_current_catalog or st.target_provider != current_provider:
        return None
    if current_provider == "nous":
        # The welcome host serves nous/welcome only; a model outside it needs an account or a key.
        # Never hop to another provider on the user's behalf here (there is no key to hop to).
        from hermes_cli.anon_auth import GUEST_MODEL, route_is_welcome_host
        if route_is_welcome_host(st.current_base_url) and st.new_model != GUEST_MODEL:
            return st.fail(
                f"{st.new_model} needs a Nous account or an API key. "
                "Use /login to sign in, or /model to pick another provider.")
    config_routed = _route_configured_provider(st)  # d.5 — deliberately NOT gated on ``not is_custom``
    if isinstance(config_routed, ModelSwitchResult):
        return config_routed
    is_custom = (
        current_provider in {"custom", "local"} or current_provider.startswith("custom:")
        or base_url_hostname(st.current_base_url or "") in ("localhost", "127.0.0.1"))
    if not config_routed and not is_custom:  # e
        detected = detect_provider_for_model(st.new_model, current_provider)
        if detected:
            st.target_provider, st.new_model = detected
    return None


def _switch_provider_label(st: _Switch) -> str:
    label = get_label(st.target_provider)
    if st.target_provider == "custom" and st.current_base_url:
        label = "Custom endpoint"
    if st.target_provider.startswith("custom:"):
        custom_pdef = resolve_provider_full(st.target_provider, st.user_providers, st.custom_providers)
        if custom_pdef is not None:
            label = custom_pdef.name
    return label


def _creds_for_switched_provider(st: _Switch) -> Optional[ModelSwitchResult]:
    """Credentials when the provider changed or ``--provider`` was given.

    ``providers.<name>`` blocks carry their own base_url + transport + key reference;
    resolve_runtime_provider() resolves by provider NAME and would re-resolve a block named
    "openai" from scratch (or hop to an aggregator), so use the pdef's endpoint directly."""
    user_pdef = None
    explicit_norm = st.explicit_provider.strip().lower()
    if st.explicit_provider and st.user_providers:
        from hermes_cli.providers import resolve_user_provider
        user_pdef = (resolve_user_provider(explicit_norm, st.user_providers)
                     or resolve_user_provider(st.target_provider, st.user_providers))
    if user_pdef is not None and user_pdef.base_url:
        entry_name = explicit_norm if st.user_providers.get(explicit_norm) else st.target_provider
        ucfg = st.user_providers.get(entry_name) or {}
        # Key reads go through the per-profile secret scope (multiplexed gateway).
        ukey = _entry_configured_key(ucfg, _scoped_key_env)
        try:
            st.resolve_runtime(
                requested=st.target_provider, explicit_api_key=ukey or None, explicit_base_url=user_pdef.base_url)
            # A keyless entry whose saved copy is for another origin (an unsaved edit moved it): the key
            # the resolver read from disk belongs to the previous host, so this one is probed keyless.
            moved = not ukey and _saved_entry_on_other_origin(entry_name, user_pdef.base_url)
            st.api_key, st.base_url = "" if moved else st.api_key or ukey, st.base_url or user_pdef.base_url
        except Exception:
            st.api_key, st.base_url, st.api_mode = ukey, user_pdef.base_url, ""
        # The entry's own headers, not the resolver's: it reads the on-disk copy, which an unsaved
        # edit may have moved to a new host (those headers belong to the previous one).
        st.validation_headers = _extra_headers_from_config(ucfg)
    elif st.target_provider == "custom" and st.current_base_url:
        # A bare-custom session switching models stays on its endpoint (#45597). Arriving from
        # ANOTHER provider (the per-turn config sync adopting ``provider: custom``) the configured
        # endpoint wins, or the new model is paired with the old provider's host and key (#73680).
        # With nothing configured the resolver either raises (st.* keep the session values) or
        # lands on OpenRouter's default or the ``OPENROUTER_BASE_URL`` mirror (#74143, #10622) —
        # the session endpoint is kept in all three cases.
        key, url = st.current_api_key, st.current_base_url
        if st.current_provider != "custom":
            with suppress(Exception):
                st.resolve_runtime(requested="custom")
            if st.base_url and not _fell_back_to_openrouter_default(st):
                key, url = st.api_key, st.base_url
        st.api_key, st.base_url = key, url
        st.api_mode = determine_api_mode(st.target_provider, st.base_url)
    else:
        # A URL-bearing LOCAL direct alias (ollama, vllm — labels that resolve to `custom`)
        # supplies its endpoint HERE as well as in _apply_direct_alias_endpoint: the resolver
        # refuses such an alias with no endpoint configured anywhere, and this alias does have
        # one. A built-in label (anthropic, openai, …) must NOT get the alias URL: its resolver
        # would pair the vendor key with the foreign host, and _apply_direct_alias_endpoint then
        # sees a same-origin credential and keeps it (#28660).
        from hermes_cli.runtime_provider import _resolves_to_custom
        da = DIRECT_ALIASES.get(st.resolved_alias) if st.resolved_alias else None
        alias_url = da.base_url if da is not None and _resolves_to_custom(st.target_provider) else None
        try:
            st.resolve_runtime(requested=st.target_provider, explicit_base_url=alias_url or None)
        except Exception as e:
            if st.target_provider.strip().lower() in LLAMACPP_ALIASES:
                # A local-runtime alias has no credential to add: the seam's own message ("server
                # isn't running" / "turned off") is the actionable one, the auth hint below is noise.
                return st.fail_on_target(str(e))
            return st.fail_on_target(
                f"{st.provider_label} is not connected: no API key or login was found for it. Add one with "
                f"`hermes auth add {st.target_provider}`, or pick a connected provider in /model.\n"
                f"  Details: {e}")
    return None


def _creds_for_current_provider(st: _Switch) -> Optional[ModelSwitchResult]:
    """Credentials when staying on the current provider. Mid-session ``/model <name>`` on a local
    Ollama-compatible endpoint keeps the endpoint in use; re-resolving bare ``custom`` from config
    can fall through to an unrelated default provider."""
    from hermes_cli.models_local import _get_ollama_request_headers, _same_ollama_native_root
    keep_current_ollama_endpoint = False
    ollama_headers: dict[str, str] = {}
    if st.current_provider == "custom" and st.current_base_url:
        try:
            from hermes_cli.models_local import should_use_ollama_native_catalog
            ollama_headers = _get_ollama_request_headers()
            _, configured_ollama_base = _ollama_configured_base()
            # Provider-level Ollama headers only belong to the configured native root; without
            # one there is no safe origin for them.
            if not configured_ollama_base or not _same_ollama_native_root(st.current_base_url, configured_ollama_base):
                ollama_headers = {}
                st.suppress_ollama_headers = True
            keep_current_ollama_endpoint = should_use_ollama_native_catalog(
                st.current_provider, st.current_base_url, headers=ollama_headers)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError):
            keep_current_ollama_endpoint = False
    if keep_current_ollama_endpoint:
        st.api_key = st.current_api_key or "no-key-required"
        st.base_url = st.current_base_url
        st.api_mode = determine_api_mode(st.current_provider, st.base_url)
        st.validation_headers = ollama_headers
    else:
        from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError, named_entry_not_serving
        try:
            st.resolve_runtime(requested=st.current_provider)
        except LocalRuntimeUnavailableError as e:
            return st.fail_on_target(str(e))  # keeping the last address would switch the chat to a dead server
        except Exception:
            pass
        # Bare ``custom``/``local`` sessions whose base_url is session-only (not a trusted config
        # ``model.base_url``) re-resolve to the OpenRouter DEFAULT — a host the user never picked
        # (#74143). Keep the session endpoint + key then (also when the resolver came back empty,
        # whatever host the session is on); a config-backed custom URL still wins so key/endpoint
        # rotation is not pinned to a stale session.
        # So does a chat on another address than ``providers.custom``: it is not that entry's.
        if st.current_provider in {"custom", "local"} and st.current_base_url and (
                not st.base_url or _fell_back_to_openrouter_default(st)
                or named_entry_not_serving("custom", st.base_url, st.current_base_url)):
            st.base_url, st.api_key = st.current_base_url, st.current_api_key
            st.api_mode = determine_api_mode(st.current_provider, st.base_url)
        elif not st.api_key or not st.base_url:
            # Nothing re-resolved for the provider the session already runs on (#44490): keep its key on its origin.
            same_origin = not st.base_url or base_url_origin(st.base_url) == base_url_origin(st.current_base_url)
            st.api_key, st.base_url = st.api_key or (st.current_api_key if same_origin else ""), st.base_url or st.current_base_url


def _fell_back_to_openrouter_default(st: _Switch) -> bool:
    """The bare-``custom`` resolver ended on an OpenRouter endpoint that is not a custom endpoint
    the user configured: the built-in default host, or the ``OPENROUTER_BASE_URL`` mirror — the
    credential ladder's last rung (#10622), which ``provider: custom`` reaches only when no
    ``CUSTOM_BASE_URL`` / trusted ``model.base_url`` exists."""
    from hermes_cli.runtime_provider_custom import custom_endpoint_source
    mirror = _openrouter_mirror_base_url()
    if mirror and st.base_url.rstrip("/") == mirror and not custom_endpoint_source():
        return True
    return (base_url_host_matches(st.base_url, "openrouter.ai")
            and not base_url_host_matches(st.current_base_url, "openrouter.ai"))


def _openrouter_mirror_base_url() -> str:
    """``OPENROUTER_BASE_URL``, read the way the resolver reads it (env, or the profile's secret
    scope). A guard read, not a credential fetch: a read that fails — unscoped under multiplexing —
    must leave the mirror undetected so its caller keeps the session endpoint, rather than raising
    out of ``switch_model`` where the resolver's own read of the same name is suppressed."""
    from agent.secret_scope import get_secret_str
    try:
        return (get_secret_str("OPENROUTER_BASE_URL", "") or "").strip().rstrip("/")
    except Exception:
        return ""


def _resolve_switch_credentials(st: _Switch) -> Optional[ModelSwitchResult]:
    """COMMON PATH part 1: credentials, direct-alias endpoint override, and the api_mode for the
    final (provider, base_url) before validation."""
    st.provider_label = _switch_provider_label(st)
    st.api_key, st.base_url = st.current_api_key, st.current_base_url
    creds = _creds_for_switched_provider if st.provider_changed or st.explicit_provider else _creds_for_current_provider
    if (fail := creds(st)) is not None:
        return fail

    # Direct alias override: use the alias's exact base_url if set.
    if st.resolved_alias:
        _ensure_direct_aliases()
        da = DIRECT_ALIASES.get(st.resolved_alias)
        if da is not None and da.base_url:
            _apply_direct_alias_endpoint(st, da)
            st.alias_endpoint_applied = True

    # Fills an empty mode (alias cleared it) and overrides a STALE mode carried from previous
    # session state when the host mandates one wire protocol (e.g. gpt-5.x on api.openai.com
    # would otherwise 400 on tools+reasoning). ``codex_app_server`` is the resolver's
    # ``model.openai_runtime`` opt-in, not a wire protocol the host can mandate: keep it.
    from hermes_cli.providers import is_actual_route
    mandated_mode = "chat_completions" if is_actual_route(st.target_provider, st.base_url) else host_mandated_api_mode(st.base_url)
    if mandated_mode is not None and st.api_mode != "codex_app_server":
        st.api_mode = mandated_mode
    st.api_mode = st.api_mode or determine_api_mode(st.target_provider, st.base_url)
    return None


def _validate_switch(st: _Switch) -> Optional[ModelSwitchResult]:
    """COMMON PATH part 2: normalize the model name for the target provider, validate it, and
    accept config-declared models the remote catalog lacks."""
    from hermes_cli.models_local import _get_ollama_request_headers
    from hermes_cli.models_validate import validate_requested_model
    st.new_model = _resolve_named_custom_model_id(st.new_model, st.target_provider, st.custom_providers)
    st.new_model = normalize_model_for_provider(strip_ollama_prefix(st.new_model, st.base_url), st.target_provider)

    from hermes_cli.chat_catalog import is_known_non_chat_model
    if is_known_non_chat_model(st.new_model):
        return st.fail(
            f"`{st.new_model}` is a generation model and cannot be used for chat. "
            "Pick a chat model, or use image generation for image models.",
            new_model=st.new_model, target_provider=st.target_provider, provider_label=st.provider_label)

    if st.target_provider.strip().lower() == "ollama":
        headers = {} if st.suppress_ollama_headers else (st.validation_headers or _get_ollama_request_headers())
    else:
        headers = st.validation_headers or (
            _extra_headers_from_config(st.user_providers.get(st.target_provider))
            if st.user_providers and st.target_provider in st.user_providers else None)
    # A ``providers.<key>`` endpoint is the user's own: validate it as a custom endpoint (an id its
    # listing lacks is soft-accepted) whether the slug arrived as ``custom:<key>`` or the bare key
    # the picker rows carry — otherwise the bare spelling fell into the built-in live-listing
    # branch and hard-rejected the very model the user selected.
    validate_as = st.target_provider
    if not validate_as.lower().startswith("custom"):
        pdef = resolve_provider_full(validate_as, st.user_providers, st.custom_providers)
        # A settings-only ``providers.<slug>`` block (no endpoint of its own) is not a
        # user-defined endpoint: only a block declaring a base_url takes the custom
        # validation branch (#120020; mirrors ``_lap_lmstudio_row``'s endpoint test).
        if pdef is not None and pdef.source == "user-config" and (pdef.base_url or ""):
            validate_as = f"custom:{validate_as}"
    declared = _config_declares_model(st.new_model, st.target_provider, st.base_url, st.user_providers, st.custom_providers)
    try:
        validation = validate_requested_model(
            st.new_model, validate_as, api_key=st.api_key, base_url=st.base_url, api_mode=st.api_mode or None,
            headers=headers, declared=declared and st.trust_config)
    except Exception as e:
        validation = {"accepted": False, "persist": False, "recognized": False, "message": f"Could not validate `{st.new_model}`: {e}"}

    st.validation = validation
    if not validation.get("accepted"):
        if not declared:
            return st.fail(
                validation.get("message", "Invalid model"), new_model=st.new_model,
                target_provider=st.target_provider, provider_label=st.provider_label)
        st.validation = {"accepted": True, "persist": True, "recognized": False, "message": validation.get("message", "")}
    return None


def _opencode_api_mode(provider: str, model: str, api_key: str) -> str:
    # Re-derive api_mode from the effective model rather than the persisted api_mode: the opencode providers
    # serve both anthropic_messages and chat_completions models, so the previous session's mode must not
    # leak across /model switches. Refs #16878.
    # opencode-zen/go must always re-derive api_mode from the target model (not the stale persisted
    # api_mode), because the same provider serves both anthropic_messages (e.g. minimax-m2.7) and
    # chat_completions (e.g. deepseek-v4-flash) and switching models via /model would otherwise carry the
    # previous mode forward, stripping /v1 from base_url for chat_completions models and 404'ing. Refs
    # #16878.
    from hermes_cli.models import opencode_model_api_mode
    return opencode_model_api_mode(provider, model)


def _nous_api_mode(provider: str, model: str, api_key: str) -> str:
    # Portal serves anthropic/* on /v1/messages and everything else on /chat/completions;
    # re-derive from the FINAL model so alias clears / empty fallbacks cannot leave Claude on the
    # OpenAI wire.
    from hermes_cli.providers import nous_api_mode
    return nous_api_mode(model)


# Per-provider api_mode overrides applied after validation, keyed on the final target provider
# (the key sets are disjoint, so exactly one — or none — fires).
_PROVIDER_API_MODE_OVERRIDES: dict[str, Any] = {
    **dict.fromkeys(("opencode-zen", "opencode-go", "opencode"), _opencode_api_mode),
    **dict.fromkeys(("nous", "nous-portal", "nousresearch"), _nous_api_mode)}


def model_derived_api_mode(provider: str, model: str, api_key: str = "") -> Optional[str]:
    """api_mode re-derived from the FINAL model for providers that serve several wire formats behind one
    endpoint (OpenCode Zen/Go and custom providers extending a family slug, Nous, and any provider profile
    declaring ``api_mode_for_model``); None when the provider's wire is fixed by its endpoint. A persisted
    api_mode from an earlier model of such a provider is never authoritative — resume paths must call this
    instead of honoring the row (#96066)."""
    from hermes_cli.models import opencode_provider_family
    key = str(provider or "").strip().lower()
    override = _PROVIDER_API_MODE_OVERRIDES.get(opencode_provider_family(key) or key)
    if override is None and key:
        from providers import get_provider_profile
        profile = get_provider_profile(key)
        if profile is not None:
            from agent.provider_route_hooks import model_api_mode
            return model_api_mode(profile, model, api_key=api_key or "")
    return override(key, model, api_key) if override is not None else None


def _build_switch_result(st: _Switch) -> ModelSwitchResult:
    """COMMON PATH part 3: final api_mode / base_url shaping, metadata, warnings."""
    from hermes_cli.runtime_provider_custom import persisted_provider_id
    provider_changed = st.provider_changed
    st.target_provider = persisted_provider_id(st.target_provider, st.user_providers, st.base_url)
    derived = model_derived_api_mode(st.target_provider, st.new_model, st.api_key)
    if derived is not None:
        st.api_mode = derived
    if not st.api_mode:
        st.api_mode = determine_api_mode(st.target_provider, st.base_url, model=st.new_model)

    # OpenCode base URLs end with /v1 for OpenAI-compatible models but the Anthropic SDK prepends
    # its own /v1/messages: strip for anthropic_messages, re-append for
    # chat_completions/codex_responses (mirrors resolve_runtime_provider).
    from hermes_cli.models import normalize_opencode_base_url, opencode_provider_family
    if opencode_provider_family(st.target_provider) is not None and isinstance(st.base_url, str):
        st.base_url = normalize_opencode_base_url(st.target_provider, st.api_mode, st.base_url)

    capabilities = get_model_capabilities(st.target_provider, st.new_model, allow_network=True)
    from agent.compaction.modes.native import resolve_native_compaction_capabilities
    runtime_capabilities = resolve_native_compaction_capabilities(
        model=st.new_model, base_url=st.base_url, provider=st.target_provider,
        is_codex_backend=st.target_provider.strip().lower() == "openai-codex")
    model_info = get_model_info(st.target_provider, st.new_model, allow_network=True)

    warnings = [w for w in (st.validation.get("message"), _check_hermes_model_warning(st.new_model)) if w]

    # Carry the switched provider's request_overrides (custom_providers ``extra_body`` such as
    # chat_template_kwargs) so the gateway applies them like the default-provider path does.
    try:
        from hermes_cli.runtime_provider import _get_named_custom_provider, _custom_provider_request_overrides
        cp_for_ro = _get_named_custom_provider(st.target_provider)
        request_overrides = _custom_provider_request_overrides(cp_for_ro) or None if cp_for_ro else None
    except Exception:
        request_overrides = None
    return ModelSwitchResult(
        success=True, new_model=st.new_model, target_provider=st.target_provider,
        provider_changed=provider_changed, api_key=st.api_key, base_url=st.base_url, api_mode=st.api_mode,
        request_overrides=dict(request_overrides or {}), warning_message=" | ".join(warnings) if warnings else "",
        provider_label=st.provider_label, resolved_via_alias=st.resolved_alias, capabilities=capabilities,
        runtime_capabilities={
            k: v for k, v in runtime_capabilities.items() if isinstance(k, str) and isinstance(v, bool)},
        model_info=model_info, is_global=st.is_global, alias_endpoint_applied=st.alias_endpoint_applied)


def switch_model(
    raw_input: str, current_provider: str, current_model: str, current_base_url: str = "",
    current_api_key: str = "", is_global: bool = False, explicit_provider: str = "",
    user_providers: dict | None = None, custom_providers: list | None = None, trust_config: bool = True) -> ModelSwitchResult:
    """Core model-switching pipeline shared between CLI and gateway.

    Route (PATH A with ``--provider``, else PATH B) -> credentials -> validation -> result; each
    step returns a failure :class:`ModelSwitchResult` to stop the chain, or ``None`` to continue.
    ``user_providers`` / ``custom_providers`` are config.yaml's ``providers:`` dict and list. A model
    they name needs no check with its endpoint, unless not ``trust_config`` (that endpoint is being saved)."""
    st = _Switch(
        raw_input=raw_input, current_provider=(current := managed_local_identity(current_provider, current_base_url)),
        current_model=current_model, current_base_url=current_base_url, current_api_key=current_api_key, is_global=is_global,
        explicit_provider=explicit_provider, user_providers=user_providers, custom_providers=custom_providers,
        new_model=raw_input.strip(), target_provider=current, trust_config=trust_config)
    route = _route_explicit_provider if explicit_provider else _route_from_model_input
    for step in (route, _resolve_switch_credentials, _validate_switch):
        if (fail := step(st)) is not None:
            if moves_to_managed_local(current, st.explicit_provider or st.target_provider, user_providers, custom_providers):
                fail.local_pick_failed = st.validation.get("failed") or ("server" if step is _resolve_switch_credentials else "other")
            return fail
    return _build_switch_result(st)


def model_selection_config_updates(result: ModelSwitchResult, current_model_cfg: Any, alias_credential: Optional[dict] = None) -> dict[str, Any]:
    """The ONE config.yaml shape a persisted model selection produces, as ``model.<key>`` -> value
    (``None`` = clear). ``current_model_cfg`` is the on-disk ``model:`` block (raw).

    base_url/api_mode are freshly resolved for the target route, so they are always synced —
    ``None`` when the target has none — otherwise the OLD provider's endpoint/wire-protocol lingers
    (#25106). A context pin is dropped only when its route identity changed (fail-closed).
    Non-custom targets resolve credentials from env/auth.json/the pool, so an inline
    ``model.api_key`` is a leftover that would contaminate later custom resolution. For custom
    targets the inline key belongs to ONE endpoint: it survives only a same-route re-pick (same
    provider and base_url) — ``custom:a`` -> ``custom:b`` must not hand endpoint A's secret to B.
    The ``key_env`` / ``api_key_env`` credential POINTER (written by custom-endpoint activation
    and, for REGISTRY providers too, by the Desktop settings UI (#106336); resolved by
    runtime_provider / auxiliary_client / ``auth._model_level_key_env``) clears only when the
    route changed: left behind it routes the NEW provider's requests to the OLD endpoint's env
    var, but a same-provider same-base_url model re-pick keeps it whatever the provider is. The
    dashboard re-adds an explicitly submitted key / the target provider's own pointer after this
    (``model_assignment.apply_main_model_assignment`` / ``_resolve_assignment_credentials``). ``alias_credential``
    (the picked alias's own on-disk key field, ``alias_credential_on_disk``) is applied last, over the clears."""
    from hermes_cli.route_identity import ENDPOINT_CREDENTIAL_KEYS, ENDPOINT_KEY_POINTER_KEYS, should_clear_context_pin
    model_cfg = current_model_cfg if isinstance(current_model_cfg, dict) else {}
    updates: dict[str, Any] = {
        "default": result.new_model, "provider": result.target_provider,
        "base_url": result.base_url or None, "api_mode": result.api_mode or None,
    }
    if "context_length" in model_cfg:
        if should_clear_context_pin(
                model_cfg.get("default") or model_cfg.get("model"), result.new_model,
                model_cfg.get("base_url"), result.base_url, model_cfg.get("provider"), result.target_provider):
            updates["context_length"] = None
    target = str(result.target_provider or "").strip().lower()
    route_changed = selection_route_changed(model_cfg, result)
    from hermes_cli.runtime_provider import _resolves_to_custom  # ollama / vllm aliases keep their key pointer too
    alias_target = result.target_provider
    if alias_credential and not (target.startswith("custom") or _resolves_to_custom(target)):
        if named_alias_needs_custom_route(target, result.base_url, alias_credential):
            alias_target = "custom"
        else:
            alias_credential = None
    stale = list(ENDPOINT_CREDENTIAL_KEYS) if (not target.startswith("custom") or route_changed or alias_credential) else []
    stale += list(ENDPOINT_KEY_POINTER_KEYS) if (route_changed or alias_credential) else []
    for key in stale:
        if key in model_cfg:
            updates[key] = None
    if alias_credential:  # its key on a named entry's route would lose to that entry's at relaunch
        updates.update(alias_credential, provider=alias_route_provider(alias_target, None))
    return updates


def selection_route_changed(model_cfg: dict, result: ModelSwitchResult) -> bool:
    """Provider or endpoint differs between a ``model:`` block and the switch target. The one
    route-identity test for endpoint-bound credentials (inline keys, ``key_env``, launch keys)."""
    if str(model_cfg.get("provider") or "").strip().lower() != str(result.target_provider or "").strip().lower():
        return True
    return normalize_route_base_url(model_cfg.get("base_url")) != normalize_route_base_url(result.base_url)


def apply_model_selection(model_cfg: Any, result: ModelSwitchResult, *, mask_cleared: bool = False) -> dict:
    """Apply the canonical shape to an in-memory ``model:`` dict (``None`` = key removed) for
    callers that save a whole config document they are already mutating.

    ``mask_cleared``: a key the switch clears that *model_cfg* holds is set to ``None`` instead of
    removed. For a document saved to Remote Config, where *model_cfg* is the EFFECTIVE block and
    a removal only drops the profile override, so an upper level's old-endpoint ``api_key`` /
    ``key_env`` / ``context_length`` would still apply at the new endpoint (contract §5.4: a
    stored null is "no value"). The same rule :func:`persist_model_selection` applies."""
    return _merge_selection_updates(model_cfg, model_selection_config_updates(result, model_cfg, alias_credential_on_disk(None, result)),
                                    mask_cleared=mask_cleared)


def _merge_selection_updates(model_cfg: Any, updates: dict[str, Any], *, mask_cleared: bool = False) -> dict:
    model_cfg = dict(model_cfg) if isinstance(model_cfg, dict) else {}
    for key, value in updates.items():
        if value is None and not (mask_cleared and key in model_cfg):
            model_cfg.pop(key, None)
        else:
            model_cfg[key] = value
    return model_cfg


def remote_model_selection_guard(before: Any, after: Any) -> None:
    """Remote Config: refuse a whole-document model assignment when any ``model.*`` key it
    changes is locked by an upper level. A bulk save omits a locked key instead of raising, which
    would land the rest of the route (a new endpoint with the old provider, say) half-applied;
    :func:`persist_model_selection` gets the same all-or-nothing refusal from its one keyed write.
    No-op for the file backend."""
    from hermes_cli.config_backend import ConfigLockedError, get_config_backend, supports_file_tooling
    if supports_file_tooling():
        return
    from hermes_constants import get_hermes_home
    before = before if isinstance(before, dict) else {}
    after = after if isinstance(after, dict) else {}
    backend, home = get_config_backend(), get_hermes_home()
    for key in sorted(set(before) | set(after)):
        if before.get(key, _MISSING) != after.get(key, _MISSING):
            level = backend.locked(home, f"model.{key}")
            if level:
                raise ConfigLockedError(f"model.{key}", level)


_MISSING = object()


def persist_model_selection(result: ModelSwitchResult, config_path: Any = None) -> None:
    """Write a successful :func:`switch_model` result to ``config_path`` (default:
    ``HERMES_HOME/config.yaml`` — the context override or ``HERMES_HOME`` at call time).

    Build the complete selection from one raw snapshot, preserving sibling settings and secret
    references, then publish once. Per-key publication can leave a mixed route after a failed
    write or an overlapping selection. ``should_clear_context_pin`` can do cold-start disk I/O
    — async callers run this on a worker thread.

    The replace deletes keys missing from the snapshot, so every route decision (and its disk
    I/O) is made from a pre-read BEFORE the snapshot; read -> merge -> replace is then a pure
    in-memory section. Only when another writer changed ``model:`` in between are the updates
    recomputed against the fresh block. ``_CONFIG_LOCK`` is in-process only: a cross-process
    config lock, once one exists, must wrap the same section."""
    from pathlib import Path
    from hermes_cli.config import _CONFIG_LOCK, atomic_config_replace, get_config_path, read_user_config_raw
    from hermes_cli.config_backend import finish_interactive_config_save, supports_file_tooling
    path = Path(config_path) if config_path else get_config_path()
    planned_from = (raw_cfg := read_user_config_raw(path)).get("model")
    alias_credential = alias_credential_on_disk(raw_cfg, result)
    updates = model_selection_config_updates(result, planned_from, alias_credential)
    if not supports_file_tooling():
        # No config file (Remote Config): one keyed write, so a lock on any key refuses the whole
        # switch instead of a document save silently omitting the locked part. The planned-from
        # block is the EFFECTIVE one, so a key it holds may come from an upper level, where a
        # profile-level unset cannot reach it (contract §5.4): an inherited old-endpoint api_key
        # would stay active at the new endpoint. A key the switch clears and the effective block
        # still holds is therefore masked with null ("no value"); an absent one is just unset.
        from hermes_cli.config_backend import Changes, write_changes
        held = planned_from if isinstance(planned_from, dict) else {}
        masked = _merge_selection_updates(held, updates, mask_cleared=True)
        write_changes(path, Changes(
            set={f"model.{k}": masked[k] for k in updates if k in masked},
            unset=tuple(f"model.{k}" for k in updates if k not in masked)))
        return
    with _CONFIG_LOCK:
        config = read_user_config_raw(path)
        model_cfg = config.get("model")
        if model_cfg != planned_from:
            updates = model_selection_config_updates(result, model_cfg, alias_credential)
        merged = _merge_selection_updates(model_cfg, updates)
        if isinstance(model_cfg, dict):
            # A YAML anchor on ``model:`` reused elsewhere (``vision: *route``) loads as ONE shared
            # dict; edit it in place so every alias carries the new route, as the shared node on
            # disk will. A fresh copy left the alias stale and the round-trip merge wrote it back.
            model_cfg.clear()
            model_cfg.update(merged)
        else:
            config["model"] = merged
        atomic_config_replace(path, config)
    finish_interactive_config_save(path)


def _scoped_key_env(name: str) -> str:
    """Read a provider key env var the way the chat path does, honouring the per-profile scope.

    With a secret scope installed (multiplexed gateway turn, dashboard/kanban workers) the scope's
    verdict is authoritative: a hit is this profile's key, a miss must not borrow another profile's
    value from the process env or the default ``.env``. Multiplexing on with no scope fails closed
    (``UnscopedSecretError`` -> ""). Otherwise resolve through ``get_env_prefer_dotenv`` — the
    chain ``client_lifecycle`` uses for the actual request — so a ``key_env`` that lives only in
    ``$HERMES_HOME/.env`` authenticates the ``/model`` verification probe (#109315) and a rotated
    ``.env`` beats a stale value inherited from the parent shell."""
    if not name:
        return ""
    try:
        from agent.secret_scope import current_secret_scope, get_secret, is_multiplex_active
        if current_secret_scope() is not None or is_multiplex_active():
            return (get_secret(name, "") or "").strip()
        from agent.credential_pool import get_env_prefer_dotenv
        value = (get_env_prefer_dotenv(name) or "").strip()
        if "${" in value:  # a .env template: the value a load publishes, not the literal line
            from hermes_cli.env_loader import resolve_home_dotenv
            from hermes_constants import get_hermes_home
            value = (resolve_home_dotenv(get_hermes_home()).get(name) or os.getenv(name, "")).strip()
        return value
    except Exception:
        return ""
