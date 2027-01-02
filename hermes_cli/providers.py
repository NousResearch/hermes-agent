"""Single source of truth for provider identity in Hermes Agent."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

from agent.command_token_source import build_command_token_provider
from hermes_cli.config_providers import coerce_provider_id, normalize_extra_headers
from utils import base_url_host_matches, base_url_hostname

logger = logging.getLogger(__name__)


# -- Hermes overlay: metadata models.dev doesn't provide ----------------------

@dataclass(frozen=True)
class HermesOverlay:
    """Hermes-specific provider metadata layered on top of models.dev."""

    transport: str = "openai_chat"        # openai_chat | anthropic_messages | codex_responses
    is_aggregator: bool = False
    auth_type: str = "api_key"            # api_key | oauth_device_code | oauth_external | external_process
    extra_env_vars: tuple[str, ...] = ()  # env vars models.dev doesn't list
    base_url_override: str = ""           # override if models.dev URL is wrong/missing
    base_url_env_var: str = ""            # env var for user-custom base URL


HERMES_OVERLAYS: dict[str, HermesOverlay] = {
    "moa": HermesOverlay(auth_type="virtual", base_url_override="moa://local"),
    "openrouter": HermesOverlay(is_aggregator=True, base_url_env_var="OPENROUTER_BASE_URL"),
    "nous": HermesOverlay(auth_type="oauth_device_code", base_url_override="https://inference-api.nousresearch.com/v1"),
    "openai-codex": HermesOverlay(transport="codex_responses", auth_type="oauth_external",
                                  base_url_override="https://chatgpt.com/backend-api/codex"),
    "openai-api": HermesOverlay(transport="codex_responses", base_url_override="https://api.openai.com/v1",
                                base_url_env_var="OPENAI_BASE_URL"),
    "xai-oauth": HermesOverlay(transport="codex_responses", auth_type="oauth_external",
                               base_url_override="https://cli-chat-proxy.grok.com/v1", base_url_env_var="XAI_BASE_URL"),
    "qwen-oauth": HermesOverlay(auth_type="oauth_external", base_url_override="https://portal.qwen.ai/v1",
                                base_url_env_var="HERMES_QWEN_BASE_URL"),
    "lmstudio": HermesOverlay(extra_env_vars=("LM_API_KEY",), base_url_override="http://127.0.0.1:1234/v1",
                              base_url_env_var="LM_BASE_URL"),
    "anthropic": HermesOverlay(transport="anthropic_messages", extra_env_vars=("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")),
    "zai": HermesOverlay(extra_env_vars=("GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY"), base_url_env_var="GLM_BASE_URL"),
    "kimi-for-coding": HermesOverlay(base_url_env_var="KIMI_BASE_URL"),
    "stepfun": HermesOverlay(extra_env_vars=("STEPFUN_API_KEY",),
                             base_url_override="https://api.stepfun.ai/step_plan/v1",
                             base_url_env_var="STEPFUN_BASE_URL"),
    "minimax": HermesOverlay(transport="anthropic_messages", base_url_env_var="MINIMAX_BASE_URL"),
    "minimax-oauth": HermesOverlay(transport="anthropic_messages", auth_type="oauth_external",
                                   base_url_override="https://api.minimax.io/anthropic"),
    "minimax-cn": HermesOverlay(transport="anthropic_messages", base_url_env_var="MINIMAX_CN_BASE_URL"),
    "deepseek": HermesOverlay(base_url_env_var="DEEPSEEK_BASE_URL"),
    "alibaba": HermesOverlay(base_url_env_var="DASHSCOPE_BASE_URL"),
    "alibaba-coding-plan": HermesOverlay(base_url_env_var="ALIBABA_CODING_PLAN_BASE_URL"),
    "vercel": HermesOverlay(is_aggregator=True),
    "opencode": HermesOverlay(is_aggregator=True, base_url_env_var="OPENCODE_ZEN_BASE_URL"),
    "opencode-go": HermesOverlay(is_aggregator=True, base_url_env_var="OPENCODE_GO_BASE_URL"),
    "kilo": HermesOverlay(is_aggregator=True, base_url_env_var="KILOCODE_BASE_URL"),
    "huggingface": HermesOverlay(is_aggregator=True, base_url_env_var="HF_BASE_URL"),
    "novita": HermesOverlay(is_aggregator=True, base_url_env_var="NOVITA_BASE_URL"),
    "xai": HermesOverlay(transport="codex_responses", base_url_override="https://api.x.ai/v1", base_url_env_var="XAI_BASE_URL"),
    "nvidia": HermesOverlay(base_url_override="https://integrate.api.nvidia.com/v1", base_url_env_var="NVIDIA_BASE_URL"),
    "xiaomi": HermesOverlay(base_url_env_var="XIAOMI_BASE_URL"),
    "tencent-tokenhub": HermesOverlay(base_url_env_var="TOKENHUB_BASE_URL"),
    "tencent-tokenplan": HermesOverlay(transport="anthropic_messages",
                                       base_url_override="https://api.lkeap.cloud.tencent.com/plan/anthropic",
                                       base_url_env_var="TOKENPLAN_BASE_URL"),
    "arcee": HermesOverlay(base_url_override="https://api.arcee.ai/api/v1", base_url_env_var="ARCEE_BASE_URL"),
    # models.dev lists CommandCode under CMD_API_KEY; the plugin profile and docs use COMMANDCODE_API_KEY.
    "commandcode": HermesOverlay(extra_env_vars=("COMMANDCODE_API_KEY",),
                                 base_url_override="https://api.commandcode.ai/provider/v1",
                                 base_url_env_var="COMMANDCODE_BASE_URL"),
    "gmi": HermesOverlay(extra_env_vars=("GMI_API_KEY",), base_url_override="https://api.gmi-serving.com/v1",
                         base_url_env_var="GMI_BASE_URL"),
    "fireworks": HermesOverlay(extra_env_vars=("FIREWORKS_API_KEY",),
                               base_url_override="https://api.fireworks.ai/inference/v1"),
    "actual": HermesOverlay(transport="chat_completions", extra_env_vars=("ACTUAL_API_KEY",),
                            base_url_override="https://api.actual.inc/v1", base_url_env_var="ACTUAL_BASE_URL"),
    "upstage": HermesOverlay(extra_env_vars=("UPSTAGE_API_KEY",), base_url_override="https://api.upstage.ai/v1",
                             base_url_env_var="UPSTAGE_BASE_URL"),
    "nebius-token-factory": HermesOverlay(extra_env_vars=("NEBIUS_API_KEY", "NEBIUS_TOKEN_FACTORY_API_KEY"),
                                          base_url_override="https://api.tokenfactory.nebius.com/v1",
                                          base_url_env_var="NEBIUS_BASE_URL"),
    "ollama-cloud": HermesOverlay(base_url_override="https://ollama.com/v1", base_url_env_var="OLLAMA_BASE_URL"),
    # Azure Foundry serves OpenAI- and Anthropic-style endpoints; transport comes from model.api_mode.
    "azure-foundry": HermesOverlay(base_url_env_var="AZURE_FOUNDRY_BASE_URL"),
    "bedrock": HermesOverlay(transport="bedrock_converse", auth_type="aws_sdk"),
    # Vertex is OAuth2 (service-account JSON / ADC), resolved by agent/vertex_adapter.py. Without an
    # overlay get_provider("vertex") is None and auxiliary_client._preserve_provider_with_base_url
    # would treat a Vertex MoA slot as an unknown custom endpoint, losing the identity
    # _refresh_provider_credentials() needs to re-mint an expired token on 401.
    "vertex": HermesOverlay(auth_type="vertex"),
}


# -- Resolved provider -------------------------------------------------------

@dataclass
class ProviderDef:
    """Complete provider definition — merged from models.dev + overlay + user config."""

    id: str
    name: str
    transport: str                        # openai_chat | anthropic_messages | codex_responses
    api_key_env_vars: tuple[str, ...]     # all env vars to check for API key
    base_url: str = ""
    base_url_env_var: str = ""
    is_aggregator: bool = False
    auth_type: str = "api_key"
    doc: str = ""
    source: str = ""                      # "models.dev", "hermes", "user-config"


# -- Aliases: human-friendly / legacy names grouped by canonical (models.dev where possible) id;
# ``ALIASES`` is the inverted lookup table. ---------------------------------------------------
_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "openrouter": ("openai",), "zai": ("glm", "z-ai", "z.ai", "zhipu"), "xai": ("x-ai", "x.ai", "grok"),
    "xai-oauth": ("grok-oauth", "xai-oauth", "x-ai-oauth", "xai-grok-oauth"),
    "nvidia": ("nim", "nvidia-nim", "build-nvidia", "nemotron"),
    "kimi-for-coding": ("kimi", "kimi-coding", "kimi-coding-cn", "moonshot"),
    "stepfun": ("step", "stepfun-coding-plan"), "minimax-cn": ("minimax-china", "minimax_cn"),
    "anthropic": ("claude", "claude-code"), "openai-codex": ("chatgpt", "chatgpt-codex"),
    "vercel": ("ai-gateway", "aigateway", "vercel-ai-gateway"),
    "opencode": ("opencode-zen", "zen"), "opencode-go": ("go", "opencode-go-sub"), "kilo": ("kilocode", "kilo-code", "kilo-gateway"),
    "deepseek": ("deep-seek",), "alibaba": ("dashscope", "aliyun", "qwen", "alibaba-cloud"),
    "alibaba-coding-plan": ("alibaba_coding", "alibaba-coding", "alibaba_coding_plan"),
    "huggingface": ("hf", "hugging-face", "huggingface-hub"), "novita": ("novita-ai", "novitaai"),
    "xiaomi": ("mimo", "xiaomi-mimo"), "tencent-tokenhub": ("tencent", "tokenhub", "tencent-cloud", "tencentmaas"),
    "tencent-tokenplan": ("tokenplan", "tencent-lkeap"),
    "bedrock": ("aws", "aws-bedrock", "amazon-bedrock", "amazon"), "arcee": ("arcee-ai", "arceeai"),
    "gmi": ("gmi-cloud", "gmicloud"), "fireworks": ("fireworks-ai", "fw"), "upstage": ("solar",),
    "actual": ("actual-computer", "actualcomputer", "aci"),
    "nebius-token-factory": ("nebius", "nebius-tokenfactory", "nebius-tf", "token-factory", "tokenfactory"),
    "lmstudio": ("lmstudio", "lm-studio", "lm_studio"),
    # Local OpenAI-compatible servers route through the generic "custom" provider,
    # matching hermes_cli.auth and hermes_cli.models so every layer agrees. Issue #62213.
    "custom": ("ollama", "local", "vllm", "llamacpp", "llama.cpp", "llama-cpp"),
}
ALIASES: dict[str, str] = {alias: canon for canon, aliases in _ALIAS_GROUPS.items() for alias in aliases}
# Legacy typed names that alias a provider other than the one whose host they name: ``openai``
# still selects OpenRouter when typed, but a URL inferred as ``openai`` is api.openai.com.
_HOST_IDENTITY_ALIAS_EXCEPTIONS = frozenset({"openai"})


# -- Display labels for providers not in the models.dev catalog ---------------

_LABEL_OVERRIDES: dict[str, str] = {
    "moa": "Mixture of Agents", "nous": "Nous Portal", "openai-codex": "ChatGPT or Codex Subscription",
    "stepfun": "StepFun Step Plan", "xiaomi": "Xiaomi MiMo", "gmi": "GMI Cloud",
    "upstage": "Upstage Solar", "actual": "Actual Computer", "tencent-tokenhub": "Tencent TokenHub",
    "nebius-token-factory": "Nebius Token Factory", "tencent-tokenplan": "Tencent TokenPlan", "lmstudio": "LM Studio",
    "custom": "Custom endpoint", "bedrock": "AWS Bedrock", "vertex": "Google Vertex AI", "ollama-cloud": "Ollama Cloud",
    "xai-oauth": "xAI Grok OAuth (SuperGrok / Premium+)",
}


# -- Transport → API mode mapping ---------------------------------------------

TRANSPORT_TO_API_MODE: dict[str, str] = {
    "openai_chat": "chat_completions", "anthropic_messages": "anthropic_messages",
    "codex_responses": "codex_responses", "bedrock_converse": "bedrock_converse",
}


# -- Helper functions ---------------------------------------------------------

def _overlay_profiles() -> list:
    """Registered profiles that declare a ``provider_overlay`` (no plugin-dir rescan on a miss)."""
    from providers import list_providers
    return [prof for prof in list_providers() if prof.provider_overlay]


def _overlay_profile(name: str, profiles: Optional[list] = None):
    """The overlay-declaring profile *name* (its id, models.dev id or an overlay alias) belongs to, or
    None. *profiles*: an ``_overlay_profiles()`` result a loop already fetched."""
    if not name:
        return None
    return next((prof for prof in (_overlay_profiles() if profiles is None else profiles)
                 if name in (prof.name, prof.models_dev_id, *prof.overlay_aliases)), None)


def _profile_overlay_key(prof) -> str:
    return prof.models_dev_id or prof.name


def hermes_overlays() -> dict[str, HermesOverlay]:
    """``HERMES_OVERLAYS`` plus the overlays registered profiles declare (``provider_overlay``)."""
    merged = dict(HERMES_OVERLAYS)
    for prof in _overlay_profiles():
        merged.setdefault(_profile_overlay_key(prof), HermesOverlay(**prof.provider_overlay))
    return merged


_STATIC_CANONICAL_IDS: frozenset[str] = frozenset()


def _is_static_canonical(key: str) -> bool:
    """Whether *key* is a built-in canonical id (static tables + the auth registry's built-in rows).

    Those never take a profile overlay's name, so ``normalize_provider`` answers them without
    the per-home profile scan. Asked mid-``hermes_cli.auth`` import (plugin discovery), before its
    built-in set exists, only the local tables answer and nothing is cached.
    """
    global _STATIC_CANONICAL_IDS
    if not _STATIC_CANONICAL_IDS:
        try:
            from hermes_cli.auth import BUILTIN_PROVIDER_IDS
        except ImportError:
            return key in HERMES_OVERLAYS or key in _ALIAS_GROUPS
        _STATIC_CANONICAL_IDS = BUILTIN_PROVIDER_IDS | frozenset(_ALIAS_GROUPS) | frozenset(HERMES_OVERLAYS)
    return key in _STATIC_CANONICAL_IDS


def normalize_provider(name: str, overlay_profiles: Optional[list] = None) -> str:
    """Resolve aliases and normalise casing to a canonical provider id.

    *overlay_profiles*: an ``_overlay_profiles()`` result, so a loop over many names reads the
    profile list once instead of per name."""
    key = name.strip().lower()
    if key in ALIASES:
        return ALIASES[key]
    prof = None if _is_static_canonical(key) else _overlay_profile(key, overlay_profiles)
    return _profile_overlay_key(prof) if prof is not None else key


def normalize_host_provider(name: str) -> str:
    """Canonical id for a provider *inferred from an endpoint host* (``_infer_provider_from_url``).

    Like :func:`normalize_provider`, except a legacy alias naming another provider's host keeps
    its own identity, so api.openai.com never reads as OpenRouter's endpoint."""
    key = name.strip().lower()
    return key if key in _HOST_IDENTITY_ALIAS_EXCEPTIONS else normalize_provider(key)


def overlay_profile_id(canonical: str) -> str:
    """The provider id of the overlay profile *canonical* names (``github-copilot`` -> ``copilot``), else
    *canonical*. ``normalize_provider`` keys an overlay by its models.dev id for catalog lookups, while
    config, auth and the picker rows know the provider by its profile id (#157658)."""
    key = canonical.strip().lower()
    prof = None if _is_static_canonical(key) else _overlay_profile(key)
    return prof.name if prof is not None else canonical


def _get_overlay(canonical: str) -> tuple[Optional[HermesOverlay], str]:
    """``(overlay, label)`` for a canonical id: the static table, else a profile's ``provider_overlay``,
    labelled with the profile's ``display_name`` also when keyed by its models.dev id: without a
    models.dev catalog (offline, blocked) that label is the one picker rows and headings show."""
    if canonical in HERMES_OVERLAYS:
        return HERMES_OVERLAYS[canonical], _LABEL_OVERRIDES.get(canonical, canonical)
    prof = _overlay_profile(canonical)
    if prof is None or _profile_overlay_key(prof) != canonical:
        return None, canonical
    return HermesOverlay(**prof.provider_overlay), _LABEL_OVERRIDES.get(canonical, prof.display_name or canonical)


def is_actual_route(provider: str = "", base_url: str = "") -> bool:
    """Identify Actual by provider/alias or its hosted endpoint, including custom routes."""
    return (
        normalize_provider(provider or "") == "actual"
        or base_url_hostname(base_url) == "api.actual.inc"
    )


def _models_dev_info(canonical: str, allow_network: bool = True):
    """models.dev entry or None. Single-arg call on the default path: test sites monkeypatch
    ``get_provider_info`` with single-arg lambdas."""
    try:
        from agent.models_dev import get_provider_info as _mdev_provider
        return _mdev_provider(canonical) if allow_network else _mdev_provider(canonical, allow_network=False)
    except Exception:
        return None


def _overlay_pdef(canonical, ov: HermesOverlay, name, env_vars, base_url, doc, source) -> ProviderDef:
    return ProviderDef(id=canonical, name=name, transport=ov.transport, api_key_env_vars=env_vars, base_url=base_url,
                       base_url_env_var=ov.base_url_env_var, is_aggregator=ov.is_aggregator, auth_type=ov.auth_type, doc=doc,
                       source=source)


def _plugin_alias_owner(canonical: str) -> str:
    """The plugin profile's id when *canonical* is only one of its ``aliases``, else *canonical*.

    A plugin alias that is also a models.dev provider id (``meta`` -> ``meta-ai``, ``azure`` ->
    ``azure-foundry``) otherwise resolved to the bare models.dev entry whenever the catalog
    loaded and to the plugin when it did not, so ``--provider meta`` persisted a different
    provider depending on the network. ``hermes_cli.auth.resolve_provider`` already answers the
    plugin id. Built-in ids and overlay profiles keep what ``normalize_provider`` gave them.
    The owner comes from the registry's own lookup, so the bound home's plugin claiming the alias
    wins over a bundled one, exactly as ``get_provider_profile`` would pick it."""
    if not canonical or _is_static_canonical(canonical):
        return canonical
    from providers import get_provider_profile, list_providers
    profiles = list_providers()
    if any(prof.name == canonical for prof in profiles) or not any(
            canonical in prof.aliases for prof in profiles):
        return canonical
    owner = get_provider_profile(canonical)
    if owner is None or canonical not in owner.aliases or owner.provider_overlay:
        return canonical
    return owner.name


def provider_identity(name: str) -> str:
    """The provider id *name* resolves to, as :func:`get_provider` looks it up: static aliases, overlay
    profiles and plugin-declared aliases (``or`` -> ``openrouter``). ``custom:<name>`` ids keep their own."""
    return _plugin_alias_owner(normalize_provider(name))


def get_provider(name: str, *, allow_network: bool = True) -> Optional[ProviderDef]:
    """Look up a built-in provider by id or alias: models.dev catalog merged with the Hermes overlay;
    Hermes-only overlay (nous, openai-codex, …); plugin provider profiles with a concrete endpoint."""
    canonical = provider_identity(name)
    from hermes_cli.left_core_migration import provider_left_core
    if provider_left_core(canonical):  # its plugin is not loaded: models.dev must not stand in for it
        return None
    mdev_info = _models_dev_info(canonical, allow_network)
    overlay, overlay_label = _get_overlay(canonical)
    if mdev_info is not None:
        ov = overlay or HermesOverlay()
        env_vars = list(mdev_info.env)
        # A plugin profile's own credential/endpoint vars stay valid when models.dev lists the same
        # id under different names (it keys meta-ai as META_MODEL_API_KEY; the profile reads
        # META_API_KEY): the catalog entry adds names, it never retires Hermes's.
        profile = _plugin_profile_pdef(canonical)
        if profile is not None and profile.id == canonical:
            env_vars += [ev for ev in profile.api_key_env_vars if ev not in env_vars]
            if not ov.base_url_env_var:
                ov = replace(ov, base_url_env_var=profile.base_url_env_var)
        for ev in ov.extra_env_vars:
            if ev not in env_vars:
                env_vars.append(ev)
        return _overlay_pdef(canonical, ov, mdev_info.name, tuple(env_vars), ov.base_url_override or mdev_info.api,
                             mdev_info.doc, "models.dev")
    if overlay is not None:
        return _overlay_pdef(canonical, overlay, overlay_label, overlay.extra_env_vars,
                             overlay.base_url_override, "", "hermes")
    # Plugin-registered profiles (plugins/model-providers/<name>/) absent from models.dev and
    # HERMES_OVERLAYS would otherwise be "Unknown provider" in /model, --provider and model-switch
    # even though the picker lists them. Only profiles with a literal or env-configured endpoint
    # resolve at this rung: placeholder profiles like ``custom`` (aliases ollama/local/vllm) ship
    # an empty base_url and are completed by config.yaml custom_providers — resolving them would
    # preempt resolve_provider_full's custom step and collapse keyed ``custom:<name>`` ids to bare
    # custom. Profiles whose endpoint is minted at runtime resolve at the END of
    # resolve_provider_full, after every user-configured rung.
    pdef = _plugin_profile_pdef(canonical)
    if pdef is None or not (pdef.base_url or (pdef.auth_type == "api_key" and pdef.api_key_env_vars and pdef.base_url_env_var)):
        return None
    return pdef


def _plugin_profile_pdef(name: str) -> Optional[ProviderDef]:
    """The registered ``ProviderProfile`` for *name* (or one of its aliases) as a ProviderDef; the
    id is the profile's canonical name so an alias switch persists and resolves credentials under
    the same identity as the profile itself. URL-shaped env vars are the endpoint, not the key."""
    try:
        from providers import get_provider_profile as _profile
        prof = _profile(name)
    except Exception:
        return None
    if prof is None:
        return None
    env_vars = tuple(prof.env_vars or ())
    url_vars = tuple(v for v in env_vars if v.endswith(("_BASE_URL", "_URL")))
    key_vars = tuple(v for v in env_vars if v not in url_vars)
    api_mode_to_transport = {v: k for k, v in TRANSPORT_TO_API_MODE.items()}
    # A mode outside the reverse table is a plugin-registered dialect: keep its name so
    # ``determine_api_mode`` can check the transport registry instead of degrading it.
    mode = (prof.api_mode or "").strip()
    return ProviderDef(id=prof.name, name=prof.display_name or prof.name or name,
                       transport=api_mode_to_transport.get(mode, mode or "openai_chat"),
                       api_key_env_vars=key_vars, base_url=(prof.base_url or "").strip(),
                       base_url_env_var=next(iter(url_vars), ""),
                       auth_type=prof.auth_type or "api_key", source="plugin-profile")


def get_label(provider_id: str) -> str:
    """Human-readable display name: label override, else models.dev name, else the id."""
    canonical = normalize_provider(provider_id)
    if canonical in _LABEL_OVERRIDES:
        return _LABEL_OVERRIDES[canonical]
    pdef = get_provider(canonical)
    return pdef.name if pdef else canonical


def is_aggregator(provider: str) -> bool:
    """Return True when the provider is a multi-model aggregator."""
    provider_norm = normalize_provider(provider or "")
    if provider_norm.startswith("custom:"):
        return True
    pdef = get_provider(provider_norm)
    return pdef.is_aggregator if pdef else False


# Flat-namespace resellers (opencode-go, opencode-zen) are flagged ``is_aggregator=True`` because
# their live ``/v1/models`` returns bare model IDs ("deepseek-v4-flash") rather than
# ``vendor/model`` routing slugs — model_switch searches their flat catalog on that flag. But they
# are NOT routing aggregators: every listed model is first-party under their own subscription, so
# picker dedup (build_models_payload) must not strip a reseller's "minimax-m3" just because a
# user's custom proxy serves a same-named model. Normalized ids: "opencode-zen" -> "opencode".
_FLAT_NAMESPACE_RESELLERS: frozenset[str] = frozenset({"opencode-go", "opencode"})


def is_routing_aggregator(provider: str) -> bool:
    """True only for TRUE routing aggregators (OpenRouter, named ``custom:*`` proxies) — excludes
    flat-namespace resellers whose catalog is first-party. Use for "would selecting this model
    silently re-route away from the intended provider?" (picker dedup)."""
    provider_norm = normalize_provider(provider or "")
    if provider_norm in _FLAT_NAMESPACE_RESELLERS:
        return False
    return is_aggregator(provider_norm)


def is_official_openai_host(base_url: str) -> bool:
    """True when *base_url* points at OpenAI's official API host family. Hostname-parsed matching
    only — never substring — so lookalike hosts (``api.openai.com.attacker.test``) and path-segment
    spoofs (``proxy.test/api.openai.com/v1``) are rejected; a genuine ``*.api.openai.com``
    subdomain requires control of openai.com DNS.

    A genuine ``*.api.openai.com`` subdomain requires control of openai.com DNS, so the dot-suffix match
    does not reopen the #32243 spoofing hole. Delegates to ``utils.base_url_host_matches``, which owns the
    exact-or-dot-suffix hostname contract (userinfo/port stripped, lowercased, trailing dot removed) — one
    implementation, not two.
    """
    return base_url_host_matches(base_url, "api.openai.com")


# Exact hostnames that are Responses-API-native: api.meta.ai only achieves prompt-cache hits on
# Responses with prompt_cache_retention (chat/completions stays cache-cold); api.router.com (Ramp
# Router) keeps reasoning validation/summaries and prompt caching on /v1/responses and serves
# /v1/chat/completions as a minimal shim.
_RESPONSES_NATIVE_HOSTS: frozenset[str] = frozenset({"api.meta.ai", "api.router.com"})


def host_mandated_api_mode(base_url: str = "") -> Optional[str]:
    """Return the wire protocol a specific endpoint *requires*, or None. Some hosts accept exactly
    one API mode (api.openai.com 400s chat/completions for reasoning models with tools); these are
    *mandatory*: a session carrying a stale api_mode (a /model switch that kept the previous
    provider's ``chat_completions``) must be overridden, not merely filled in when empty.
    Exact-hostname matching only — never substring — so lookalike hosts and path-segment spoofs are
    not treated as the real endpoint."""
    if not base_url:
        return None
    url_lower = base_url.rstrip("/").lower()
    hostname = base_url_hostname(base_url)
    if hostname == "api.actual.inc":
        return "chat_completions"
    # Exact-hostname matching only — never bare substring — so lookalike hosts
    # (api.openai.com.attacker.test) and path-segment spoofs (proxy.test/api.openai.com/v1) are NOT treated
    # as the real endpoint. (#32243)
    if hostname == "api.kimi.com" and "/coding" in url_lower:
        return "anthropic_messages"
    if hostname == "api.anthropic.com" or url_lower.endswith("/anthropic"):
        return "anthropic_messages"
    # Official OpenAI host family (canonical + us./eu. data-residency hosts) mandates Responses;
    # the shared predicate keeps this in lockstep with catalog filtering and listing authority.
    if is_official_openai_host(base_url) or hostname in _RESPONSES_NATIVE_HOSTS:
        # Ramp Router (api.router.com) is Responses-native: reasoning-effort validation, reasoning
        # summaries, and prompt caching live on /v1/responses, and /v1/chat/completions is only a minimal
        # compatibility shim (docs.router.com/api/endpoint). Exact-hostname match per #32243.
        return "codex_responses"
    if hostname.startswith("bedrock-runtime.") and base_url_host_matches(base_url, "amazonaws.com"):
        return "bedrock_converse"
    return None


def nous_api_mode(model: str = "") -> str:
    """Wire protocol for a Nous Portal model. Portal serves its ``anthropic/*`` catalog on a native
    Messages route alongside OpenAI-compatible chat/completions for everything else.

    ``anthropic/*`` rides chat/completions by default for now (``nous.anthropic_wire``). Measured
    2026-09-06, 20 concurrent sessions x 6 tool calls on Fable 5.1, same account and hour: the
    native route re-wrote the previous turn on 14-20% of consecutive calls (4 runs; the cache read
    stopped at the prior breakpoint with byte-identical prefixes), chat/completions 0 of 320 pairs.
    That is 15-20% of a fan-out's cache-write bill. The cause is inside the portal's native route
    (NousResearch/api#227 carries the diagnostics); flip the default back to ``native`` when it is
    fixed. Cost of ``chat``: prior-turn thinking travels as OpenAI-style reasoning fields instead of
    signed native blocks, and cache_control scopes are translated by the portal's adapter.
    Empty/unknown model defaults to ``chat_completions`` (the historical Nous transport)."""
    if str(model or "").strip().lower().startswith("anthropic/"):
        # ``auto`` starts on chat too: it is safe on every upstream, and ``agent/nous_wire.py``
        # promotes the session to native from the first response when the upstream allows it.
        return "anthropic_messages" if _nous_anthropic_wire() == "native" else "chat_completions"
    return "chat_completions"


def _nous_anthropic_wire() -> str:
    """``nous.anthropic_wire``: ``"chat"`` (default), ``"native"``, or ``"auto"`` (chat, then per-session
    promotion decided from the first response; see ``agent/nous_wire.py``). Anything else reads as ``chat``."""
    try:
        from hermes_cli.config import load_config_readonly
        value = str(((load_config_readonly().get("nous") or {}).get("anthropic_wire")) or "chat").strip().lower()
    except Exception:
        return "chat"
    return value if value in ("native", "auto") else "chat"


def determine_api_mode(provider: str, base_url: str = "", model: str = "") -> str:
    """API mode (wire protocol) for a provider/endpoint: host-mandated mode, then Nous dual-wire
    (model-derived — the overlay alone says openai_chat and would pin Claude on the wrong wire),
    then the known provider's transport, then bedrock, else ``chat_completions``."""
    if is_actual_route(provider, base_url):
        return "chat_completions"
    mandated = host_mandated_api_mode(base_url)
    if mandated is not None:
        return mandated
    if (provider or "").strip().lower() in {"nous", "nous-portal", "nousresearch"}:
        return nous_api_mode(model)
    pdef = get_provider(provider)
    if pdef is not None:
        if pdef.transport in TRANSPORT_TO_API_MODE:
            return TRANSPORT_TO_API_MODE[pdef.transport]
        # A plugin profile's transport IS its api_mode when a plugin registered that dialect.
        from agent.transports import registered_api_modes
        return pdef.transport if pdef.transport in registered_api_modes() else "chat_completions"
    if provider == "bedrock":
        return "bedrock_converse"
    return "chat_completions"


# -- Provider from user config ------------------------------------------------

def _user_pdef(pid: str, name: str, base_url: str, key_env: str, transport: str = "openai_chat") -> ProviderDef:
    """``source="user-config"`` ProviderDef shared by ``providers:`` and ``custom_providers:`` entries."""
    return ProviderDef(id=pid, name=name, transport=transport, api_key_env_vars=(key_env,) if key_env else (),
                       base_url=base_url, is_aggregator=False, auth_type="api_key", source="user-config")


def resolve_user_provider(name: str, user_config: dict[str, Any]) -> Optional[ProviderDef]:
    """Resolve a provider from the user's config.yaml ``providers:`` section.

    A ``providers.<name>`` block that carries no endpoint (``api``/``url``/``base_url``) is not a
    custom-endpoint definition — it is tuning for a BUILT-IN provider of the same name (e.g.
    ``providers.bedrock: {stale_timeout_seconds: 600}``, the documented path in
    ``agent/turn_recovery.py`` / ``thinking_timeout_guidance.py``). Resolving it here would shadow
    the built-in's real transport/base_url/auth_type with an empty ``openai_chat``/``api_key``
    stub, routing e.g. AWS Bedrock through the generic custom-endpoint ``/models`` probe (#110402).
    """
    if not isinstance(user_config, dict) or not user_config:
        return None
    # Callers lowercase the requested name; the config key keeps the user's case (``Axonhub``).
    # The pdef id is the config key so later ``user_config[target_provider]`` reads still hit.
    if name not in user_config:
        wanted = str(name or "").strip().lower()
        name = next((k for k in user_config if isinstance(k, str) and k.strip().lower() == wanted), name)
    entry = user_config.get(name)
    if not isinstance(entry, dict):
        return None
    base_url = entry.get("api", "") or entry.get("url", "") or entry.get("base_url", "") or ""
    if not base_url:
        return None
    return _user_pdef(name, entry.get("name", "") or name, base_url,
                      entry.get("key_env") or entry.get("api_key_env") or "",
                      entry.get("transport", "openai_chat") or "openai_chat")


def custom_provider_display_prefix(name: str) -> str:
    """Text before the per-model separator Hermes uses for grouped endpoints."""
    return next((name.split(sep)[0].strip() for sep in ("—", " - ") if sep in name), name)


def custom_provider_slug(display_name: str, provider_key: str = "") -> str:
    """Stable ``custom:`` identity for a configured provider: keyed ``providers:`` entries use their
    config key (survives display-name changes); legacy ``custom_providers:`` entries have no key,
    so their normalized display name is the identity."""
    identity = str(provider_key or "").strip() or str(display_name or "").strip()
    normalized = identity.lower().replace(" ", "-")
    return normalized if normalized.startswith("custom:") else f"custom:{normalized}"


def custom_provider_aliases(display_name: str, provider_key: str = "") -> frozenset[str]:
    """Return every current and legacy identity accepted for one endpoint."""
    aliases: set[str] = set()
    for value in (display_name, provider_key):
        raw = str(value or "").strip().lower()
        if not raw:
            continue
        normalized = raw.replace(" ", "-")
        aliases.update({raw, normalized, custom_provider_slug(normalized)})
        if normalized.startswith("custom:"):
            suffix = normalized.split(":", 1)[1]
            if suffix:
                aliases.update({suffix, f"custom:{normalized}"})
    return frozenset(aliases)


def custom_provider_credentials(entry: dict, *key_env_keys: str) -> tuple[Any, str, str]:
    """Unminted credential, env fallback, and stable grouping identity."""
    key_env = str(next((entry.get(k) for k in key_env_keys if entry.get(k)), "")).strip()
    source = build_command_token_provider(entry.get("key_cmd", ""), entry.get("name") or "custom")
    if source is not None:
        return source, key_env, source.cache_identity
    inline_api_key = str(entry.get("api_key", "") or "").strip()
    return inline_api_key, key_env, inline_api_key or (f"env:{key_env}" if key_env else "")


def custom_provider_groups(custom_providers: list[dict[str, Any]]) -> list[dict]:
    """Group picker rows and assign their slugs without probing or minting credentials."""
    groups: dict[tuple, dict] = {}
    for entry in custom_providers:
        if not isinstance(entry, dict):
            continue
        name = coerce_provider_id(entry.get("name"))
        url = str(entry.get("base_url") or entry.get("url") or entry.get("api") or "").strip()
        api_url = url.rstrip("/")
        if not name or not api_url:
            continue
        key = str(entry.get("provider_key") or "").strip()
        prefix = custom_provider_display_prefix(name) or name
        api_key, key_env, identity = custom_provider_credentials(entry, "key_env")
        mode = str(entry.get("api_mode") or entry.get("transport") or "").strip().lower() or None
        headers = normalize_extra_headers(entry.get("extra_headers"))
        group_key = (api_url, identity, mode, tuple(sorted(headers.items())), prefix.lower())
        provider = _user_pdef(custom_provider_slug(name, key), name, url, key_env)
        group = groups.setdefault(group_key, {
            "name": prefix, "slug": custom_provider_slug(prefix, key), "provider": provider,
            "api_url": api_url, "api_key": api_key, "key_env": key_env, "credential_identity": identity,
            "api_mode": mode, "extra_headers": headers, "aliases": set(), "entries": []})
        group["entries"].append(entry)
        group["aliases"].update(custom_provider_aliases(name, key))
        if provider.id < group["provider"].id:
            group["provider"] = provider
            group["slug"] = custom_provider_slug(prefix, key)

    # Reserve exact names (including literal numeric suffixes) before allocating display aliases.
    # Assign by canonical identity so reordering config cannot redirect an existing pick.
    reserved = {alias for group in groups.values() for alias in group["aliases"]}
    used: set[str] = set()
    for group in sorted(groups.values(), key=lambda g: g["provider"].id):
        base = slug = group["slug"]
        n = 2
        while slug in used or (slug in reserved and slug not in group["aliases"]):
            slug = f"{base}-{n}"
            n += 1
        group["slug"] = slug
        used.add(slug)
    return list(groups.values())


def resolve_custom_provider(name: str, custom_providers: Optional[list[dict[str, Any]]]) -> Optional[ProviderDef]:
    """Resolve a provider from the user's config.yaml ``custom_providers`` list. A stored bare
    ``"custom"`` (corrupt state from a prior model-switch bug) falls back to the first valid entry
    so existing configs self-heal."""
    requested = (name or "").strip().lower()
    if not requested or not custom_providers or not isinstance(custom_providers, list):
        return None
    first_valid: Optional[ProviderDef] = None
    # If the stored provider is the bare string "custom" (corrupt state from a prior model-switch bug), fall
    # back to the first custom provider entry so existing configs self-heal. (GH #17478)
    for entry in custom_providers:
        if not isinstance(entry, dict):
            continue
        display_name = (entry.get("name") or "").strip()
        api_url = (entry.get("base_url", "") or entry.get("url", "") or entry.get("api", "") or "").strip()
        if not display_name or not api_url:
            continue
        provider_key = (entry.get("provider_key") or "").strip()
        pdef = _user_pdef(custom_provider_slug(display_name, provider_key), display_name, api_url,
                          (entry.get("key_env") or "").strip())
        if first_valid is None:
            first_valid = pdef
        if requested in custom_provider_aliases(display_name, provider_key):
            return pdef
    if requested == "custom" and first_valid:
        return first_valid
    if requested.startswith("custom:"):
        for group in custom_provider_groups(custom_providers):
            if group["slug"] == requested:
                return group["provider"]
    return None


def _lossy_alias_registry_pdef(raw: str, canonical: str) -> Optional[ProviderDef]:
    """Exact Hermes registry ids win over LOSSY alias collapsing (kimi-coding-cn must stay distinct
    from kimi-coding instead of collapsing through the shared models.dev alias "kimi-for-coding").
    A collapse is lossy only when MULTIPLE registry providers normalize to the same canonical name;
    single-entry rewrites (a Hermes id -> its models.dev id) are correct routing and keep resolving
    through the built-in chain so overlay transports apply."""
    try:
        from hermes_cli.auth import PROVIDER_REGISTRY as _AUTH_PROVIDER_REGISTRY
        _pcfg = _AUTH_PROVIDER_REGISTRY.get(raw)
        if _pcfg is None:
            return None
        overlays = _overlay_profiles()
        _rows = [_row for _rid, _row in _AUTH_PROVIDER_REGISTRY.items() if normalize_provider(_rid, overlays) == canonical]
        # A profile-declared overlay routes its own mirrored alias keys through the built-in chain.
        if all(_row is _pcfg for _row in _rows) and _overlay_profile(canonical, overlays) is not None:
            return None
        if len(_rows) > 1:
            return ProviderDef(id=_pcfg.id, name=_pcfg.name, transport="openai_chat",
                               api_key_env_vars=tuple(_pcfg.api_key_env_vars or ()), base_url=_pcfg.inference_base_url or "",
                               source="hermes-auth-registry")
    except Exception:
        pass
    return None


# The local llama.cpp runtime's provider id + aliases: ONE definition, shared by the resolver rung
# below and the picker's Local row (``hermes_cli/inventory.py``) — the two drifting apart is what
# made the row's own id unresolvable.
LLAMACPP_PROVIDER_ID = "llamacpp"
LLAMACPP_ALIASES: tuple[str, ...] = (LLAMACPP_PROVIDER_ID, "llama.cpp", "llama-cpp")


def _has_staged_local_models() -> bool:
    """True when GGUFs are staged under the Hermes home's ``models/`` — the model the picker's Local
    row offers, which the runtime seam serves by booting/attaching a server on selection."""
    try:
        from hermes_cli.local_runtime.bootstrap import staged_model_ids
        return bool(staged_model_ids())
    except Exception:
        return False


def _llamacpp_pdef() -> Optional[ProviderDef]:
    """The llamacpp aliases are a real provider whenever the managed server (or a detected external
    one) resolves — reachability is the credential — OR a model is staged for the runtime to serve.
    The picker's Local row is built from staged GGUFs and is deliberately offline-first (selection
    starts the server through the runtime seam), so requiring a live endpoint before admitting the id
    made that row offer a provider the resolver rejected ("Unknown provider 'llamacpp'"). Without
    this rung model-switch rejected the very provider the Local Models 'Use' flow writes to config."""
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.local_runtime.endpoint import resolve_llamacpp_endpoint
        endpoint = resolve_llamacpp_endpoint(config=load_config_readonly(), wait_for_boot_s=0)
    except Exception:
        endpoint = None
    if not endpoint and not _has_staged_local_models():
        return None
    return ProviderDef(id=LLAMACPP_PROVIDER_ID, name="Local", transport="openai_chat", api_key_env_vars=(),
                       base_url=(endpoint or {}).get("base_url", ""), source="local-runtime")


def on_managed_local_route(requested: Any, base_url: Any) -> bool:
    """A route asked for by the local alias, on this machine (an explicit ``--base-url`` elsewhere is its own route)."""
    from agent.proxy_bypass import is_loopback_host
    from utils import base_url_hostname
    return (isinstance(requested, str) and requested.strip().lower() in LLAMACPP_ALIASES
            and is_loopback_host(base_url_hostname(str(base_url or ""))))


def moves_to_managed_local(current: str, target: str, user_providers: Optional[dict[str, Any]] = None,
                           custom_providers: Optional[list[dict[str, Any]]] = None) -> bool:
    """Whether a switch leaves another route for the local server Hermes runs (not an entry the user gave that name)."""
    def managed(name: str) -> bool:
        raw = name.strip().lower()
        return (raw in LLAMACPP_ALIASES and resolve_custom_provider(name, custom_providers) is None
                and (not user_providers or resolve_user_provider(raw, user_providers) is None))
    return managed(target) and not managed(current)


def pick_moves_to_local(model: str, provider: str, current: str, config: dict[str, Any]) -> bool:
    """``moves_to_managed_local`` for a pick as it was made, before (or without) resolving it: a direct alias
    (its name or its model id, matched as the switch does) stands for its own provider, ``reset`` for the configured one."""
    from hermes_cli.config import get_compatible_custom_providers
    from hermes_cli.model_switch import MODEL_SWITCH_RESET_TOKEN, _load_direct_aliases, match_direct_alias
    providers, custom_providers = config.get("providers"), get_compatible_custom_providers(config)
    name = model.strip().lower()
    if name == MODEL_SWITCH_RESET_TOKEN:
        block = config.get("model")
        provider = str(block.get("provider") or "") if isinstance(block, dict) else ""
    elif not provider:
        match = match_direct_alias(name, current, _load_direct_aliases(config), providers, custom_providers)
        provider = match[1].provider if match and not match[1].base_url else ""
    return moves_to_managed_local(current, provider, providers, custom_providers)


def managed_local_identity(provider: str, base_url: str, requested: Any = None) -> str:
    """*provider*, or the name a bare ``custom`` route really runs on when the alias table folded it away:
    ``llamacpp`` for the managed local server, ``custom:<name>`` for the user's own entry called ``llama-cpp``,
    ``ollama``, ``vllm``... Read by name, ``custom`` is the ``providers.custom`` entry, so a model typed in the
    chat went to that endpoint. *requested* is the chat's own record of the provider it runs on: it still answers
    once the managed server stopped or came back on another port, or the entry it names got a new address."""
    if (provider or "").strip().lower() != "custom" or not base_url:
        return provider
    from hermes_cli.runtime_provider_custom import _endpoint_identity, _get_named_custom_provider, named_entry_serving
    name = requested.strip().lower() if isinstance(requested, str) else ""
    if name.startswith("custom:") and normalize_provider(name[7:]) == "custom" and _get_named_custom_provider(
            name, resolve_credentials=False):
        return name
    if name not in ("", "custom") and normalize_provider(name) == "custom":
        entry = named_entry_serving(name, base_url)
        if entry is not None:
            return custom_provider_slug(entry["name"], entry.get("provider_key", ""))
    if on_managed_local_route(requested, base_url):
        return LLAMACPP_PROVIDER_ID
    return LLAMACPP_PROVIDER_ID if _endpoint_identity(base_url) == LLAMACPP_PROVIDER_ID else provider


def resolve_provider_full(name: str, user_providers: Optional[dict[str, Any]] = None,
                          custom_providers: Optional[list[dict[str, Any]]] = None) -> Optional[ProviderDef]:
    """Full resolution chain: user ``providers.<raw name>`` -> llamacpp aliases (a ``custom_providers``
    entry of that name, else the managed server, and nothing after) -> lossy-alias registry id ->
    built-in (models.dev + overlays) -> user providers (canonical, then raw) -> ``custom_providers`` ->
    models.dev directly. User-defined ``providers.<name>`` is tried FIRST on the raw (pre-alias) name:
    a configured ``providers.openai`` pointing at api.openai.com must not be hijacked by the legacy
    "openai" -> "openrouter" alias."""
    canonical = normalize_provider(name)
    raw = name.strip().lower()
    if user_providers:
        user_pdef = resolve_user_provider(raw, user_providers)
        if user_pdef is not None:
            return user_pdef
    if raw in LLAMACPP_ALIASES:
        # The alias table folds these into "custom" for legacy configs. They mean the local server Hermes runs, or
        # an entry the user gave that very name: never ``providers.custom``, which would receive the chat (#173185).
        return resolve_custom_provider(name, custom_providers) or _llamacpp_pdef()
    if canonical != raw:
        pdef = _lossy_alias_registry_pdef(raw, canonical)
        if pdef is not None:
            return pdef
    pdef = get_provider(canonical)
    if pdef is not None:
        if pdef.source == "plugin-profile" and user_providers:
            user_pdef = resolve_user_provider(pdef.id, user_providers)
            if user_pdef is not None:
                return user_pdef
        return pdef
    if user_providers:
        for candidate in (canonical, raw):
            user_pdef = resolve_user_provider(candidate, user_providers)
            if user_pdef is not None:
                return user_pdef
    custom_pdef = resolve_custom_provider(name, custom_providers)
    if custom_pdef is not None:
        return custom_pdef
    try:
        mdev_info = _models_dev_info(canonical)
        if mdev_info is not None:
            return ProviderDef(id=canonical, name=mdev_info.name, transport="openai_chat", api_key_env_vars=mdev_info.env,
                               base_url=mdev_info.api, source="models.dev")
    except Exception:
        pass
    # Plugin profiles whose endpoint is minted at runtime (empty base_url, e.g. a token exchange
    # that also returns the host) are still real providers: /model --provider, the model picker
    # and `hermes model` must not reject them as unknown. Last rung, so every user-configured
    # entry above wins; the bare ``custom`` placeholder is excluded because model-switch completes
    # it from the current endpoint (see get_provider).
    pdef = _plugin_profile_pdef(canonical)
    return pdef if pdef is not None and pdef.id != "custom" else None
