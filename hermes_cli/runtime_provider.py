"""Shared runtime provider resolution for CLI, gateway, cron, and helpers: the resolution ORDER
(:func:`resolve_runtime_provider`), api_mode / base_url helpers and the pool / OAuth / explicit paths.
Custom-provider lookup lives in :mod:`hermes_cli.runtime_provider_custom`; Azure Foundry,
OpenRouter/bare-custom, Bedrock and external-process builders in
:mod:`hermes_cli.runtime_provider_backends` — both re-exported here so
``hermes_cli.runtime_provider.<name>`` imports and test patches keep working."""

from __future__ import annotations

import copy
import functools
import json
import logging
import re
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

from hermes_cli import auth as auth_mod
from agent.credential_pool import (  # custom_provider_pool_key_candidates is read via origin by runtime_provider_custom
    AUTH_TYPE_OAUTH, CredentialPool, PooledCredential, _is_manual_source, credential_pool_matches_provider,
    custom_provider_pool_key_candidates, load_pool,
)
from agent.secret_scope import get_secret_str
from hermes_cli.runtime_readiness import runtime_has_credentials
from hermes_cli.auth import (  # resolve_external_process_provider_credentials is read via origin by runtime_provider_backends
    ACTUAL_LOCAL_NOAUTH_PLACEHOLDER, AuthError, DEFAULT_CODEX_BASE_URL, MODEL_RATE_LIMITED_CODE, DEFAULT_QWEN_BASE_URL, DEFAULT_XAI_OAUTH_BASE_URL,
    PROVIDER_REGISTRY, _agent_key_is_usable, _nous_inference_env_override, _qwen_base_url, format_auth_error, resolve_provider,
    resolve_nous_runtime_credentials, resolve_codex_runtime_credentials, resolve_xai_oauth_runtime_credentials,
    resolve_qwen_runtime_credentials, resolve_api_key_provider_credentials,
    resolve_external_process_provider_credentials,
    has_usable_secret, is_actual_local_base_url, looks_like_openrouter_key, normalize_actual_base_url,
)
from hermes_cli.auth_declared_providers import provider_env_base_url
from hermes_cli import config as _config_mod
from hermes_cli import models as _models  # attribute access keeps ``hermes_cli.models.<name>`` patches effective
from hermes_constants import OPENROUTER_BASE_URL, get_hermes_home
from providers import list_providers
from hermes_cli.nous_auth.stored_url import usable_inference_url
from hermes_cli.providers import determine_api_mode, get_provider, is_actual_route, is_official_openai_host, nous_api_mode
from hermes_cli.route_identity import provider_owns_route
from utils import base_url_host_matches, base_url_hostname, base_url_path, env_int, same_base_url_origin


# A frozen session route's config (``frozen_runtime_config``); None = the live profile config.
_FROZEN_RUNTIME_CONFIG: ContextVar[Optional[dict[str, Any]]] = ContextVar("_FROZEN_RUNTIME_CONFIG", default=None)


@contextmanager
def frozen_runtime_config(config: dict[str, Any]):
    """Resolve against a session's frozen config instead of the live config.yaml.

    Every rung reads its endpoint through ``load_config``/``_get_model_config``, so a frozen route's
    credential stays paired with the endpoint it was frozen with after a live ``model.base_url``
    edit (R2-M2). The auth store (credential pool) is not config and still refreshes/rotates.
    """
    merged = _config_mod._deep_merge(copy.deepcopy(_config_mod.DEFAULT_CONFIG), config)
    token = _FROZEN_RUNTIME_CONFIG.set(merged)
    try:
        yield
    finally:
        _FROZEN_RUNTIME_CONFIG.reset(token)


_DEFER_TOKEN_MINT: ContextVar[bool] = ContextVar("_DEFER_TOKEN_MINT", default=False)


@contextmanager
def deferred_token_mint():
    """Resolve the route without exchanging short-lived OAuth tokens up front (Vertex today): the
    resolved ``api_key`` is a callable that mints on first use. For the gateway-backed classic
    CLI, whose gateway session mints its own token for every turn it runs."""
    token = _DEFER_TOKEN_MINT.set(True)
    try:
        yield
    finally:
        _DEFER_TOKEN_MINT.reset(token)


_STORED_LOGINS_ONLY: ContextVar[bool] = ContextVar("_STORED_LOGINS_ONLY", default=False)


@contextmanager
def stored_logins_only():
    """Answer "would a turn on this provider start now?" from the stored credentials alone: the pool is
    built and chosen from in memory (nothing is counted, rotated, renewed or saved), and a provider with no
    login ready to send raises where the ladder would renew, exchange or borrow one. No network. For the listed
    providers with a pool of their own, not for the user's named endpoints."""
    token = _STORED_LOGINS_ONLY.set(True)
    try:
        yield
    finally:
        _STORED_LOGINS_ONLY.reset(token)


# Late-bound delegates, deliberately NOT module-level from-imports: this module is often imported
# lazily, so its first import can happen while a test has ``hermes_cli.config.load_config`` patched
# — a from-import would bind the MagicMock permanently and poison every later caller.
def load_config():
    frozen = _FROZEN_RUNTIME_CONFIG.get()
    return _config_mod.copy_config(frozen) if frozen is not None else _config_mod.load_config()


def get_compatible_custom_providers(config=None):
    return _config_mod.get_compatible_custom_providers(config)


def normalize_extra_headers(value):
    return _config_mod.normalize_extra_headers(value)


def _loopback_hostname(host: str) -> bool:
    return (host or "").lower().rstrip(".") in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def _resolves_to_custom(name: str) -> bool:
    """True when a provider alias (ollama, vllm, llamacpp, …) resolves to ``custom``."""
    try:
        return auth_mod.resolve_provider(name) == "custom"
    except Exception:
        return False


def _config_base_url_trustworthy_for_bare_custom(cfg_base_url: str, cfg_provider: str) -> bool:
    """Whether ``model.base_url`` may back bare ``custom`` runtime resolution. The picker can select
    Custom while ``model.provider`` still names a previous provider, so non-loopback URLs are rejected
    unless the YAML provider is already ``custom`` or a local-server alias (ollama/vllm/llamacpp —
    else a legit LAN ollama endpoint falls through to OpenRouter): a stale OpenRouter/Z.ai base_url
    cannot hijack local sessions.

    See #14676.
    """
    cfg_provider_norm = (cfg_provider or "").strip().lower()
    bu = (cfg_base_url or "").strip()
    # A bare or ``auto`` provider is the caller currently resolving auto. Asking
    # ``resolve_provider`` whether it aliases custom re-enters that same path.
    return bool(bu) and (cfg_provider_norm == "custom" or (
        cfg_provider_norm not in {"", "auto"} and _resolves_to_custom(cfg_provider_norm)
    )
                         or (not base_url_host_matches(bu, "openrouter.ai") and _loopback_hostname(base_url_hostname(bu))))


# ── api_mode detection ─────────────────────────────────────────────────────────────────────

# Hosts that only speak one wire protocol. Mirrors host_mandated_api_mode in hermes_cli/providers.py
# so the runtime resolver stays in lockstep: api.meta.ai — prompt caching only on Responses;
# api.router.com — /v1/chat/completions is a minimal shim; api.anthropic.com — native Messages.
_HOST_MANDATED_API_MODES = {
    "api.x.ai": "codex_responses", "cli-chat-proxy.grok.com": "codex_responses", "api.meta.ai": "codex_responses",
    "api.actual.inc": "chat_completions", "api.router.com": "codex_responses", "api.anthropic.com": "anthropic_messages",
}

# codex_app_server is opt-in: hand the whole turn to a `codex app-server` subprocess (Codex's own
# tool runtime), gated on `model.openai_runtime == "codex_app_server"` AND provider in {openai, openai-codex}.
_VALID_API_MODES = {"chat_completions", "codex_responses", "anthropic_messages", "bedrock_converse", "codex_app_server"}


def _detect_api_mode_for_url(base_url: str) -> Optional[str]:
    """Auto-detect api_mode from the resolved base URL, or None. Exact-hostname matches reject
    lookalike subdomains (api.anthropic.com.attacker.test) and path-segment spoofing
    (proxy.test/api.anthropic.com/v1). Official OpenAI hosts (incl. us./eu. data-residency hosts)
    need Responses for GPT-5.x tool calls with reasoning.

    - Direct api.anthropic.com endpoints must use the native Messages API (``/v1/messages``). Anthropic also
    exposes an OpenAI-compat ``/chat/completions`` shim on the same host, but Pro/Max OAuth subscriptions
    are only billed against the native Messages route; hitting the shim accounts against a separate "extra
    usage" pool that is empty by default and surfaces as HTTP 400 "You're out of extra usage."  See issue
    #32243. - Third-party Anthropic-compatible gateways (MiniMax, Zhipu GLM, LiteLLM proxies, etc.)
    conventionally expose the native Anthropic protocol under a ``/anthropic`` suffix — treat those as
    ``anthropic_messages`` transport instead of the default ``chat_completions``. - Kimi Code's
    ``api.kimi.com/coding`` endpoint also speaks the Anthropic Messages protocol (the /coding route accepts
    Claude Code's native request shape).
    """
    normalized = (base_url or "").strip().lower().rstrip("/")
    hostname = base_url_hostname(base_url)
    mandated = _HOST_MANDATED_API_MODES.get(hostname) or ("codex_responses" if is_official_openai_host(base_url) else None)
    if mandated:
        return mandated
    path = base_url_path(normalized)
    if path.endswith(("/anthropic", "/anthropic/v1")) or (hostname == "api.kimi.com" and "/coding" in normalized):
        # Direct native Anthropic host: realign with providers.determine_api_mode, which already maps this
        # host to anthropic_messages. The exact-hostname match rejects lookalike subdomains
        # (api.anthropic.com.attacker.test) and path-segment spoofing (proxy.test/api.anthropic.com/v1).
        # (#32243)
        return "anthropic_messages"
    return None


def _parse_api_mode(raw: Any) -> Optional[str]:
    """Validate an api_mode from config (None if invalid). Legacy/alias spellings (``openai``,
    ``anthropic``, ``responses``, …) are canonicalized first so old configs keep their transport
    instead of silently falling through to hostname-based detection. A mode with a registered
    transport (a provider plugin's own dialect) is valid too."""
    normalized = _config_mod._canonical_api_mode(raw).lower() if isinstance(raw, str) else ""
    if not normalized:
        return None
    from agent.transports import registered_api_modes
    return normalized if normalized in _VALID_API_MODES or normalized in registered_api_modes() else None


def _fallback_api_mode(provider: str, base_url: str, model: str = "") -> str:
    """api_mode when no explicit/persisted mode applies: URL detection (host-mandated wire shapes)
    first, then the transport the provider overlay declares via ``providers.determine_api_mode``
    (``openai-api`` pointed at us.api.openai.com 400'd on every tool call without it), then
    ``chat_completions``. A declared ``anthropic_messages`` is kept only on the provider's own
    endpoint (#76836)."""
    if is_actual_route(provider, base_url):
        return "chat_completions"
    detected = _detect_api_mode_for_url(base_url)
    if detected:
        return detected
    declared = determine_api_mode(provider, base_url, model)
    if declared == "anthropic_messages" and not _on_declared_anthropic_endpoint(provider, base_url):
        # The declared Anthropic transport describes the provider's own endpoint. A base_url
        # override at a foreign host (OpenAI-compatible relay, LiteLLM, egress proxy) or at the
        # provider's OpenAI-compatible path (api.minimax.io/v1) speaks chat/completions; sending
        # Messages-shaped requests with x-api-key there is a 401 on every turn (#76836).
        return "chat_completions"
    return declared


def _on_declared_anthropic_endpoint(provider: str, base_url: str) -> bool:
    """True when ``base_url`` is the provider's own Anthropic-protocol endpoint: the catalog
    default's host (or a subdomain of it) and either the bare host — the provider's own host
    with no path still means the native endpoint (#53054) — or the default's path
    (``/anthropic`` for MiniMax, ``/plan/anthropic`` for Tencent) with or without a ``/v1``
    tail. With nothing to compare — no URL, an overlay-only provider whose models.dev default
    is not cached (offline), or a default with no path at all (``api.anthropic.com``: no sibling
    OpenAI-compatible path exists to tell an override's protocol from) — keep the declared
    transport: demoting the provider's own endpoint would be the worse failure."""
    pdef = get_provider(provider, allow_network=False)
    default = (pdef.base_url if pdef else "").strip()
    default_path = base_url_path(default).removesuffix("/v1")
    if not default_path or not (base_url or "").strip():
        return True
    if not base_url_host_matches(base_url, base_url_hostname(default)):
        return False
    path = base_url_path(base_url)
    return path == "" or path == default_path or path.startswith(default_path + "/")


def _resolve_plain_custom_api_mode(model_cfg: dict[str, Any], base_url: str) -> str:
    """api_mode for legacy/plain ``provider: custom`` endpoints — conservative by default: only
    direct OpenAI/xAI/Meta URLs imply Responses; named custom providers opt in via ``api_mode``."""
    if is_actual_route(base_url=base_url):
        return "chat_completions"
    configured_mode = _parse_api_mode(model_cfg.get("api_mode"))
    detected_mode = _detect_api_mode_for_url(base_url)
    if configured_mode == "codex_responses" and detected_mode != "codex_responses":
        logger.info("Ignoring persisted custom api_mode=codex_responses for non-OpenAI endpoint %s", base_url or "(unknown)")
        configured_mode = None
    return configured_mode or detected_mode or "chat_completions"


def _same_registered_provider(provider: str, configured_provider: str) -> bool:
    """Profile aliases share an auth registry ID; unrelated routes must stay distinct."""
    if provider == configured_provider:
        return True
    pconfig = PROVIDER_REGISTRY.get(provider)
    configured = PROVIDER_REGISTRY.get(configured_provider)
    return bool(pconfig and configured and pconfig.id == configured.id)


def _provider_supports_explicit_api_mode(provider: Optional[str], configured_provider: Optional[str] = None) -> bool:
    """Whether a persisted api_mode may be honored for ``provider`` — only when the config's
    provider matches (or none is recorded), so a stale mode never leaks across a switch."""
    p, c = (provider or "").strip().lower(), (configured_provider or "").strip().lower()
    return not c or (c == "custom" or c.startswith("custom:") if p == "custom" else _same_registered_provider(p, c))


def _configured_api_mode(provider: str, model_cfg: dict[str, Any]) -> Optional[str]:
    """Persisted ``model.api_mode`` when valid and recorded for this provider, else None."""
    configured_mode = _parse_api_mode(model_cfg.get("api_mode"))
    return configured_mode if configured_mode and _provider_supports_explicit_api_mode(provider, _cfg_provider(model_cfg)) else None


def _effective_model(model_cfg: dict[str, Any], target_model: Optional[str]) -> str:
    """The caller's target model (e.g. /model switch) beats the persisted default, else api_mode
    is computed from a stale default."""
    return target_model or model_cfg.get("default") or ""


def _per_model_profile(provider: str) -> Any:
    """The provider's profile when it routes ``api_mode`` per model (``ProviderProfile.api_mode_for_model``)."""
    from providers import get_provider_profile
    from providers.base import ProviderProfile

    profile = get_provider_profile(provider) if provider else None
    if profile is None or type(profile).api_mode_for_model is ProviderProfile.api_mode_for_model:
        return None
    return profile


def _profile_runtime_api_mode(provider: str, model_cfg: dict[str, Any], api_key: str, *,
                              target_model: Optional[str] = None) -> str:
    """api_mode for a provider that routes per model: its hard per-model wire wins over a stale persisted
    ``codex_responses`` (pure check, no network); otherwise the profile decides with the live key."""
    from agent.provider_route_hooks import model_api_mode
    profile = _per_model_profile(provider)
    configured_mode = _configured_api_mode(provider, model_cfg)
    # Use the model being resolved, not the persisted default: a Claude MoA slot inheriting
    # codex_responses from a GPT-5 default fails with "model ... does not support Responses API".
    model_name = str(_effective_model(model_cfg, target_model)).strip()
    if configured_mode:
        # A stale explicit ``codex_responses`` (written by setup for the model first picked, kept after a
        # switch to a chat-only model) must not override the provider's per-model requirement: the
        # Responses request silently succeeds but returns no reasoning content (#46527).
        if (configured_mode == "codex_responses" and model_name and profile is not None
                and model_api_mode(profile, model_name) == "chat_completions"):
            return "chat_completions"
        return configured_mode
    if profile is None:
        return "chat_completions"
    declared = profile.api_mode or "chat_completions"  # the hook's None means "keep the static api_mode"
    return (model_api_mode(profile, model_name, api_key=api_key) or declared) if model_name else declared


def _azure_inferred_api_mode(effective_model: str, api_mode: str) -> str:
    """Upgrade api_mode for GPT-5.x / codex / o1-o4 deployments on Azure Foundry (Azure 400s
    /chat/completions on these). Skipped when the user explicitly picked anthropic_messages."""
    if not effective_model or api_mode == "anthropic_messages":
        return api_mode
    try:
        return _models.azure_foundry_model_api_mode(effective_model) or api_mode
    except Exception:
        return api_mode


def _configured_or_fallback_api_mode(provider: str, model_cfg: dict[str, Any], base_url: str, effective_model: Any, *,
                                     opencode_by_model: bool) -> str:
    """Persisted ``model.api_mode`` when it belongs to this provider, else URL/transport fallback.
    OpenCode Zen/Go serve both anthropic_messages and chat_completions models, so (when
    ``opencode_by_model``) their mode is always re-derived from the effective model."""
    if provider == "actual":
        configured_mode = _configured_api_mode(provider, model_cfg)
        if configured_mode and configured_mode != "chat_completions":
            logger.info("Routing built-in Actual through chat_completions instead of persisted api_mode=%s", configured_mode)
        return "chat_completions"
    if opencode_by_model and _models.opencode_provider_family(provider) is not None:
        return _models.opencode_model_api_mode(provider, effective_model)
    return _configured_api_mode(provider, model_cfg) or _fallback_api_mode(provider, base_url, effective_model)


def _api_key_provider_api_mode(provider: str, model_cfg: dict[str, Any], api_key: str, base_url: str, effective_model: Any, *,
                               opencode_by_model: bool) -> str:
    """api_mode for a registry ``api_key`` provider (explicit and env/config paths)."""
    if _per_model_profile(provider) is not None:
        return _profile_runtime_api_mode(provider, model_cfg, api_key, target_model=effective_model)
    if provider == "xai":
        # Ramp Router: Responses-native host — /v1/chat/completions is only a minimal compatibility shim,
        # while reasoning and caching support live on /v1/responses (docs.router.com/api/endpoint). Mirrors
        # the host_mandated_api_mode clause in hermes_cli/providers.py so the runtime resolver stays in
        # lockstep. Exact hostname per #32243.
        return "codex_responses"
    return _configured_or_fallback_api_mode(provider, model_cfg, base_url, effective_model, opencode_by_model=opencode_by_model)


def _maybe_apply_codex_app_server_runtime(*, provider: str, api_mode: str, model_cfg: Optional[dict[str, Any]],
                                          requested_provider: str = "") -> str:
    """Opt-in rewrite to "codex_app_server" via ``model.openai_runtime``. Eligible: ``openai`` /
    ``openai-codex``, and a configured named custom provider (``providers.<name>``) whose id codex
    looks up in its own ``[model_providers.<name>]`` table (#75186). Anonymous ``custom`` has no
    stable id and stays ineligible. No-op when unset, "auto", or empty. Applied once, on the
    runtime ``resolve_runtime_provider`` picked — never inside an individual ladder rung."""
    if not model_cfg or str(model_cfg.get("openai_runtime") or "").strip().lower() != "codex_app_server":
        return api_mode
    if provider in {"openai", "openai-codex"} or requested_provider in {"openai", "openai-codex"} \
            or (provider == "custom" and codex_model_provider_id(requested_provider)):
        return "codex_app_server"
    return api_mode


# ── base_url / credential helpers ──────────────────────────────────────────────────────────

_ANTHROPIC_DEFAULT_BASE_URL = "https://api.anthropic.com"
_NO_ANTHROPIC_CREDENTIALS_MSG = ("No Anthropic credentials found. Run 'hermes auth add anthropic' to sign in, "
                                 "or set ANTHROPIC_TOKEN / ANTHROPIC_API_KEY.")


def _runtime(provider: str, api_mode: str, base_url: Any, api_key: Any, **extra: Any) -> dict[str, Any]:
    """Build a resolved-runtime dict; ``extra`` carries source/requested_provider/provider-specific keys."""
    if is_actual_route(provider, base_url):
        api_mode = "chat_completions"
        base_url = normalize_actual_base_url(base_url)
    return {"provider": provider, "api_mode": api_mode, "base_url": base_url, "api_key": api_key, **extra}


def _cfg_provider(model_cfg: dict[str, Any]) -> str:
    return str(model_cfg.get("provider") or "").strip().lower()


def _config_base_url_for_provider(model_cfg: dict[str, Any], provider: str) -> str:
    """``model.base_url`` (stripped, no trailing slash) only when ``model.provider`` is
    ``provider`` — a stale base_url must not leak into another provider."""
    configured_provider = _cfg_provider(model_cfg)
    if provider == "actual":
        configured_provider = _models.normalize_provider(configured_provider)
    return str(model_cfg.get("base_url") or "").strip().rstrip("/") if _same_registered_provider(provider, configured_provider) else ""


def pool_row_route_override(provider: str, row_url: Any) -> str:
    """The endpoint a ``provider`` pool row is called at when the profile overrides its canonical URL, else "".
    openai-codex: ``HERMES_CODEX_BASE_URL``. xai-oauth: explicit ``HERMES_XAI_BASE_URL``/``XAI_BASE_URL``,
    else migrate empty/legacy ``api.x.ai`` rows onto ``model.base_url`` or the Grok proxy default while
    keeping explicit per-credential routes intact. openrouter: while the row keeps the canonical URL, an
    https ``model.base_url`` on OpenRouter's own domain (eu.openrouter.ai): the pool authenticates, config
    routes (#91591)."""
    if provider == "openai-codex":
        return get_secret_str("HERMES_CODEX_BASE_URL", "").strip().rstrip("/")
    if provider == "xai-oauth":
        from hermes_cli.auth_constants import DEFAULT_XAI_API_BASE_URL
        from hermes_cli.auth_xai import _xai_validate_inference_base_url
        override = (
            get_secret_str("HERMES_XAI_BASE_URL", "").strip().rstrip("/")
            or get_secret_str("XAI_BASE_URL", "").strip().rstrip("/")
        )
        if override:
            return _xai_validate_inference_base_url(override, fallback=DEFAULT_XAI_OAUTH_BASE_URL)
        row = str(row_url or "").strip().rstrip("/")
        if row in ("", DEFAULT_XAI_API_BASE_URL, DEFAULT_XAI_OAUTH_BASE_URL):
            cfg_url = _config_base_url_for_provider(_get_model_config(), "xai-oauth")
            if cfg_url and cfg_url != DEFAULT_XAI_API_BASE_URL:
                return _xai_validate_inference_base_url(cfg_url, fallback=DEFAULT_XAI_OAUTH_BASE_URL)
            return DEFAULT_XAI_OAUTH_BASE_URL if row != DEFAULT_XAI_OAUTH_BASE_URL else ""
        return ""
    if str(row_url or "").rstrip("/") not in ("", OPENROUTER_BASE_URL.rstrip("/")):
        return ""
    cfg_url = _config_base_url_for_provider(_get_model_config(), "openrouter")
    return cfg_url if base_url_host_matches(cfg_url, "openrouter.ai") and cfg_url.lower().startswith("https://") else ""


def is_foreign_provider_endpoint(provider: Optional[str], base_url: Optional[str]) -> bool:
    """True when ``base_url`` is another built-in provider's canonical endpoint, not ``provider``'s.

    A persisted session route that pairs one provider with another's endpoint is left over from a
    switch that kept the old URL (openai-codex + the Nous Portal URL sent the Codex slug to the Portal).
    Only registered providers are judged: a custom or proxy URL is never another provider's canonical one.
    openai-codex also drops any URL on another provider's inference host (the same rule its
    ``model.base_url`` override follows), so a saved route cannot pair the Codex bearer with that vendor.
    nous drops a URL its own sign-in may not use: a chat saved before that check copied it from the pool
    row. A local relay stays.
    """
    key = str(provider or "").strip().lower()
    pconfig = PROVIDER_REGISTRY.get(key)
    url = str(base_url or "").strip().rstrip("/")
    if pconfig is None or not url:
        return False
    if url == (pconfig.inference_base_url or "").rstrip("/"):
        # Under NOUS_INFERENCE_BASE_URL the production URL was left by a key rotation that moved the chat there.
        return key == "nous" and usable_inference_url({"inference_base_url": url}) != url
    if any(url == (other.inference_base_url or "").rstrip("/") for other in PROVIDER_REGISTRY.values()):
        return True
    if key == "nous":
        try:
            relay = _loopback_hostname(base_url_hostname(url))
        except ValueError:  # ``https://[``: no endpoint at all
            return True
        return not relay and usable_inference_url({"inference_base_url": url}) != url
    return key == "openai-codex" and _is_other_provider_inference_host(key, url)


def _is_other_provider_inference_host(provider: str, base_url: str) -> bool:
    """True when ``base_url``'s host is the inference host of a registered provider other than
    ``provider``: an exact host from the auth registry or the provider profiles, or a host the URL ->
    provider recognizer assigns to another provider (regional routes such as eu.openrouter.ai).
    Loopback never counts, nor does a host a profile claims only for metadata (catalog, pricing).

    Such a URL is a leftover from a provider switch (the installer's OpenRouter ``model.base_url``
    kept after moving to openai-codex), not a proxy: honouring it sends ``provider``'s credential to
    that other vendor. Any other host (a proxy, a gateway, a local relay) is not judged here.
    """
    host = (base_url_hostname(base_url) or "").lower()
    if not host or _loopback_hostname(host):
        return False
    # By row id, not key: a user copy of a profile mirrors its aliases onto the provider's own row.
    hosts = {base_url_hostname(pc.inference_base_url or "").lower() for pc in PROVIDER_REGISTRY.values() if pc.id != provider}
    hosts.update(h.lower() for p in list_providers() if p.name != provider
                 for h in (p.get_hostname(), base_url_hostname(p.base_url or "")))
    if host in hosts:
        return True
    return provider_owns_route(provider, base_url, {}, metadata=False) is False


@functools.lru_cache(maxsize=64)
def _warn_ignored_codex_base_url(hermes_home: str, host: str, setting: str = "model.base_url") -> None:
    """Once per profile and host: the leftover URL is re-read on every credential resolution."""
    logger.warning("Ignoring %s on %s for provider 'openai-codex': it is another provider's endpoint "
                   "(left over from a provider switch?). Set HERMES_CODEX_BASE_URL to route Codex through a proxy.", setting, host)


def _codex_config_base_url(model_cfg: dict[str, Any]) -> str:
    """``model.base_url`` as the openai-codex proxy override, or "" when it names another provider's
    inference host: the Codex OAuth bearer then stays on its own endpoint instead of that vendor."""
    cfg_url = _config_base_url_for_provider(model_cfg, "openai-codex")
    if cfg_url and _is_other_provider_inference_host("openai-codex", cfg_url):
        _warn_ignored_codex_base_url(str(get_hermes_home()), (base_url_hostname(cfg_url) or "").lower())
        return ""
    return cfg_url


def _anthropic_base_url_override_ok(base_url: str) -> bool:
    """Whether a configured ``model.base_url`` plausibly speaks the Anthropic Messages protocol:
    official Anthropic/Claude hosts, Azure Foundry, or ``/anthropic`` / Kimi ``/coding`` proxies
    (the same signal :func:`_detect_api_mode_for_url` uses). Otherwise the caller falls back to
    ``https://api.anthropic.com`` so a stale non-Anthropic URL cannot hijack native Anthropic."""
    candidate = (base_url or "").strip()
    hostname = (base_url_hostname(candidate) or "").lower() if candidate else ""
    return bool(hostname) and (hostname == "api.anthropic.com" or hostname.endswith((".anthropic.com", ".claude.com", ".azure.com"))
                               or _detect_api_mode_for_url(candidate) == "anthropic_messages")


def _anthropic_cfg_base_url(model_cfg: dict[str, Any]) -> str:
    """Config base_url for native Anthropic, or "" when absent/untrustworthy."""
    cfg_base_url = _config_base_url_for_provider(model_cfg, "anthropic")
    return cfg_base_url if _anthropic_base_url_override_ok(cfg_base_url) else ""


def _anthropic_token_or_raise(*, model: str | None = None) -> str:
    from agent.anthropic_credentials import capture_claude_code_refusal, resolve_anthropic_token
    from hermes_cli.auth_constants import CLAUDE_CODE_REFRESH_BLOCKED, CLAUDE_CODE_RENEWAL_MESSAGE
    with capture_claude_code_refusal() as refused:
        token = resolve_anthropic_token(model=model)
        blocked = refused()
    if not token:
        # A sign-in whose refresh just hit a token-endpoint outage is intact: say so, retryably.
        from agent.credential_pool_refresh_failure import refresh_unavailable_error
        if (outage := refresh_unavailable_error("anthropic")) is not None:
            raise outage
        # A benched key is not a missing credential; telling the user to re-authenticate
        # would send them chasing a cooldown that lifts on its own.
        from agent.auxiliary_unavailable import pool_cooldown_message
        if cooldown := pool_cooldown_message("anthropic", rate_limited_only=True):
            raise AuthError(cooldown, provider="anthropic", code=MODEL_RATE_LIMITED_CODE)
        if model and not blocked and (unscoped := resolve_anthropic_token()):
            raise AuthError(_anthropic_model_refusal(unscoped, model), provider="anthropic",
                            code=MODEL_RATE_LIMITED_CODE)
        # Every stored login cooling for this model: the model-less lookup above is refused by the same
        # windows, so it cannot tell a cooldown from an empty store (#128510).
        if model and (reset := _anthropic_model_reset(model)):
            from agent.auxiliary_unavailable import format_local_reset
            raise AuthError(f"Every Anthropic credential is rate-limited for {model} until {format_local_reset(reset)}; "
                            "other Claude models remain available (see `hermes auth list`).",
                            provider="anthropic", code=MODEL_RATE_LIMITED_CODE)
        if blocked:
            raise AuthError(CLAUDE_CODE_RENEWAL_MESSAGE, provider="anthropic", code=CLAUDE_CODE_REFRESH_BLOCKED,
                            retryable=False)
        raise AuthError(_NO_ANTHROPIC_CREDENTIALS_MSG, provider="anthropic")
    return token


def _anthropic_model_reset(model: str) -> Optional[float]:
    """When the first stored Anthropic login can serve *model* again, if only cooldowns on *model* hold every
    login back; ``None`` otherwise (empty pool, or an auth/billing bench keeps its own diagnostic)."""
    from agent.credential_pool import STATUS_DEAD, STATUS_EXHAUSTED, load_pool
    from agent.credential_pool_model_cooldowns import model_cooldown_until

    try:
        entries = load_pool("anthropic").entries()
    except Exception:
        logger.debug("Failed to read the Anthropic pool cooldowns for %s", model, exc_info=True)
        return None
    if any(e.last_status in (STATUS_DEAD, STATUS_EXHAUSTED) for e in entries):
        return None
    waits = [model_cooldown_until(e, model) for e in entries]
    return min(w for w in waits if w) if waits and all(waits) else None


def _anthropic_model_refusal(token: str, model: str) -> str:
    from agent.auxiliary_unavailable import format_local_reset
    from agent.credential_pool import load_pool

    reset = None
    try:
        reset = load_pool("anthropic").token_account_reset(token)
    except Exception:
        logger.debug("Failed to read the Anthropic cooldown for %s", model, exc_info=True)
    if reset is not None:
        return (f"The Anthropic credential in use is rate-limited for every Claude model (a credential-wide "
                f"429) until {format_local_reset(reset)}. Wait for the reset, use a different Anthropic "
                "key or login, or switch provider with `hermes model`.")
    return (f"Anthropic credentials are rate-limited for {model}; "
            "other Claude models remain available (see `hermes auth list`).")


def _host_derived_api_key(base_url: str) -> str:
    """``<VENDOR>_API_KEY`` from the env, vendor = registrable hostname label (``api.deepseek.com``
    → ``deepseek``). Lookalike hosts pick the ATTACKER's label (api.deepseek.com.attacker.test →
    "attacker") so DEEPSEEK_API_KEY stays put. "" for IPs/loopback/single-label hosts and for
    OPENAI/OPENROUTER/OLLAMA, which have their own host-gated paths."""
    hostname = base_url_hostname(base_url)
    if not hostname or any(ch.isdigit() for ch in hostname.split(".")[-1]) or hostname == "localhost" or ":" in hostname:
        return ""
    labels = [lbl for lbl in hostname.split(".") if lbl]
    while labels and labels[0] in ("api", "www"):
        labels.pop(0)
    sanitized = "".join(ch if ch.isalnum() else "_" for ch in labels[-2]).upper() if len(labels) >= 2 else ""
    if not sanitized or not sanitized[0].isalpha() or sanitized in ("OPENAI", "OPENROUTER", "OLLAMA"):
        return ""
    return (get_secret_str(f"{sanitized}_API_KEY", "") or "").strip()


def openai_env_key_authoritative_for(base_url: str, env_openai_base: str) -> bool:
    """Whether ``OPENAI_API_KEY`` may be sent to *base_url*: an OpenAI-owned host, or exactly the
    ``OPENAI_BASE_URL`` the key is paired with (the user's own proxy/gateway, not an unrelated host)."""
    if base_url_host_matches(base_url, "openai.com") or base_url_host_matches(base_url, "openai.azure.com"):
        return True
    env_openai_base = (env_openai_base or "").strip().rstrip("/")
    return bool(env_openai_base) and (base_url or "").strip().rstrip("/") == env_openai_base


def _host_gated_env_key_candidates(base_url: str, *, ollama: bool) -> list:
    """Env API keys gated on their authoritative hosts, then the host-derived ``<VENDOR>_API_KEY``.
    Sending OPENAI/OPENROUTER/OLLAMA keys to an unrelated endpoint leaks credentials
    (GHSA-76xc-57q6-vm5m); match on HOST, not substring. ``_host_derived_api_key`` skips OLLAMA, so
    callers that want it opt in via ``ollama``."""
    is_openai = openai_env_key_authoritative_for(base_url, get_secret_str("OPENAI_BASE_URL", ""))
    candidates = [get_secret_str("OLLAMA_API_KEY", "").strip() if base_url_host_matches(base_url, "ollama.com") else ""] if ollama else []
    return candidates + [get_secret_str("OPENAI_API_KEY", "").strip() if is_openai else "",
                         get_secret_str("OPENROUTER_API_KEY", "").strip() if base_url_host_matches(base_url, "openrouter.ai") else "",
                         _host_derived_api_key(base_url)]


def _pool_entry_api_key(entry: Any) -> str:
    return getattr(entry, "runtime_api_key", None) or getattr(entry, "access_token", "")


def _pool_entry_base_url(entry: Any) -> str:
    return getattr(entry, "runtime_base_url", None) or getattr(entry, "base_url", None) or ""


def _nous_entry_key_usable(entry: Any, min_ttl: int) -> bool:
    return _agent_key_is_usable({k: getattr(entry, k, None) for k in ("agent_key", "agent_key_expires_at", "scope")}, min_ttl)


def _nous_min_key_ttl() -> int:
    return max(60, env_int("HERMES_NOUS_MIN_KEY_TTL_SECONDS", 1800))


def _resolve_nous_creds() -> dict[str, Any]:
    return resolve_nous_runtime_credentials(timeout_seconds=float(get_secret_str("HERMES_NOUS_TIMEOUT_SECONDS", "15")))


def _finalize_base_url(provider: str, api_mode: str, base_url: str) -> str:
    """Shared tail for pool-entry and api-key paths: OpenCode /v1 rule (OpenCode URLs end with /v1
    for OpenAI-compatible models but the Anthropic SDK prepends its own /v1/messages — strip for
    anthropic_messages, re-append otherwise), then LM Studio normalization."""
    if _models.opencode_provider_family(provider) is not None:
        base_url = _models.normalize_opencode_base_url(provider, api_mode, base_url)
    if provider == "lmstudio":
        from hermes_cli.auth_declared_providers import resolve_provider_base_url
        base_url = resolve_provider_base_url("lmstudio", "", base_url, base_url, bundled_only=True)
    if provider == "actual":
        base_url = normalize_actual_base_url(base_url)
    return base_url


# ── model config ───────────────────────────────────────────────────────────────────────────


def _auto_detect_local_model(base_url: str) -> str:
    """Query a local server for its model name when only one model is loaded."""
    if not base_url:
        return ""
    try:
        import requests
        url = base_url.rstrip("/")
        resp = requests.get((url if url.endswith("/v1") else url + "/v1") + "/models", timeout=(2, 3))
        if resp.ok:
            models = resp.json().get("data", [])
            if len(models) == 1 and models[0].get("id", ""):
                return models[0]["id"]
    except Exception as exc:
        logger.debug("Auto-detect model from %s failed: %s", base_url, exc)
    return ""


def _get_model_config() -> dict[str, Any]:
    """``model`` config section with ``model`` accepted as an alias for ``default``, a dict
    ``default`` split into model/provider, and a local single-model server auto-detected."""
    frozen = _FROZEN_RUNTIME_CONFIG.get()
    # A frozen route reads this several times per resolve: copy its model section, not the whole config.
    model_cfg = copy.deepcopy(frozen.get("model")) if frozen is not None else load_config().get("model")
    if isinstance(model_cfg, str) and model_cfg.strip():
        return {"default": model_cfg.strip()}
    if not isinstance(model_cfg, dict):
        return {}
    cfg = dict(model_cfg)
    if not cfg.get("default") and cfg.get("model"):
        cfg["default"] = cfg["model"]
    _default = cfg.get("default")
    if isinstance(_default, dict):
        cfg_model, cfg_provider = _config_mod.split_model_config_default(_default)
        cfg_provider = cfg_provider or str(model_cfg.get("provider") or "")
        cfg["default"] = cfg_model
        if cfg_provider and not cfg.get("provider"):
            cfg["provider"] = cfg_provider
        _default = cfg_model
    base_url = (cfg.get("base_url") or "").strip()
    if (not str(_default or "").strip() and base_url_hostname(base_url) in ("localhost", "127.0.0.1")
            and not _STORED_LOGINS_ONLY.get()):
        detected = _auto_detect_local_model(base_url)
        if detected:
            cfg["default"] = detected
    return cfg


def resolve_requested_provider(requested: Optional[str] = None) -> str:
    """Provider request from explicit arg, then config, then ``HERMES_INFERENCE_PROVIDER``, else
    "auto". Config beats the env so chat uses the endpoint the user last saved, not a stale
    shell/.env override."""
    if requested and requested.strip():
        return requested.strip().lower()
    cfg_provider = _get_model_config().get("provider")
    if isinstance(cfg_provider, str) and cfg_provider.strip():
        return cfg_provider.strip().lower()
    from agent.session_client_env import bound_client_env
    client = bound_client_env()  # a local session's turn: its client's export, never the daemon's
    requested = client.get("HERMES_INFERENCE_PROVIDER", "") if client is not None else get_secret_str("HERMES_INFERENCE_PROVIDER", "")
    return requested.strip().lower() or "auto"


# ── extracted collaborators (re-exported; see module docstring) ────────────────────────────

from hermes_cli.runtime_provider_custom import (
    _LLAMACPP_ALIASES, _apply_custom_provider_extras, _custom_provider_request_overrides, _filter_capabilities, _find_custom_identity,
    _get_named_custom_provider, _lift_common_custom_fields, _lift_extra_headers,
    _lift_model_capabilities, _normalize_base_url_for_match, _normalize_custom_provider_name, _resolve_named_custom_runtime,
    _try_resolve_from_custom_pool, canonical_custom_identity, codex_model_provider_id, expand_direct_api_alias,
    mark_launch_key, runtime_credential_source,
    find_custom_provider_identity,
    find_custom_provider_identity_by_model, has_named_custom_provider, is_routable_provider,
)
from hermes_cli.runtime_provider_backends import (
    _is_external_process_provider, _resolve_azure_foundry_runtime, _resolve_bedrock_runtime,
    _resolve_external_process_runtime, _resolve_openrouter_runtime, stored_pool,
)


# ── credential-pool entries ────────────────────────────────────────────────────────────────

# Pool-entry providers whose api_mode is fixed: provider -> (api_mode, default base_url when the
# pool entry carries none). Callables are evaluated lazily (registry lookups). MiniMax OAuth tokens
# are valid only against the Anthropic Messages endpoint, so a stale model.api_mode from a prior
# OpenAI-compatible provider is never honoured for it (it would 404 on /chat/completions).
_POOL_ENTRY_SIMPLE_MODES: dict[str, tuple] = {
    "openai-codex": ("codex_responses", DEFAULT_CODEX_BASE_URL), "xai-oauth": ("codex_responses", DEFAULT_XAI_OAUTH_BASE_URL),
    "qwen-oauth": ("chat_completions", DEFAULT_QWEN_BASE_URL), "openrouter": ("chat_completions", OPENROUTER_BASE_URL),
    "minimax-oauth": ("anthropic_messages", lambda: getattr(PROVIDER_REGISTRY.get("minimax-oauth"), "inference_base_url", "")),
    "xai": ("codex_responses", ""),
}


def _pool_entry_mode_and_url(provider, entry, model_cfg, effective_model, base_url) -> tuple:
    """(api_mode, base_url) for a pool entry of ``provider``."""
    if provider == "actual" and str(getattr(entry, "source", "")).startswith("env:"):
        base_url = _config_base_url_for_provider(model_cfg, provider) or base_url
    if provider in _POOL_ENTRY_SIMPLE_MODES:
        api_mode, default_url = _POOL_ENTRY_SIMPLE_MODES[provider]
        if provider == "openai-codex":
            # Pool entries retain the canonical ChatGPT URL, but the profile-wide
            # HERMES_CODEX_BASE_URL override must apply consistently to every
            # credential source, including pooled OAuth credentials.
            override_url = get_secret_str("HERMES_CODEX_BASE_URL", "").strip().rstrip("/")
            if override_url:
                return api_mode, override_url
            # model.base_url is the secondary proxy override (same rule as the generic tail below:
            # only when the pool row still carries the canonical URL).
            if base_url in ("", default_url):
                base_url = _codex_config_base_url(model_cfg) or base_url
        if provider == "xai":
            # Env-seeded rows keep the registry host. model.base_url is the relay
            # override, and only while the row is still that host — an explicit
            # per-credential endpoint stays authoritative (#121347).
            canonical = (PROVIDER_REGISTRY["xai"].inference_base_url or "").rstrip("/")
            if base_url.rstrip("/") in ("", canonical):
                base_url = _config_base_url_for_provider(model_cfg, provider) or base_url
        return api_mode, base_url or (default_url() if callable(default_url) else default_url)
    if provider == "anthropic":
        return "anthropic_messages", _anthropic_cfg_base_url(model_cfg) or base_url or _ANTHROPIC_DEFAULT_BASE_URL
    if provider == "nous":
        return nous_api_mode(effective_model), (_nous_inference_env_override() or "") or base_url
    if _per_model_profile(provider) is not None:
        api_mode = _profile_runtime_api_mode(provider, model_cfg, getattr(entry, "runtime_api_key", ""),
                                             target_model=effective_model)
        return api_mode, base_url or PROVIDER_REGISTRY[provider].inference_base_url
    if provider == "azure-foundry":
        api_mode = "chat_completions"
        if _cfg_provider(model_cfg) == "azure-foundry":
            base_url = _config_base_url_for_provider(model_cfg, "azure-foundry") or base_url
            api_mode = _parse_api_mode(model_cfg.get("api_mode")) or api_mode
        api_mode = _azure_inferred_api_mode(effective_model, api_mode)
        return api_mode, (re.sub(r"/v1/?$", "", base_url) if api_mode == "anthropic_messages" else base_url)
    # Missing and registry-default endpoints may use this provider's configured URL.
    # An explicit per-credential endpoint remains authoritative.
    pconfig = PROVIDER_REGISTRY.get(provider)
    if pconfig and (not base_url or base_url.rstrip("/") == pconfig.inference_base_url.rstrip("/")):
        base_url = _config_base_url_for_provider(model_cfg, provider) or base_url or pconfig.inference_base_url
    return _configured_or_fallback_api_mode(provider, model_cfg, base_url, effective_model, opencode_by_model=True), base_url


def _resolve_runtime_from_pool_entry(*, provider: str, entry: PooledCredential, requested_provider: str,
                                     model_cfg: Optional[dict[str, Any]] = None, pool: Optional[CredentialPool] = None,
                                     target_model: Optional[str] = None) -> dict[str, Any]:
    model_cfg = model_cfg or _get_model_config()
    api_mode, base_url = _pool_entry_mode_and_url(provider, entry, model_cfg, _effective_model(model_cfg, target_model),
                                                  _pool_entry_base_url(entry).rstrip("/"))
    declared, entry_key = _owned_url_credential(base_url, model_cfg, provider)
    base_url = _finalize_base_url(provider, api_mode, base_url)
    if declared:  # the URL's owner supplies the key; the built-in's pool rows are another account's
        return _runtime(provider, api_mode, base_url, entry_key, source="config:providers", requested_provider=requested_provider)
    return _runtime(provider, api_mode, base_url, _pool_entry_api_key(entry), source=getattr(entry, "source", "pool"),
                    credential_pool=pool, requested_provider=requested_provider)


def _owned_url_credential(base_url: str, model_cfg: dict[str, Any], provider: str) -> tuple[bool, Any]:
    """``(declared, key)`` when ``base_url`` came from ``model.base_url`` and a ``providers:`` entry
    that owns it declares its own credential: a built-in env or pool key never goes to that URL."""
    from hermes_cli.runtime_provider_custom import owned_config_url_credential
    return owned_config_url_credential(base_url, model_cfg, provider)


def _openrouter_should_use_pool(requested_provider, model_cfg, explicit_api_key, explicit_base_url) -> bool:
    """OpenRouter pool only for a plain openrouter/auto request with no custom endpoint or override."""
    cfg_base_url = str(model_cfg.get("base_url") or "").strip()
    env_base_urls = get_secret_str("OPENAI_BASE_URL", "").strip() or get_secret_str("OPENROUTER_BASE_URL", "").strip()
    # A config base_url under provider: openrouter is a mirror only when it is NOT the canonical
    # OpenRouter host — `hermes setup` persists https://openrouter.ai/api/v1 for plain installs,
    # and treating that as custom would drop the auth.json pool (empty key).
    cfg_is_mirror = bool(cfg_base_url) and (
        _cfg_provider(model_cfg) in {"auto", "custom"}
        or (_cfg_provider(model_cfg) == "openrouter" and not base_url_host_matches(cfg_base_url, "openrouter.ai"))
    )
    has_custom_endpoint = bool(explicit_base_url or env_base_urls or cfg_is_mirror)
    return requested_provider in {"openrouter", "auto"} and not has_custom_endpoint and not bool(explicit_api_key or explicit_base_url)


def _refresh_nous_pool_entry(pool: CredentialPool, entry: Any, pool_api_key: str):
    """Nous pool entries carry the agent_key (an invoke JWT) which the pool does not refresh on
    selection (avoids network calls in `hermes auth list`); refresh here before falling back to
    singleton auth resolution. Returns (entry, pool_api_key) — key "" when still unusable."""
    min_ttl = _nous_min_key_ttl()
    if _nous_entry_key_usable(entry, min_ttl):
        return entry, pool_api_key
    logger.debug("Nous pool entry agent_key expired/missing, refreshing selected pool entry")
    try:
        refreshed = pool.try_refresh_current()
    except Exception as exc:
        logger.debug("Nous pool entry refresh failed: %s", exc)
        refreshed = None
    if refreshed is not None:
        entry, pool_api_key = refreshed, _pool_entry_api_key(refreshed)
    if not pool_api_key or not _nous_entry_key_usable(entry, min_ttl):
        logger.debug("Nous pool entry agent_key still unavailable, falling through to runtime resolution")
        pool_api_key = ""
    return entry, pool_api_key


@dataclass
class PoolKey:
    """One credential a pool chose for a request: the pool, the entry and the key that goes out."""
    pool: CredentialPool
    entry: PooledCredential
    api_key: str


def choose_pool_key(pool: Optional[CredentialPool], provider: str, *, model: Optional[str] = None,
                    endpoint_url: Optional[str] = None, as_called: Any = None,
                    mode: str = "select") -> Optional[PoolKey]:
    """The key ``pool`` serves for ``provider``, taken the way a direct pick of the provider takes it:
    the pool's choice among the entries for ``endpoint_url`` (compared through ``as_called``, see
    ``credential_pool_selection.AsCalled``), the provider profile's preparation of its secret, and a
    usable-secret check. ``mode``: ``select`` counts and rotates as the pick is made; ``choose`` makes
    the same pick without touching the pool (the caller ``pool.commit``s it once the key is sent);
    ``peek`` reads the entry the pool is already on. None when no entry qualifies."""
    if pool is None or not pool.has_credentials():
        return None
    mode = "choose" if _STORED_LOGINS_ONLY.get() else mode
    model = model or None
    where = {"endpoint_url": endpoint_url} if endpoint_url else {}  # a direct pick calls the pool exactly as before
    if mode == "select":
        entry = pool.select(model=model, **where)
    elif mode == "choose":
        entry = pool.choose(model=model, as_called=as_called, **where)
    else:
        entry = pool.peek(model=model, **where)
    if entry is None:
        return None
    api_key = _pool_entry_api_key(entry)
    if provider == "nous":
        if mode == "select":  # a refresh writes the pool; the read-only modes leave it alone
            entry, api_key = _refresh_nous_pool_entry(pool, entry, api_key)
    else:
        from providers import get_provider_profile
        if (profile := get_provider_profile(provider)) is not None:
            api_key = profile.prepare_pool_entry(entry, api_key)
    return PoolKey(pool, entry, api_key) if has_usable_secret(api_key) else None


class PoolChoice:
    """``resolve_provider_client``'s opt-in for a registry API-key provider: its key comes from its
    credential pool the way a direct pick takes it, instead of ``.env`` first. ``choose`` runs inside
    the resolver, once the endpoint is known, and leaves the pool untouched; the caller ``commit``s
    once the route is in use, so a route it then refuses moves nothing. ``commit=False`` callers
    (a readiness probe) never commit."""

    def __init__(self, model: Optional[str] = None):
        self.model, self.picked, self._endpoint_url = model or None, None, None

    @property
    def pool(self) -> Optional[CredentialPool]:
        return self.picked.pool if self.picked is not None else None

    def choose(self, pool_name: str, provider: str, model: Optional[str], endpoint_url: str) -> Optional[PoolKey]:
        """The pool entry for ``endpoint_url`` a direct pick would send. ``pool_name`` is the provider as
        the caller named it (an alias keeps its own pool, which recovery after a 429 matches against)."""
        from agent.auxiliary_client import _normalize_resolved_model, _to_openai_base_url
        from providers import get_provider_profile
        profile = get_provider_profile(provider)
        resolver_key_providers = frozenset({"kimi-coding", "kimi-coding-cn", "zai", "lmstudio", "actual"})
        if (provider in resolver_key_providers
                or (profile is not None and profile.resolve_api_key_secret() is not None)):
            return None
        try:
            pool = load_pool(pool_name)
        except Exception as exc:  # health: allow BLE001 -- an unreadable pool leaves the resolver's own key
            logger.warning("Could not load the %s credential pool: %s", pool_name, exc)
            return None
        self.model = _normalize_resolved_model(model or self.model, provider)  # the model recovery benches under
        self.picked = choose_pool_key(pool, provider, model=self.model, endpoint_url=endpoint_url,
                                      as_called=_to_openai_base_url, mode="choose")
        self._endpoint_url = endpoint_url
        return self.picked

    def commit(self) -> None:
        """Record the chosen entry as used (request count, round-robin order), as a direct pick does."""
        if self.picked is None:
            return
        from agent.auxiliary_client import _to_openai_base_url
        if self.picked.pool.commit(self.picked.entry.id, model=self.model, endpoint_url=self._endpoint_url,
                                   as_called=_to_openai_base_url) is None:
            logger.info("Credential pool entry %s left the pool before its first request", self.picked.entry.id)


def _optional_runtime_pool(provider: str) -> Optional[CredentialPool]:
    """Preview and execution both continue to the singleton if the pool cannot be loaded."""
    try:
        return stored_pool(provider) if _STORED_LOGINS_ONLY.get() else load_pool(provider)
    except Exception:  # health: allow BLE001 -- preserve the runtime's optional pool fallback
        return None


def _resolve_from_pool(provider: str, requested_provider: str, model_cfg: dict[str, Any], explicit_api_key, explicit_base_url,
                       target_model) -> Optional[dict[str, Any]]:
    """Runtime from the provider's credential pool, or None to continue down the ladder."""
    if _is_external_process_provider(provider):
        return None  # its own rung reads the pool and keeps the launch command (background review reads rt["command"])
    # A Foundry endpoint rejects Claude Code OAuth tokens, and pairing an OAuth row with a
    # config-stored Foundry model.base_url presents the subscription token to a non-Anthropic host:
    # select from (and attach, for 429/401 recovery) only the rows bound to that Foundry origin;
    # with none, the env rung's Azure key answers (#154242).
    cfg_url = _anthropic_cfg_base_url(model_cfg) if provider == "anthropic" else ""
    should_use_pool = provider != "openrouter" or _openrouter_should_use_pool(requested_provider, model_cfg, explicit_api_key,
                                                                             explicit_base_url)
    pool = _optional_runtime_pool(provider) if should_use_pool else None
    if base_url_host_matches(cfg_url, "azure.com"):
        pool = anthropic_foundry_pool(pool, cfg_url)
    picked = choose_pool_key(pool, provider, model=target_model)
    if picked is None:
        return None
    pool, entry = picked.pool, picked.entry
    if credential_pool_matches_provider(pool, provider, base_url=_pool_entry_base_url(entry)):
        return _resolve_runtime_from_pool_entry(provider=provider, entry=entry, requested_provider=requested_provider,
                                                model_cfg=model_cfg, pool=pool, target_model=target_model)
    return None


# ── explicit (--api-key / --base-url) path ─────────────────────────────────────────────────


def _explicit_anthropic(requested_provider, model_cfg, api_key, base_url, target_model):
    base_url = base_url or _anthropic_cfg_base_url(model_cfg) or _ANTHROPIC_DEFAULT_BASE_URL
    if base_url_host_matches(base_url, "azure.com"):  # every alias (claude, claude-code) lands here: never OAuth on Foundry
        if not (api_key := api_key or anthropic_foundry_key(model_cfg, base_url, target_model)):
            raise AuthError(_NO_AZURE_KEY)
    api_key = api_key or _anthropic_token_or_raise(model=target_model)
    return _runtime("anthropic", "anthropic_messages", base_url, api_key, source="explicit", requested_provider=requested_provider)


def _creds_fallback(api_key, explicit_base_url, base_url, expiry, expiry_key, resolve):
    """When no explicit key was given, take api_key / expiry / base_url from stored credentials
    (an explicit --base-url still wins over the stored one)."""
    if api_key:
        return api_key, base_url, expiry
    creds = resolve()
    return creds.get("api_key", ""), explicit_base_url or creds.get("base_url", "").rstrip("/") or base_url, creds.get(expiry_key)


def _explicit_codex(requested_provider, model_cfg, api_key, explicit_base_url, target_model):
    api_key, base_url, last_refresh = _creds_fallback(api_key, explicit_base_url, explicit_base_url or DEFAULT_CODEX_BASE_URL,
                                                      None, "last_refresh", resolve_codex_runtime_credentials)
    return _runtime("openai-codex", "codex_responses", base_url, api_key, source="explicit", last_refresh=last_refresh,
                    requested_provider=requested_provider)


def _explicit_qwen(requested_provider, model_cfg, api_key, explicit_base_url, target_model):
    # A supplied token is the credential: the Qwen CLI login is read only when none was given.
    api_key, base_url, expires_at_ms = _creds_fallback(api_key, explicit_base_url, explicit_base_url or _qwen_base_url(),
                                                       None, "expires_at_ms", resolve_qwen_runtime_credentials)
    return _runtime("qwen-oauth", "chat_completions", base_url, api_key, source="explicit", expires_at_ms=expires_at_ms,
                    requested_provider=requested_provider)


def _explicit_nous(requested_provider, model_cfg, api_key, explicit_base_url, target_model):
    state = auth_mod.get_provider_auth_state("nous") or {}
    base_url = (explicit_base_url or _nous_inference_env_override()
                or (usable_inference_url(state) or auth_mod.DEFAULT_NOUS_INFERENCE_URL).strip().rstrip("/"))
    # The agent_key compatibility field is used for inference only when it holds a NAS invoke JWT;
    # raw OAuth access_token fallback is handled by resolve_nous_runtime_credentials().
    api_key = api_key or (str(state.get("agent_key") or "").strip() if _agent_key_is_usable(state, _nous_min_key_ttl()) else "")
    api_key, base_url, expires_at = _creds_fallback(api_key, explicit_base_url, base_url,
                                                    state.get("agent_key_expires_at") or state.get("expires_at"), "expires_at",
                                                    _resolve_nous_creds)
    return _runtime("nous", nous_api_mode(_effective_model(model_cfg, target_model)), base_url, api_key, source="explicit",
                    expires_at=expires_at, requested_provider=requested_provider)


def _actual_local_key(provider: str, api_key: str, base_url: str) -> str:
    """Actual Computer's loopback daemon speaks a no-auth local API — substitute the placeholder key."""
    return ACTUAL_LOCAL_NOAUTH_PLACEHOLDER if provider == "actual" and not api_key and is_actual_local_base_url(base_url) else api_key


def _actual_url(provider: str, base_url: str) -> str:
    return normalize_actual_base_url(base_url) if provider == "actual" else base_url


def _explicit_api_key_provider(provider, pconfig, requested_provider, model_cfg, api_key, base_url, target_model):
    if not base_url:
        if provider == "actual":
            base_url = (_config_base_url_for_provider(model_cfg, provider)
                        or resolve_api_key_provider_credentials(provider).get("base_url", ""))
        elif provider in {"kimi-coding", "kimi-coding-cn"}:
            base_url = resolve_api_key_provider_credentials(provider).get("base_url", "").rstrip("/")
        else:
            base_url = provider_env_base_url(pconfig).rstrip("/") or pconfig.inference_base_url
    base_url = _actual_url(provider, base_url)
    if not api_key:
        creds = resolve_api_key_provider_credentials(provider)
        api_key = creds.get("api_key", "")
        if not base_url:
            base_url = _actual_url(provider, creds.get("base_url", "").rstrip("/"))
    api_mode = _api_key_provider_api_mode(provider, model_cfg, api_key, base_url, target_model or model_cfg.get("default", ""),
                                          opencode_by_model=True)
    base_url = _finalize_base_url(provider, api_mode, base_url)
    api_key = _actual_local_key(provider, api_key, base_url)
    return _runtime(provider, api_mode, base_url.rstrip("/"), api_key, source="explicit", requested_provider=requested_provider)


# Providers with a dedicated explicit-credential builder; everything else goes through the
# registry ``api_key`` path (or None when the provider takes no explicit creds).
_EXPLICIT_RESOLVERS: dict[str, Callable[..., dict[str, Any]]] = {
    "anthropic": _explicit_anthropic, "openai-codex": _explicit_codex, "nous": _explicit_nous, "qwen-oauth": _explicit_qwen,
    "azure-foundry": lambda rq, mc, key, url, tm: _resolve_azure_foundry_runtime(requested_provider=rq, model_cfg=mc,
                                                                                 explicit_api_key=key, explicit_base_url=url),
}


def _resolve_explicit_runtime(*, provider: str, requested_provider: str, model_cfg: dict[str, Any],
                              explicit_api_key: Optional[str] = None, explicit_base_url: Optional[str] = None,
                              target_model: Optional[str] = None) -> Optional[dict[str, Any]]:
    explicit_api_key = str(explicit_api_key or "").strip()
    explicit_base_url = str(explicit_base_url or "").strip().rstrip("/")
    if provider == "openai-codex" and not explicit_api_key and _is_other_provider_inference_host(provider, explicit_base_url):
        # A keyless route (a fallback row, a saved session) naming another provider's endpoint would send
        # the stored Codex login there: resolve the ordinary Codex route, as for a leftover model.base_url.
        _warn_ignored_codex_base_url(str(get_hermes_home()), (base_url_hostname(explicit_base_url) or "").lower(), "base_url")
        return None
    if not explicit_api_key and not explicit_base_url:
        return None
    resolver = _EXPLICIT_RESOLVERS.get(provider)
    if resolver is not None:
        return resolver(requested_provider, model_cfg, explicit_api_key, explicit_base_url, target_model)
    pconfig = PROVIDER_REGISTRY.get(provider)
    if not (pconfig and pconfig.auth_type == "api_key"):
        return None
    return _explicit_api_key_provider(provider, pconfig, requested_provider, model_cfg, explicit_api_key, explicit_base_url, target_model)


# ── OAuth / auth-store providers ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _OAuthRuntimeSpec:
    """Env/auth-store OAuth providers resolved by a single credential call."""

    resolve: Callable[[], dict[str, Any]]
    api_mode: Any  # str, or callable(model) -> str
    default_source: str
    expiry_key: str
    failure_msg: str
    default_base_url: str = ""


# ``resolve`` entries are late-bound lambdas so tests can monkeypatch the module-level
# ``resolve_*_runtime_credentials`` names.
_OAUTH_RUNTIME_PROVIDERS: dict[str, _OAuthRuntimeSpec] = {
    "nous": _OAuthRuntimeSpec(_resolve_nous_creds, nous_api_mode, "portal", "expires_at",
                              "Auto-detected Nous provider but credentials failed"),
    "openai-codex": _OAuthRuntimeSpec(lambda: resolve_codex_runtime_credentials(), "codex_responses", "hermes-auth-store",
                                      "last_refresh", "Auto-detected Codex provider but credentials failed"),
    "xai-oauth": _OAuthRuntimeSpec(lambda: resolve_xai_oauth_runtime_credentials(), "codex_responses", "hermes-auth-store",
                                   "last_refresh", "Auto-detected xAI OAuth provider but credentials failed", DEFAULT_XAI_OAUTH_BASE_URL),
    "qwen-oauth": _OAuthRuntimeSpec(lambda: resolve_qwen_runtime_credentials(), "chat_completions", "qwen-cli",
                                    "expires_at_ms", "Qwen OAuth credentials failed"),
}


def _resolve_oauth_runtime(provider, requested_provider, model_cfg, target_model) -> Optional[dict[str, Any]]:
    """Runtime from an ``_OAUTH_RUNTIME_PROVIDERS`` spec; raises AuthError when the credential is
    stale/revoked/benched (``_ladder_rungs`` decides whether an "auto" request falls through)."""
    spec = _OAUTH_RUNTIME_PROVIDERS[provider]
    try:
        creds = spec.resolve()
    except AuthError as exc:
        # A login held only in the pool is benched while its token endpoint is down, so the resolver found
        # no row and asked for a new sign-in. The sign-in is intact.
        from agent.credential_pool_refresh_failure import refresh_unavailable_error
        if exc.relogin_required and (outage := refresh_unavailable_error(provider)) is not None:
            raise outage from exc
        raise
    api_mode = spec.api_mode(_effective_model(model_cfg, target_model)) if callable(spec.api_mode) else spec.api_mode
    return _runtime(provider, api_mode, (creds.get("base_url") or "").rstrip("/") or spec.default_base_url,
                    creds.get("api_key", ""), source=creds.get("source", spec.default_source),
                    **{spec.expiry_key: creds.get(spec.expiry_key)}, requested_provider=requested_provider)


def _minimax_oauth_runtime(provider, requested_provider) -> Optional[dict[str, Any]]:
    pconfig = PROVIDER_REGISTRY.get(provider)
    if not (pconfig and pconfig.auth_type == "oauth_minimax"):
        return None
    creds = auth_mod.resolve_minimax_oauth_runtime_credentials()
    return _runtime(provider, "anthropic_messages", creds["base_url"], creds["api_key"], source=creds.get("source", "oauth"),
                    requested_provider=requested_provider)


# ── env/config paths for anthropic and registry api_key providers ──────────────────────────


def _azure_anthropic_env_key(model_cfg: dict[str, Any]) -> str:
    """Azure Anthropic key: `key_env` / `api_key_env` hints on the model config, then an inline
    api_key (multi-profile setups), then the historical fixed names."""
    for hint_key in ("key_env", "api_key_env"):
        env_var = str(model_cfg.get(hint_key) or "").strip()
        if env_var and (token := get_secret_str(env_var, "").strip()):
            return token
    return (str(model_cfg.get("api_key") or "").strip() or get_secret_str("AZURE_ANTHROPIC_KEY", "").strip()
            or get_secret_str("ANTHROPIC_API_KEY", "").strip())


_NO_AZURE_KEY = ("No Azure Anthropic API key found. Set AZURE_ANTHROPIC_KEY or ANTHROPIC_API_KEY, or point "
                 "key_env/api_key_env in your config.yaml model section at a custom env var.")


def anthropic_foundry_entry_ok(entry: Any, base_url: str) -> bool:
    """Whether an anthropic pool row may be sent to the Azure Foundry ``base_url``: a key the user
    added (`hermes auth add anthropic --api-key`) and recorded for that origin. An unrecorded row's
    address is api.anthropic.com (``recorded_address``, #130410). Never an OAuth row, which Foundry
    rejects, nor a seeded env row (ANTHROPIC_API_KEY would outrank the Foundry key_env/api_key)."""
    from agent.anthropic_credentials import _is_oauth_token
    from agent.custom_entry_pool import recorded_address
    return (_is_manual_source(str(getattr(entry, "source", "") or "")) and getattr(entry, "auth_type", None) != AUTH_TYPE_OAUTH
            and not _is_oauth_token(str(_pool_entry_api_key(entry) or ""))
            and same_base_url_origin(recorded_address(entry, "anthropic"), str(base_url or "")))


def anthropic_foundry_pool(pool: Optional[CredentialPool], base_url: str) -> Optional[CredentialPool]:
    """The rows of the ``anthropic`` pool that may serve the Foundry ``base_url``
    (``anthropic_foundry_entry_ok``): the pool itself when all qualify, else a view sharing its rows
    and token baselines (persisting it merges into the stored pool), None when none does. Selection
    and recovery both read it, so a rotation never reaches a row meant for another host (#154242)."""
    if pool is None:
        return None
    rows = pool.entries()
    kept = [row for row in rows if anthropic_foundry_entry_ok(row, base_url)]
    if len(kept) == len(rows):
        return pool
    if not kept:
        return None
    view = CredentialPool(pool.provider, kept)
    view._persisted_token_pairs = pool._persisted_token_pairs
    return view


def anthropic_foundry_key(model_cfg: Any, base_url: str, model: Optional[str] = None) -> str:
    """Key for a native-anthropic client at an Azure Foundry ``base_url``; never an OAuth token (#154242):
    a pool row bound to that origin, else the ``model`` section's key/key_env when ``model`` configures
    anthropic at this very URL (another provider's inline key, or one meant for another resource,
    stays put), else the fixed Azure env names."""
    try:
        picked = choose_pool_key(anthropic_foundry_pool(load_pool("anthropic"), base_url), "anthropic", model=model)
    except Exception as exc:  # health: allow BLE001 -- an unreadable pool leaves the env/config key
        logger.debug("Could not read the anthropic pool for a Foundry key: %s", exc)
        picked = None
    if picked is not None and (key := str(picked.api_key or "").strip()):
        return key
    cfg = model_cfg if isinstance(model_cfg, dict) else {}
    if not (_cfg_provider(cfg) == "anthropic" and _anthropic_cfg_base_url(cfg) == (base_url or "").strip().rstrip("/")):
        return _azure_anthropic_env_key({})
    return _azure_anthropic_env_key(cfg)


def anthropic_discovery_token(api_key: Optional[str], base_url: Optional[str]) -> Optional[str]:
    """Key for an Anthropic ``/v1/models`` read: the caller's, else at an Azure Foundry host the
    Foundry key (None when there is none: send nothing, #154242), else ``resolve_anthropic_token()``."""
    if (key := str(api_key or "").strip()) or not base_url_host_matches(str(base_url or ""), "azure.com"):
        from agent.anthropic_credentials import resolve_anthropic_token
        return key or resolve_anthropic_token() or ""
    return anthropic_foundry_key(_get_model_config(), str(base_url)) or None


def anthropic_catalog_route(model_cfg: dict[str, Any]) -> dict[str, Optional[str]]:
    """``base_url``/``api_key`` kwargs the Anthropic picker discovers with: ``model.*`` only when the
    configured provider is anthropic, so another provider's endpoint never reaches the probe."""
    if _models.normalize_provider(str(model_cfg.get("provider", "") or "")) != "anthropic":
        return {"base_url": None, "api_key": None}
    return {key: str(model_cfg.get(key, "") or "").strip() or None for key in ("base_url", "api_key")}


def anthropic_catalog_headers_identity(model_cfg: dict[str, Any]) -> str:
    """Catalog-cache identity part: every endpoint discovery may probe (the configured one, and the
    read-only pool key's own endpoint it falls back to) with the route ``extra_headers`` sent there
    (``anthropic-workspace-id`` picks the workspace). Read-only: deciding which endpoint wins would
    resolve OAuth tokens, which may refresh. The caller hashes it; never log it."""
    pool_key, pool_base = _models._resolve_anthropic_pool_catalog_credentials()
    endpoints = [anthropic_catalog_route(model_cfg)["base_url"]] + ([pool_base] if pool_key else [])
    routes = [(url, _config_mod.get_custom_provider_extra_headers(url or _ANTHROPIC_DEFAULT_BASE_URL)) for url in endpoints]
    return "anthropic_catalog_routes=" + json.dumps([pool_key, routes], sort_keys=True)


def _anthropic_env_runtime(requested_provider: str, model_cfg: dict[str, Any], target_model: str | None = None) -> dict[str, Any]:
    """Native Anthropic (Messages API) from env/auth store; ``model.base_url`` honoured only when
    the configured provider is anthropic (else a Codex endpoint would leak into Anthropic requests)."""
    base_url = _anthropic_cfg_base_url(model_cfg) or _ANTHROPIC_DEFAULT_BASE_URL
    declared, entry_key = _owned_url_credential(base_url, model_cfg, "anthropic")
    if declared:  # the URL's owner supplies the key; ANTHROPIC_API_KEY / Claude OAuth are another account's
        return _runtime("anthropic", "anthropic_messages", base_url, entry_key, source="config:providers",
                        requested_provider=requested_provider)
    # Microsoft Foundry endpoints reject Claude Code OAuth tokens, which resolve_anthropic_token()
    # would return first — use the env key directly.
    if base_url_host_matches(base_url, "azure.com"):
        token = _azure_anthropic_env_key(model_cfg)
        if not token:
            raise AuthError(_NO_AZURE_KEY)
    else:
        token = _anthropic_token_or_raise(model=target_model)
    return _runtime("anthropic", "anthropic_messages", base_url, token, source="env", requested_provider=requested_provider)


def _api_key_provider_runtime(provider, pconfig, requested_provider, model_cfg, target_model) -> dict[str, Any]:
    """Registry ``api_key`` providers (z.ai/GLM, Kimi, MiniMax, …) from env/config."""
    creds = resolve_api_key_provider_credentials(provider)
    # Actual Computer: a loopback model_cfg base_url selects the daemon's no-auth local API; inject
    # the placeholder BEFORE the usable-secret gate (mirrors the env-driven path).
    if provider == "actual" and not has_usable_secret(creds.get("api_key")):
        cfg_url = _config_base_url_for_provider(model_cfg, provider)
        if is_actual_local_base_url(normalize_actual_base_url(cfg_url or creds.get("base_url", "").rstrip("/"))):
            creds = {**creds, "api_key": ACTUAL_LOCAL_NOAUTH_PLACEHOLDER, "source": creds.get("source") or "local-offline"}
    # Honour model.base_url when the configured provider matches (e.g. api.minimaxi.com China endpoint).
    base_url = _actual_url(provider, _config_base_url_for_provider(model_cfg, provider) or creds.get("base_url", "").rstrip("/"))
    declared, entry_key = _owned_url_credential(base_url, model_cfg, provider)
    if declared:  # the URL's owner supplies the key; the built-in's env key is another account's
        creds = {**creds, "api_key": entry_key, "source": "config:providers"}
    # An explicitly selected API-key provider is authoritative: an empty key would defer failure
    # to the first request and make a later fallback look like a silent provider switch.
    if not has_usable_secret(creds.get("api_key")) and not (declared and entry_key):
        from hermes_cli.runtime_readiness import missing_credentials_suffix
        from hermes_cli.runtime_provider_missing_key import named_profile_key_hint
        hint = (f" Set {', '.join(pconfig.api_key_env_vars)}." if pconfig.api_key_env_vars else "") + missing_credentials_suffix(provider)
        hint += named_profile_key_hint(pconfig.api_key_env_vars)
        raise AuthError(f"No usable credentials found for provider '{provider}'.{hint}", provider=provider, code="missing_api_key")
    api_mode = _api_key_provider_api_mode(provider, model_cfg, creds.get("api_key", ""), base_url,
                                          target_model or model_cfg.get("default", ""), opencode_by_model=True)
    base_url = _finalize_base_url(provider, api_mode, base_url)
    api_key = _actual_local_key(provider, creds.get("api_key", ""), base_url)
    return _runtime(provider, api_mode, base_url, api_key, source=creds.get("source", "env"), requested_provider=requested_provider)


# ── the resolution ladder ──────────────────────────────────────────────────────────────────

_VERTEX_NAMES = ("vertex", "google-vertex", "vertex-ai", "gcp-vertex", "vertexai")
# Names ``_resolve_requested_shortcuts`` answers itself, so a same-named ``providers:`` entry never gets them.
_ENTRY_BYPASSING_NAMES = frozenset({"moa", "azure-foundry", *_VERTEX_NAMES})
_LOCAL_BYPASS_CLOUD_HOSTS = ("openrouter.ai", "anthropic.com", "openai.com")


def _raise_if_provider_disabled(requested_provider: str) -> None:
    """Honour ``providers.<name>.enabled: false`` for built-ins too (the custom lookup gate only
    covers custom blocks); a typed error lets the fallback chain advance."""
    full_cfg = load_config()
    provs_cfg = full_cfg.get("providers") if isinstance(full_cfg, dict) else None
    block = provs_cfg.get(requested_provider) if isinstance(provs_cfg, dict) else None
    if isinstance(block, dict) and not _config_mod.is_provider_enabled(block):
        raise ValueError(f"provider {requested_provider!r} is disabled in config "
                         f"(providers.{requested_provider}.enabled: false)")


def _raise_if_local_alias_missing_endpoint(requested_provider: str, explicit_base_url: Optional[str]) -> None:
    """A local-server alias (``ollama``, ``vllm`` — anything ``auth.resolve_provider`` maps to
    ``custom`` without a rung of its own) with NO endpoint configured anywhere would otherwise walk
    the whole ladder to the OpenRouter fallback and spend an unrelated cloud key there (#113703).
    Keyed on the ABSENCE of an endpoint, not on the alias name: ``/model <direct-alias>`` resolves
    the alias label with the alias endpoint as ``explicit_base_url`` and must keep working, which
    is why the name-keyed version was reverted (e9a54c48f2 / a9fabe43c4). Endpoint sources:
    explicit call base_url, ``CUSTOM_BASE_URL``, a trusted ``model.base_url``, or a
    ``providers.<alias>`` block carrying a ``base_url``. ``OPENROUTER_BASE_URL`` is never the
    alias endpoint, and an explicit api_key does not lift the guard — that key was meant for the
    alias's own server. ``llamacpp`` fails fast on its own managed-server rung."""
    requested_norm = (requested_provider or "").strip().lower()
    if (requested_norm in ("", "custom") or requested_norm in _LLAMACPP_ALIASES
            or not _resolves_to_custom(requested_norm)):
        return
    if str(explicit_base_url or "").strip() or get_secret_str("CUSTOM_BASE_URL", "").strip():
        return
    model_cfg = _get_model_config()
    if _config_base_url_trustworthy_for_bare_custom(str(model_cfg.get("base_url") or ""), _cfg_provider(model_cfg)):
        return
    if str((_get_named_custom_provider(requested_provider) or {}).get("base_url") or "").strip():
        return
    raise AuthError(
        f"provider '{requested_provider}' has no endpoint configured, so the request is not sent anywhere "
        f"(it would otherwise fall back to OpenRouter). Set providers.{requested_norm}.base_url or "
        "model.base_url in config.yaml.",
        provider=requested_provider,
        code="missing_base_url",
    )


def _resolve_vertex_runtime(requested_provider: str, target_model: str = "") -> dict[str, Any]:
    """Vertex AI (OAuth2). The credential *path* (GOOGLE_APPLICATION_CREDENTIALS) must never be
    treated as a static API key; a short-lived token is minted per call, and mid-session expiry is
    recovered on 401 by run_agent._try_refresh_vertex_client_credentials(). Under
    :func:`deferred_token_mint` the credentials are loaded (same failure copy) but the token is a
    callable minted on first use, so a process that only routes never exchanges a JWT.

    ``target_model`` selects the wire protocol and must be passed by every caller that has one:
    with it absent the model falls back to ``model.default``, so an explicit Claude target (a
    ``/model`` switch, a cron job, a gateway per-turn resolve) would otherwise be dispatched
    against whatever the config default happens to be."""
    # Vertex Model Garden hosts models from multiple publishers behind
    # one ``roles/aiplatform.user`` ADC surface: Google's own Gemini
    # family and Anthropic's Claude family (with more partner families
    # likely to follow). Each family has its own wire protocol on
    # Vertex — Gemini via the OpenAI-compat aggregator, Anthropic via
    # its native Messages API at ``publishers/anthropic/models/*:
    # rawPredict`` — but the auth path, project/region config, and
    # billing are all shared. Mirrors bedrock's dual-path dispatch:
    # one provider name, model-name-driven transport selection.
    from agent.anthropic_vertex_adapter import (
        build_anthropic_vertex_base_url,
        get_anthropic_vertex_config,
        has_anthropic_vertex_credentials,
        is_anthropic_vertex_model,
    )
    _model_default = str(target_model or _get_model_config().get("default") or "").strip()

    # Vertex Model Garden is multi-publisher, so the publisher is not
    # inferable from the model name — ``claude-opus-5-5`` and
    # ``gemini-3-pro`` are served by different publishers over different
    # wire protocols. ``is_anthropic_vertex_model`` therefore requires the
    # fully-qualified ``anthropic/<model>`` form, and a bare name silently
    # takes the Gemini aggregator path instead.
    #
    # Refuse it here rather than letting it become a 404. Previously the
    # design leaned on Vertex's own error ("publisher google — model
    # claude-opus-5-5 not found") to teach the user, but that only arrives
    # on the first real turn, names the wrong publisher, and reads like an
    # outage or a quota problem. Worse, the same missing prefix silently
    # changes deployment-time behaviour anywhere the prefix drives packaging
    # decisions, so the failure can surface as an unrelated ImportError
    # before any request is made.
    if _model_default and "/" not in _model_default:
        from hermes_cli.model_normalize import suggest_prefixed_model_id

        _suggestion = suggest_prefixed_model_id(requested_provider, _model_default)
        _hint = (
            f" Did you mean '{_suggestion}'?"
            if _suggestion
            else " Prefix it with the publisher, e.g. 'anthropic/claude-opus-5-5'"
            " for Claude or 'google/gemini-3-pro' for Gemini."
        )
        raise AuthError(
            f"model.default '{_model_default}' is missing its publisher prefix "
            f"and provider is 'vertex'. Vertex Model Garden serves multiple "
            f"publishers, so the publisher cannot be inferred from the model "
            f"name.{_hint}",
            provider="vertex",
        )

    if is_anthropic_vertex_model(_model_default):
        # Claude on Vertex → AnthropicVertex SDK → anthropic_messages path
        if not has_anthropic_vertex_credentials():
            raise AuthError(
                "Anthropic on Vertex AI credentials could not be resolved. "
                "Vertex uses OAuth2 (not a static API key): provide a "
                "service-account JSON via GOOGLE_APPLICATION_CREDENTIALS "
                "(or VERTEX_CREDENTIALS_PATH) in ~/.hermes/.env, or run "
                "'gcloud auth application-default login' for ADC. Set the "
                "GCP project/region under vertex: in config.yaml if they "
                "aren't embedded in the credentials. Anthropic models must "
                "ALSO be enabled in the Vertex Model Garden for your "
                "project (a one-time console click per model to accept "
                "Anthropic's TOS and start the Marketplace subscription)."
            )
        project_id, region = get_anthropic_vertex_config()
        if not project_id:
            raise AuthError(
                "Anthropic on Vertex AI: project_id resolution failed. "
                "Set VERTEX_PROJECT_ID (env) or vertex.project_id "
                "(config.yaml), or provide credentials with an embedded "
                "project_id."
            )
        # api_key is an opaque placeholder — the AnthropicVertex SDK mints its own
        # tokens from the credentials chain. It never goes on the wire but must be
        # non-empty for downstream code that treats presence as "auth resolved".
        return _runtime("vertex", "anthropic_messages", build_anthropic_vertex_base_url(project_id, region),
                        "vertex-adc", anthropic_api_key="vertex-adc", source="vertex-anthropic-oauth",
                        vertex_project_id=project_id, vertex_region=region,
                        vertex_anthropic=True,  # Signal for client-construction sites
                        requested_provider=requested_provider)

    # Gemini on Vertex → OpenAI-compat aggregator → chat_completions path
    from agent.vertex_adapter import get_vertex_base_url, get_vertex_config, vertex_access_token
    if _DEFER_TOKEN_MINT.get():
        token, base_url = vertex_access_token, get_vertex_base_url()
    else:
        token, base_url = get_vertex_config()
    if not token or not base_url:
        raise AuthError("Vertex AI credentials could not be resolved. Vertex uses OAuth2 (not a static API key): provide a "
                        "service-account JSON via GOOGLE_APPLICATION_CREDENTIALS (or VERTEX_CREDENTIALS_PATH) in ~/.hermes/.env, "
                        "or run 'gcloud auth application-default login' for ADC. Set the GCP project/region under vertex: in "
                        "config.yaml if they aren't embedded in the credentials. Run `hermes setup` to install Vertex support.")
    return _runtime("vertex", "chat_completions", base_url.rstrip("/"), token, source="vertex-oauth", requested_provider=requested_provider)


def _resolve_requested_shortcuts(requested_provider, explicit_api_key, explicit_base_url, target_model) -> Optional[dict[str, Any]]:
    """Providers decided on the REQUESTED name alone, before custom / pool / generic paths."""
    if requested_provider == "moa":
        return _runtime("moa", "chat_completions", "moa://local", "moa-virtual-provider", source="moa-virtual-provider",
                        requested_provider=requested_provider)
    # Azure Anthropic short-circuit: an explicit Azure endpoint with provider="anthropic" must
    # bypass _resolve_named_custom_runtime (which would yield custom/chat_completions/no key).
    eff_base = (explicit_base_url or "").strip()
    if requested_provider == "anthropic" and base_url_host_matches(eff_base, "azure.com"):
        # No key is an error, not "": callers fill an empty native-anthropic key with the OAuth token.
        if not (key := (explicit_api_key or "").strip() or _azure_anthropic_env_key({})):
            raise AuthError(_NO_AZURE_KEY)
        return _runtime("anthropic", "anthropic_messages", eff_base.rstrip("/"), key, source="azure-explicit",
                        requested_provider=requested_provider)
    # Azure Foundry resolves before the custom-runtime / pool / generic paths so its config is
    # always picked up from model.base_url + model.api_mode, with or without explicit_* args.
    if requested_provider == "azure-foundry":
        return _resolve_azure_foundry_runtime(requested_provider=requested_provider, model_cfg=_get_model_config(),
                                              explicit_api_key=explicit_api_key, explicit_base_url=explicit_base_url,
                                              target_model=target_model)
    if requested_provider in _VERTEX_NAMES:
        return _resolve_vertex_runtime(requested_provider, target_model)
    return None


def nous_welcome_selected(model: str, *, auto: bool = False) -> bool:
    """Preview the Nous endpoint without selecting, consuming or refreshing a pool key."""
    from hermes_cli.anon_auth import free_tier_route, has_free_tier_account, route_is_welcome_host

    if auto and not free_tier_route():
        return False
    override = _nous_inference_env_override()
    if override:
        return route_is_welcome_host(override)
    try:
        picked = choose_pool_key(_optional_runtime_pool("nous"), "nous", model=model, mode="choose")
    except (OSError, ValueError):
        return False
    if picked is not None:
        return route_is_welcome_host(_pool_entry_base_url(picked.entry))
    return auto or has_free_tier_account()


def uses_local_endpoint(model_cfg: dict[str, Any]) -> bool:
    """Whether this profile bypasses auto provider selection for a non-cloud endpoint."""
    url = str(model_cfg.get("base_url") or "").strip()
    return bool(url and _cfg_provider(model_cfg) in ("auto", "")
                and not any(base_url_host_matches(url, host) for host in _LOCAL_BYPASS_CLOUD_HOSTS))


def _local_endpoint_bypass(requested_provider: str, explicit_api_key, explicit_base_url) -> Optional[dict[str, Any]]:
    """provider "auto"/unset with a config base_url at a custom/local endpoint routes through the
    OpenAI-compatible resolver, so resolve_provider() cannot pick up an env ANTHROPIC/OPENAI key
    and send the request to a cloud API. Only non-cloud roots take the bypass; match on HOST, not
    substring, so a look-alike (api.anthropic.com.attacker.test) cannot leak a cloud credential."""
    if not uses_local_endpoint(_get_model_config()):
        return None
    return _openrouter_fallback(requested_provider, explicit_api_key, explicit_base_url)


def _tag(runtime: Optional[dict[str, Any]], requested_provider: str) -> Optional[dict[str, Any]]:
    """Stamp ``requested_provider`` on a runtime built by a collaborator that does not set it."""
    if runtime:
        runtime["requested_provider"] = requested_provider
    return runtime


def _named_custom_rung(requested_provider, explicit_api_key, explicit_base_url, target_model) -> Optional[dict[str, Any]]:
    """Rung 3: a configured named custom provider. Honours the ``model.openai_runtime`` opt-in like the
    pool path does for openai/openai-codex (codex resolves the provider from its own config by id)."""
    runtime = _resolve_named_custom_runtime(requested_provider=requested_provider, explicit_api_key=explicit_api_key,
                                            explicit_base_url=explicit_base_url, target_model=target_model)
    if runtime:
        runtime.setdefault("requested_provider", requested_provider)
    if runtime and runtime.get("provider") == "custom":
        runtime["api_mode"] = _maybe_apply_codex_app_server_runtime(
            provider="custom", api_mode=runtime.get("api_mode") or "chat_completions", model_cfg=_get_model_config(),
            requested_provider=requested_provider)
    return runtime


def _openrouter_fallback(requested_provider, explicit_api_key, explicit_base_url) -> dict[str, Any]:
    rt = _resolve_openrouter_runtime(requested_provider=requested_provider, explicit_api_key=explicit_api_key, explicit_base_url=explicit_base_url)
    return _tag(rt, requested_provider) or rt


def resolve_runtime_provider(*, requested: Optional[str] = None, explicit_api_key: Optional[str] = None,
                             explicit_base_url: Optional[str] = None, target_model: Optional[str] = None) -> dict[str, Any]:
    """Resolve runtime provider credentials for agent execution. Ladder (order is behavior — each
    rung returns or raises, else falls to the next):
      1. disabled-provider guard (``providers.<name>.enabled: false``)
      2. requested-name shortcuts: moa, anthropic@azure, azure-foundry, vertex
      3. named custom provider / llamacpp alias / bare-custom direct alias
      4. local-endpoint bypass (no explicit creds, config base_url at a non-cloud host)
      5. ``auth.resolve_provider`` → explicit --api-key/--base-url path
      6. credential pool (OpenRouter pool only without custom endpoint/override)
      7. OAuth specs (nous/codex/xai/qwen; "auto" swallows AuthError, logs, and stamps it on a
         keyless fallback as ``auth_error``) → minimax-oauth
         → external-process → anthropic env → bedrock → registry api_key providers
      8. OpenRouter / bare-custom fallback
      9. ``model.openai_runtime`` overlay (openai/openai-codex, named custom providers): rewrites the picked rung's
         api_mode to ``codex_app_server``; the rung's credential/endpoint is then not used
    target_model overrides model_cfg["default"] when computing provider-specific api_mode (e.g.
    OpenCode Zen/Go where different models route through different API surfaces)."""
    requested_provider = resolve_requested_provider(requested)
    if not _STORED_LOGINS_ONLY.get():
        from hermes_cli.left_core_migration import recover_for_provider
        recover_for_provider(requested_provider)  # a provider whose plugin left core: install it before resolving
    _raise_if_provider_disabled(requested_provider)
    # Same alias expansion the auxiliary client applies, so ``provider: openai`` means one thing on
    # every path (background review, curator, MoA slots, delegation) instead of "Unknown provider".
    # The pre-expansion name is what the codex_app_server overlay judges: ``openai`` is eligible,
    # the anonymous ``custom`` it expands to is not.
    requested_alias = requested_provider
    requested_provider, explicit_base_url = expand_direct_api_alias(requested_provider, explicit_base_url)
    _raise_if_local_alias_missing_endpoint(requested_provider, explicit_base_url)
    runtime = next(r for r in _ladder_rungs(requested_provider, explicit_api_key, explicit_base_url, target_model) if r)
    _raise_for_credentialless_bare_custom(requested_provider, runtime)
    # model.openai_runtime is applied ONCE, after the ladder: every rung (pool, OAuth store,
    # explicit --api-key/--base-url, env key) hardcodes the wire api_mode for openai/openai-codex,
    # so applying the opt-in inside one rung left the others on codex_responses (#115169).
    api_mode = _maybe_apply_codex_app_server_runtime(
        provider=runtime.get("provider", ""), api_mode=runtime.get("api_mode", ""), model_cfg=_get_model_config(),
        requested_provider=requested_alias)
    if api_mode != runtime.get("api_mode"):
        logger.info("model.openai_runtime=codex_app_server overrides the %s runtime (source=%s); its credential/endpoint "
                    "is not used — the app-server authenticates with its own login", runtime.get("provider"), runtime.get("source"))
    runtime["api_mode"] = api_mode
    from hermes_cli.runtime_provider_missing_key import raise_if_declared_key_missing
    raise_if_declared_key_missing(requested_provider, runtime, _get_model_config(), _FROZEN_RUNTIME_CONFIG.get(),
                                  explicit_api_key=explicit_api_key)
    return mark_launch_key(runtime, explicit_api_key)


def _raise_for_credentialless_bare_custom(requested_provider: str, runtime: dict[str, Any]) -> None:
    """Reject a bare ``custom`` placeholder request that fell through the whole ladder to the
    OpenRouter default endpoint with no credential. Every other custom rung (named entry, local
    bypass, pool, ``key_cmd``) yields a key, a callable or the ``no-key-required`` placeholder, so
    an EMPTY key on a ``custom`` runtime is exactly the dead shape that otherwise dies at agent
    construction as ``No LLM provider configured``. Keyed on the literal request, not the resolved
    shape: local aliases (``ollama``, ``vllm``) are resolved tolerantly by ``/model`` direct-alias
    switching, which supplies the alias endpoint AFTER this call and must not fail here. Typed
    ``AuthError`` so every caller's fallback chain (CLI, gateway, TUI, cron) still advances (#17929).
    """
    if requested_provider != "custom" or runtime.get("provider") != "custom" or runtime.get("api_key"):
        return
    raise AuthError(
        f"provider '{requested_provider}' resolved without credentials (no endpoint or API key configured). "
        "If this is a named custom provider, use its real name (see providers: in config.yaml).",
        provider=requested_provider,
        code="missing_api_key",
    )


def _require_selected_provider(provider, pconfig, explicit_api_key, explicit_base_url) -> None:
    """No rung resolved the named provider. Only a separately specified endpoint can still serve it."""
    from agent.auxiliary_unavailable import pool_billing_message, pool_cooldown_message
    from hermes_cli.route_identity import normalize_route_base_url
    from hermes_cli.runtime_readiness import missing_credentials_suffix

    url = normalize_route_base_url(explicit_base_url)
    # /model persists the provider's own endpoint; that alone is not a custom route.
    if url and (str(explicit_api_key or "").strip() or url != normalize_route_base_url(pconfig.inference_base_url)):
        return
    if cooldown := pool_cooldown_message(provider, rate_limited_only=True):
        raise AuthError(cooldown, provider=provider, code=MODEL_RATE_LIMITED_CODE)
    message = pool_billing_message(provider) or (
        f"No usable credentials for provider '{provider}'. Run `hermes auth add {provider}` to sign in."
        f"{missing_credentials_suffix(provider)}")
    raise AuthError(message, provider=provider, code="missing_credentials")


def _ladder_rungs(requested_provider, explicit_api_key, explicit_base_url, target_model):
    """Ladder rungs 2-8, yielded lazily so each is evaluated only when the previous one returned
    nothing. Unresolved named providers raise before the OpenRouter / bare-custom default."""
    yield _resolve_requested_shortcuts(requested_provider, explicit_api_key, explicit_base_url, target_model)
    yield _named_custom_rung(requested_provider, explicit_api_key, explicit_base_url, target_model)
    # If provider is "auto" (or unset) but config.yaml has an explicit base_url pointing at a custom/local
    # endpoint (e.g. Ollama at localhost:11434), route through the OpenAI-compatible resolver instead of
    # letting resolve_provider() pick up an ANTHROPIC_API_KEY or OPENAI_API_KEY from the environment and
    # send the request to a cloud API. Fixes #3846.
    if requested_provider == "auto" and not explicit_base_url and not explicit_api_key:
        yield _local_endpoint_bypass(requested_provider, explicit_api_key, explicit_base_url)
    provider = resolve_provider(requested_provider, explicit_api_key=explicit_api_key, explicit_base_url=explicit_base_url)
    model_cfg = _get_model_config()
    yield _resolve_explicit_runtime(provider=provider, requested_provider=requested_provider, model_cfg=model_cfg,
                                    explicit_api_key=explicit_api_key, explicit_base_url=explicit_base_url,
                                    target_model=target_model)
    yield _resolve_from_pool(provider, requested_provider, model_cfg, explicit_api_key, explicit_base_url, target_model)
    if _STORED_LOGINS_ONLY.get():
        raise AuthError(f"No stored login for '{provider}' is ready to use.", provider=provider, code="missing_credentials")
    swallowed_auth_error = None
    if provider in _OAUTH_RUNTIME_PROVIDERS:
        try:
            yield _resolve_oauth_runtime(provider, requested_provider, model_cfg, target_model)
        except AuthError as exc:
            # Auto-detected login with stale/revoked/benched credentials: fall through to the env-var
            # providers, but keep the error so a keyless fallback can still say what is wrong.
            if requested_provider != "auto":
                raise
            logger.info("%s; falling through to next provider.", _OAUTH_RUNTIME_PROVIDERS[provider].failure_msg)
            swallowed_auth_error = exc
    if provider == "minimax-oauth":
        yield _minimax_oauth_runtime(provider, requested_provider)
    if _is_external_process_provider(provider):
        yield _resolve_external_process_runtime(provider, requested_provider)
    if provider == "anthropic":
        yield _anthropic_env_runtime(requested_provider, model_cfg, target_model)
    if provider == "bedrock":
        yield _resolve_bedrock_runtime(requested_provider, model_cfg, target_model)
    pconfig = PROVIDER_REGISTRY.get(provider)
    if pconfig and pconfig.auth_type == "api_key":
        yield _api_key_provider_runtime(provider, pconfig, requested_provider, model_cfg, target_model)
    # An auto lookup can itself have selected the explicit model.provider from config.
    selected = requested_provider != "auto" or _cfg_provider(model_cfg) not in ("", "auto")
    if pconfig and selected and provider not in ("openrouter", "custom"):
        if swallowed_auth_error is not None:
            raise swallowed_auth_error
        _require_selected_provider(provider, pconfig, explicit_api_key, explicit_base_url)
    fallback = _openrouter_fallback(requested_provider, explicit_api_key, explicit_base_url)
    if swallowed_auth_error is not None and not fallback.get("api_key"):
        fallback["auth_error"] = swallowed_auth_error
    yield fallback


def _key_stored_for(provider: str, base_url: str, model: Optional[str]) -> tuple[str, list[PooledCredential]]:
    """``(key, rows)``: the API key stored for *provider* at *base_url*, and the rows entered for exactly that address.
    Without such rows, the first usable key entered for another path of its origin. The whole pool makes the pick, so
    its order, counters and removals stay the store's."""
    from hermes_cli.route_identity import normalize_route_base_url
    pool = _optional_runtime_pool(provider)
    rows = [row for row in pool.entries() if row.auth_type == "api_key" and row.base_url] if pool is not None else []
    exact = [row for row in rows if normalize_route_base_url(row.base_url) == normalize_route_base_url(base_url)]
    near = exact[:1] or [row for row in rows if same_base_url_origin(str(row.base_url), base_url)]
    picks = (choose_pool_key(pool, provider, model=model, endpoint_url=str(row.base_url)) for row in near)
    return next((pick.api_key for pick in picks if pick), ""), exact


def _openrouter_own_key(model: Optional[str]) -> str:
    """The key OpenRouter is used with at openrouter.ai: a stored login, else its environment key. No ``*_BASE_URL``
    is read: a mirror named there says nothing about whose key this is, and lets another vendor's OPENAI_API_KEY in."""
    from hermes_cli.config import get_env_value_prefer_dotenv
    if picked := choose_pool_key(_optional_runtime_pool("openrouter"), "openrouter", model=model):
        return picked.api_key
    legacy = str(get_env_value_prefer_dotenv("OPENAI_API_KEY") or "").strip()
    keys = (str(get_env_value_prefer_dotenv("OPENROUTER_API_KEY") or "").strip(), legacy if looks_like_openrouter_key(legacy) else "")
    return next((key for key in keys if has_usable_secret(key)), "")


def resolve_named_at_url(*, requested: Optional[str] = None, explicit_base_url: Optional[str] = None,
                         explicit_api_key: Optional[str] = None, target_model: Optional[str] = None) -> dict[str, Any]:
    """:func:`resolve_runtime_provider` for ``--provider X --base-url URL``: X's own key goes to URL, a key stored for
    that very address first. OpenRouter's and a sign-in's rungs take the endpoint from the login, so they dropped a
    typed one and the chat went to the official address. xAI's sign-in still does, on purpose: it never leaves x.ai
    (#28952). A key typed with it is resolved as before: the two sign-ins drop both (``--provider custom`` takes them).
    Without a usable key this raises, so the caller's fallback chain runs."""
    from agent.auxiliary_unavailable import pool_cooldown_message
    from hermes_cli.auth import _plugin_aliases
    name = resolve_requested_provider(requested)
    provider = _plugin_aliases().get(name, name)  # the ladder's own table: ``or``, ``minimax-oauth-io``
    for off in (name, provider):  # before any answer that is not the ladder's, which knows only the typed name
        _raise_if_provider_disabled(off)
    url, key, stored = str(explicit_base_url or "").rstrip("/"), explicit_api_key, []
    if not key:
        key, stored = _key_stored_for(provider, url, target_model)
        if not key and not stored and provider == "openrouter":
            key = _openrouter_own_key(target_model)
        elif not key and not stored and provider == "minimax-oauth":  # no pool: a rotated row goes back to its own address
            return {**resolve_runtime_provider(requested=requested, target_model=target_model), "base_url": url, "credential_pool": None}
    if not key and (stored or provider == "openrouter"):
        cooldown = pool_cooldown_message(provider, rate_limited_only=True, entries=stored or None)
        raise AuthError(cooldown or (
            f"No usable credentials for provider '{provider}' at the --base-url address. Run `hermes auth add {provider}` "
            "or pass --api-key."), provider=provider, code=MODEL_RATE_LIMITED_CODE if cooldown else "missing_credentials")
    runtime = resolve_runtime_provider(requested=requested, explicit_api_key=key or None, explicit_base_url=url,
                                       target_model=target_model)
    if not explicit_api_key:
        runtime["explicit_credential"] = False  # the endpoint's stored credential, not a launch key
    return runtime


def format_runtime_provider_error(error: Exception) -> str:
    return format_auth_error(error) if isinstance(error, AuthError) else str(error)


def resolve_runtime_with_fallback(config: Optional[dict[str, Any]], *, requested: Optional[str] = None,
                                  target_model: Optional[str] = None, explicit_base_url: Optional[str] = None,
                                  explicit_api_key: Optional[str] = None, resolve: Optional[Callable[..., dict[str, Any]]] = None,
                                  backups: Optional[Callable[[], Optional[dict[str, Any]]]] = None,
                                  ) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """``resolve_runtime_provider`` plus resolution-time fallback: ``(runtime, fallback_entry_or_None)``.

    Only an ``AuthError`` from the primary (missing/expired credentials, exhausted quota, cooled-down pool)
    walks ``get_fallback_chain(config)`` in order and returns the first entry that resolves — the single
    resolution-time walker shared by the gateway and oneshot. ``ValueError``/other errors are genuine
    misconfiguration (unknown ``--provider`` ...) and propagate unchanged, so a typo is never silently
    rerouted onto a provider the operator did not ask for. When every entry fails, the *primary* error is
    re-raised: a fallback entry's failure is not what the operator configured first (#81209). The entry's
    ``model`` is the model the caller must send. *resolve* resolves the primary only (:func:`resolve_named_at_url`).
    *backups*, asked only once the primary failed and *config* has no chain, returns another config whose chain is
    walked instead, each entry resolved in that config (its providers and keys): never the primary.
    """
    from hermes_cli.auth import AuthError, primary_failure_wording
    from hermes_cli.fallback_config import effective_runtime_provider, fallback_entry_runtime_kwargs, get_fallback_chain
    try:
        primary = (resolve or resolve_runtime_provider)(requested=requested, target_model=target_model,
                                           explicit_base_url=explicit_base_url, explicit_api_key=explicit_api_key)
        # Explicit URLs and OpenRouter can resolve to a URL without a usable key. With no
        # chain, leave the caller's endpoint-specific missing-key diagnostic intact.
        if not runtime_has_credentials(primary) and (get_fallback_chain(config) or (backups and backups())):
            provider = str(primary.get("provider") or requested or "auto")
            raise AuthError(f"No usable credentials for provider '{provider}'.", provider=provider, code="missing_credentials")
        return primary, None
    except AuthError as primary_exc:
        chain = get_fallback_chain(config)
        live = backups() if backups and not chain else None
        for entry in get_fallback_chain(live) if live else chain:
            provider = (entry.get("provider") or "").strip().lower()
            model = (entry.get("model") or "").strip()
            if not provider or not model:
                continue
            try:
                with frozen_runtime_config(live) if live else nullcontext():
                    runtime = resolve_runtime_provider(**fallback_entry_runtime_kwargs(entry))
            except AuthError as fb_exc:
                logger.debug("Fallback entry %s/%s failed: %s", provider, model, fb_exc)
                continue
            except Exception as fb_exc:
                # Not a credential problem: a mistyped provider/base_url must be visible, not silently skipped.
                logger.warning("Fallback entry %s/%s is misconfigured and was skipped: %s", provider, model, fb_exc)
                continue
            if not runtime_has_credentials(runtime):
                logger.debug("Skipping fallback %s/%s without usable credentials", provider, model)
                continue
            # Named custom entries resolve to the bare "custom" class; persist the configured identity (#98739).
            runtime["provider"] = effective_runtime_provider(entry, runtime)
            # A rate-limit/quota cap is transient (credentials are fine, re-auth cannot help); the log must not
            # mislabel it as an auth failure (#32790).
            logger.warning("Primary provider %s (%s). Falling back to %s/%s",
                           primary_failure_wording(primary_exc)[0], primary_exc, provider, model)
            # Carry the primary's failed login forward: if the backup then fails, the turn's copy must
            # lead with the re-login, not only the backup's error.
            from agent.primary_auth_fallback import RUNTIME_KEY, primary_auth_failure_from_exc
            if failure := primary_auth_failure_from_exc(primary_exc, resolve_requested_provider(requested),
                                                        runtime["provider"]):
                runtime[RUNTIME_KEY] = failure
            return runtime, entry
        raise primary_exc
