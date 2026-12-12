"""Credential routing and cache identity for API-key and endpoint-bound OAuth providers."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from agent.auxiliary_client import _ResolveRequest, _ResolveResult

logger = logging.getLogger("agent.auxiliary_client")


def _mode(provider, profile, runtime, *, base_url="", api_key=None, has_api_key=False):
    from agent.process_bootstrap import bound_oauth_credential_id
    from hermes_cli.config import load_config_readonly
    from hermes_cli.runtime_provider import endpoint_oauth_mode

    runtime_matches = runtime.get("provider") == provider
    pinned = runtime_matches and runtime.get("auth_mode") == "oauth" and bool(runtime.get("credential_id"))
    credential_id = runtime["credential_id"] if pinned else bound_oauth_credential_id(provider, api_key)
    if credential_id:
        if base_url and base_url.rstrip("/") != profile.oauth_base_url:
            return "refuse", ""
        return "oauth", credential_id
    if api_key:
        return "api_key", ""
    model = load_config_readonly().get("model")
    mode = endpoint_oauth_mode(provider, model if isinstance(model, dict) else {},
                               explicit_base_url=base_url, has_api_key=has_api_key)
    return mode, ""


def _resolve_oauth(req, profile, api_key):
    from agent import auxiliary_client as aux
    from hermes_cli.runtime_provider import PoolChoice, choose_pool_key, oauth_credential_pool

    explicit = aux._normalize_api_key(req.explicit_api_key)
    mode, credential_id = _mode(
        req.provider, profile, aux._normalize_main_runtime(req.main_runtime) if req.main_runtime else {},
        base_url=req.explicit_base_url or "", api_key=explicit, has_api_key=bool(api_key),
    )
    if mode == "refuse":
        return None, None
    if mode != "oauth":
        return None
    pool = oauth_credential_pool(aux.load_pool(req.provider), "oauth", credential_id=credential_id)
    if pool is None:
        return None, None
    if aux._aux_probe_active():
        picked = choose_pool_key(pool, req.provider, model=req.model, mode="choose")
    elif req.pool_choice is not None or credential_id:
        choice = req.pool_choice or PoolChoice(req.model)
        picked = choice.choose_oauth(pool, req.provider, req.model, profile.oauth_base_url)
    else:
        picked = choose_pool_key(pool, req.provider, model=req.model)
    if picked is None:
        return None, None
    model = aux._normalize_resolved_model(req.model or aux._get_aux_model_for_provider(req.provider), req.provider)
    headers = aux._endpoint_default_headers(profile.oauth_base_url, req.provider, is_vision=req.is_vision, xai=True)
    client = aux._create_openai_client(api_key=picked.api_key, base_url=profile.oauth_base_url,
                                      bound_oauth=profile, default_headers=headers or {})
    return aux._route_client(req, client, model)


def cached_pool(provider, base_url):
    from agent import auxiliary_client as aux
    from hermes_cli.auth import resolve_api_key_provider_credentials
    from hermes_cli.runtime_provider import oauth_credential_pool
    from providers import get_provider_profile

    normalized = aux._normalize_aux_provider(provider)
    pool = aux.pool_for_aux_provider(provider, normalized, lambda k: aux._load_pool_with_credentials(k, " (peek)"), base_url)
    profile = get_provider_profile(normalized)
    if pool and profile and profile.oauth_base_url:
        mode, _ = _mode(normalized, profile, {}, base_url=base_url or "", has_api_key=bool(
            resolve_api_key_provider_credentials(normalized).get("api_key")))
        return oauth_credential_pool(pool, "api_key") if mode == "api_key" else None
    return pool


def _resolve_api_key_branch(req: _ResolveRequest, pconfig: Any, resolve_creds: Callable) -> _ResolveResult:
    """PROVIDER_REGISTRY ``api_key`` providers (Anthropic via its own resolver), honouring explicit overrides."""
    from agent import auxiliary_client as aux

    provider = req.provider
    if provider == "anthropic":
        client, default_model = aux._try_anthropic(explicit_api_key=req.explicit_api_key,
                                               explicit_base_url=req.explicit_base_url, requested_model=req.model)
        return aux._route_or_warn(req, client, default_model,
                              "resolve_provider_client: anthropic requested but no Anthropic credentials found")
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    creds = resolve_creds(provider)
    api_key = str(creds.get("api_key", "")).strip()
    if profile and profile.oauth_base_url:
        routed = _resolve_oauth(req, profile, api_key)
        if routed is not None:
            return routed
    # Explicit api_key override (fallback_model / custom_providers entry) lets callers
    # authenticate where no built-in credential is registered for this alias.
    api_key = aux._normalize_api_key(req.explicit_api_key) or api_key
    raw_base_url = str(creds.get("base_url", "")).strip().rstrip("/") or pconfig.inference_base_url
    if req.explicit_base_url:
        raw_base_url = req.explicit_base_url.strip().rstrip("/")
    if req.pool_choice is not None and not req.explicit_api_key:
        picked = req.pool_choice.choose(req.original_provider, provider, req.model, raw_base_url)
        api_key = picked.api_key if picked is not None else api_key
    if provider == "actual":
        with contextlib.suppress(Exception):
            from hermes_cli.auth import (
                ACTUAL_LOCAL_NOAUTH_PLACEHOLDER, is_actual_local_base_url, normalize_actual_base_url
            )
            raw_base_url = normalize_actual_base_url(raw_base_url)
            if not api_key and is_actual_local_base_url(raw_base_url):
                api_key = ACTUAL_LOCAL_NOAUTH_PLACEHOLDER
    if not api_key:
        logger.debug("resolve_provider_client: provider %s has no API key configured (tried: %s)",
                     provider, ", ".join(pconfig.api_key_env_vars))
        return None, None
    base_url = aux._to_openai_base_url(raw_base_url)
    # Explicit base_url override: a fallback_model/custom_providers entry pointing a built-in name elsewhere.
    if req.explicit_base_url and provider != "actual":
        base_url = aux._to_openai_base_url(req.explicit_base_url.strip().rstrip("/"))
    final_model = aux._normalize_resolved_model(req.model or aux._get_aux_model_for_provider(provider), provider)
    # Consulted before the built-in OpenAI ladder so a registered native transport wins (#112384).
    profile_client = aux._api_key_profile_supplied_client(provider, api_key=api_key, base_url=base_url)
    if profile_client is not None:
        logger.debug("resolve_provider_client: %s native client from provider profile (%s)", provider, final_model)
        return aux._route_client(req, profile_client, final_model)
    headers = aux._endpoint_default_headers(base_url, provider, is_vision=req.is_vision, xai=True)
    client = aux._create_openai_client(api_key=api_key, base_url=base_url, **({"default_headers": headers} if headers else {}))
    from agent.provider_route_hooks import model_api_mode  # a Responses-only model: call_llm() streams responses
    profile = profile if final_model and not req.raw_codex else None
    if profile is not None and model_api_mode(profile, final_model) == "codex_responses":
        logger.debug("resolve_provider_client: %s model %s needs Responses API — wrapping", provider, final_model)
        client = aux.CodexAuxiliaryClient(client, final_model)
    # api_mode handling for any API-key provider (direct OpenAI + codex model) and Anthropic-wire
    # endpoints (api.kimi.com/coding, /anthropic gateways) without per-provider branches.
    client = aux._wrap_transport(req, client, final_model, raw_base_url, api_key)
    logger.debug("resolve_provider_client: %s (%s)", provider, final_model)
    return aux._route_client(req, client, final_model)


def _pool_credential_digest(pool: Any, entry: Any = None) -> str:
    """Secret-safe digest over the runtime key(s) backing the cache hint.

    When ``entry`` (the peeked selection) carries a key, only THAT key is digested: rotating a
    sibling account must not churn this entry's cached client. Otherwise every pool entry
    contributes, taken WITHOUT availability filters (``pool.entries()``, not ``peek()``): an entry
    benched by a per-model cooldown still counts, so a token rotated while the cooldown is active
    changes the digest too (#113022 point 5). Only the blake2b of the keys enters the cache key.
    """
    from agent.auxiliary_client import _pool_runtime_api_key

    keys = [k for k in (_pool_runtime_api_key(entry),) if k] if entry is not None else []
    if not keys:
        try:
            entries_fn = getattr(pool, "entries", None)
            entries = entries_fn() if callable(entries_fn) else []
        except Exception as exc:
            logger.debug("Auxiliary client: could not list pool entries for digest: %s", exc)
            return ""
        keys = sorted(k for k in (_pool_runtime_api_key(e) for e in entries or ()) if k)
    if not keys:
        return ""
    digest = hashlib.blake2b(digest_size=16)
    for key in keys:
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _pool_cache_hint(provider: str, *, main_runtime: Optional[dict[str, Any]] = None,
                     base_url: str | None = None, api_key: Any = None) -> str:
    """Return a cache discriminator that follows the pooled credential, not just its entry id.

    ``<provider>:<entry id>:<digest of that entry's key>`` when ``peek()`` names an entry,
    ``<provider>::<digest of every entry's key>`` when every entry is filtered out (cooldown)
    but keyed entries exist. A token rotated or
    refreshed by another process yields a new client instead of a 401 round trip on the cached
    one; the stale entry ages out through the non-closing FIFO cap (#113022).
    """
    from agent import auxiliary_client as aux
    from agent.credential_pool_plugin import main_pool_row, refresh_fence_state
    from hermes_cli.auth import resolve_api_key_provider_credentials
    from hermes_cli.runtime_provider import oauth_credential_pool
    from providers import get_provider_profile

    normalized = aux._normalize_aux_provider(provider)
    runtime = aux._normalize_main_runtime(main_runtime)
    if normalized == "auto":
        normalized = aux._normalize_aux_provider(runtime.get("provider") or aux._read_main_provider())
    if normalized in {"", "auto", "custom"}:
        return ""
    pool = aux._load_pool_with_credentials(normalized, " (cache hint)")
    if pool is None:
        return ""
    profile = get_provider_profile(normalized)
    mode = ""
    if profile and profile.oauth_base_url:
        mode, pinned_id = _mode(normalized, profile, runtime if provider == "auto" else {},
                                base_url=base_url or "", api_key=api_key,
                                has_api_key=bool(resolve_api_key_provider_credentials(normalized).get("api_key")))
        if mode == "oauth":
            scoped = oauth_credential_pool(pool, mode, credential_id=pinned_id)
            stamps = [(row.id, refresh_fence_state(row), (row.expires_at_ms or 0) <= time.time() * 1000)
                      for row in scoped.entries()] if scoped else []
            return f"{normalized}:oauth:{pinned_id}:{stamps}:{_pool_credential_digest(scoped)}"
        scoped = oauth_credential_pool(pool, mode)
        if scoped is None:
            return f"{normalized}:{mode}:empty"
        pool = scoped
    entry = main_pool_row(normalized, runtime, pool) or aux._peek_pool_entry(normalized, pool)
    digest = _pool_credential_digest(pool, entry)
    entry_id = str(getattr(entry, "id", "") or "").strip() if entry is not None else ""
    if not entry_id and not digest:
        return ""
    return f"{normalized}:{mode}:{entry_id}:{digest}" if mode else f"{normalized}:{entry_id}:{digest}"


