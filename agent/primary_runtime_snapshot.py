"""The ``_primary_runtime`` snapshot: the route a fallback turn restores on the next turn.

Both builders (agent construction, and a deliberate model switch) record the custom entry that owns
the route's credential, resolved against the config the route runs on. Restoring scopes the
credential pool by that record, never by a live ``config.yaml`` lookup, so an entry edited or
removed mid-session can't hand the session another account's key.
"""

from __future__ import annotations

from typing import Any, Optional

from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, runtime_entry_owner


def _agent_owner_provider(agent) -> Optional[str]:
    """Durable owning ``providers.<key>`` for *agent*: active non-``custom:*`` pool slug,
    else the matching pinned ``codex_model_provider`` id."""
    from agent.credential_pool import CUSTOM_POOL_PREFIX
    pool_prov = str(getattr(getattr(agent, "_credential_pool", None), "provider", None) or "").strip()
    if pool_prov and not pool_prov.lower().startswith(CUSTOM_POOL_PREFIX):
        return pool_prov
    pin = getattr(agent, "_codex_model_provider_pin", None)
    req = str(getattr(agent, "requested_provider", None) or getattr(agent, "provider", None) or "").strip().lower()
    if isinstance(pin, tuple) and len(pin) == 2 and pin[0] == req and isinstance(pin[1], str) and pin[1].strip():
        return pin[1].strip()
    return None


def primary_explicit_route_api_key(agent, rt: dict[str, Any] | None = None) -> bool:
    """Whether the primary route snapshot *rt* owns an explicit launch/alias api_key."""
    if isinstance(rt, dict) and "explicit_route_api_key" in rt:
        return bool(rt["explicit_route_api_key"])
    return bool(getattr(agent, "_pinned_route_api_key", False))


def _snapshot_primary_runtime(agent):
    # Per-turn restoration snapshot: after a fallback, the next turn restores these so the
    # preferred model gets a fresh attempt.
    _cc = agent.context_compressor
    agent._fallback_custom_owner = None
    agent._primary_runtime = {
        "model": agent.model,
        "provider": agent.provider,
        "requested_provider": agent.requested_provider,
        "codex_model_provider_pin": getattr(agent, "_codex_model_provider_pin", None),
        SNAPSHOT_OWNER_KEY: runtime_entry_owner(
            agent.provider, agent.requested_provider, agent.base_url,
            api_mode=agent.api_mode,
            pool_provider=_agent_owner_provider(agent),
        ),
        "base_url": agent.base_url,
        "api_mode": agent.api_mode,
        "api_key": getattr(agent, "api_key", ""),
        "has_credential_pool": getattr(agent, "_credential_pool", None) is not None,
        "explicit_route_api_key": bool(getattr(agent, "_pinned_route_api_key", False)),
        "request_overrides": dict(getattr(agent, "request_overrides", {}) or {}),
        "client_kwargs": dict(agent._client_kwargs),
        "use_prompt_caching": agent._use_prompt_caching,
        "use_native_cache_layout": agent._use_native_cache_layout,
        "reasoning_echo_flag": getattr(agent, "_reasoning_echo_flag", False),
        # Engine state _try_activate_fallback() overwrites (getattr: plugin engines may lack them).
        "compressor_model": getattr(_cc, "model", agent.model),
        "compressor_base_url": getattr(_cc, "base_url", agent.base_url),
        "compressor_api_key": getattr(_cc, "api_key", ""),
        "compressor_provider": getattr(_cc, "provider", agent.provider),
        "compressor_context_length": _cc.context_length,
        "compressor_threshold_tokens": _cc.threshold_tokens,
    }
    if agent.api_mode == "anthropic_messages":
        agent._primary_runtime.update({
            "anthropic_api_key": agent._anthropic_api_key,
            "anthropic_base_url": agent._anthropic_base_url,
            "is_anthropic_oauth": agent._is_anthropic_oauth,
        })


def live_pool_entry(agent, rt: dict[str, Any]) -> Any:
    """The pool entry the primary holds now when a rotation replaced ``rt``'s key since the snapshot
    was taken; None when nothing rotated or the bound pool is not the primary's. A custom route's
    pool is matched against the owner the snapshot saved, never the live config, so an entry edited
    or removed after the rotation doesn't resend the rotated-out key."""
    pool, entry_id = getattr(agent, "_credential_pool", None), getattr(agent, "_credential_pool_entry_id", None)
    if pool is None or not entry_id or getattr(agent, "api_key", None) == rt.get("api_key"):
        return None
    from agent.credential_pool import _pool_keys_for_custom_entry, credential_pool_matches_provider
    if owner := rt.get(SNAPSHOT_OWNER_KEY):
        if str(getattr(pool, "provider", "") or "").strip().lower() not in _pool_keys_for_custom_entry(owner["name"], owner):
            return None
    elif not credential_pool_matches_provider(pool, rt.get("provider"), base_url=rt.get("base_url")):
        return None
    return next((e for e in pool.entries() if getattr(e, "id", None) == entry_id), None)


def _build_primary_runtime_snapshot(agent, api_mode, *, explicit_route_api_key: bool | None = None) -> dict[str, Any]:
    """The ``_primary_runtime`` record that persists a switch across turns."""
    cc = getattr(agent, "context_compressor", None) or None
    rt = {
        "model": agent.model,
        "provider": agent.provider,
        "requested_provider": agent.requested_provider,
        "codex_model_provider_pin": getattr(agent, "_codex_model_provider_pin", None),
        SNAPSHOT_OWNER_KEY: runtime_entry_owner(
            agent.provider, agent.requested_provider, agent.base_url,
            api_mode=agent.api_mode,
            pool_provider=_agent_owner_provider(agent),
        ),
        "base_url": agent.base_url,
        "api_mode": agent.api_mode,
        "api_key": getattr(agent, "api_key", ""),
        "has_credential_pool": getattr(agent, "_credential_pool", None) is not None,
        "explicit_route_api_key": bool(
            getattr(agent, "_pinned_route_api_key", False) if explicit_route_api_key is None else explicit_route_api_key
        ),
        "client_kwargs": dict(agent._client_kwargs),
        "use_prompt_caching": agent._use_prompt_caching,
        "use_native_cache_layout": agent._use_native_cache_layout,
        "reasoning_config": dict(agent.reasoning_config) if getattr(agent, "reasoning_config", None) else None,
        "reasoning_echo_flag": getattr(agent, "_reasoning_echo_flag", False),
        # Overrides must travel with the switched-to identity or a later recovery/restore resurrects
        # PRE-switch overrides from the stale init snapshot.
        # See #75091.
        "request_overrides": dict(getattr(agent, "request_overrides", {}) or {}),
        "runtime_capabilities": dict(getattr(agent, "runtime_capabilities", {}) or {}),
        "compressor_model": getattr(cc, "model", agent.model),
        "compressor_base_url": getattr(cc, "base_url", agent.base_url),
        "compressor_api_key": getattr(cc, "api_key", ""),
        "compressor_provider": getattr(cc, "provider", agent.provider),
        "compressor_context_length": cc.context_length if cc else 0,
        "compressor_api_mode": getattr(cc, "api_mode", agent.api_mode),
        "compressor_threshold_tokens": cc.threshold_tokens if cc else 0,
    }
    if api_mode == "anthropic_messages":
        rt.update({
            "anthropic_api_key": agent._anthropic_api_key,
            "anthropic_base_url": agent._anthropic_base_url,
            "is_anthropic_oauth": agent._is_anthropic_oauth,
        })
    return rt
