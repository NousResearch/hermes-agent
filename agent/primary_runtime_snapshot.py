"""The ``_primary_runtime`` snapshot: the route a fallback turn restores on the next turn.

Both builders (agent construction, and a deliberate model switch) record the custom entry that owns
the route's credential, resolved against the config the route runs on. Restoring scopes the
credential pool by that record, never by a live ``config.yaml`` lookup, so an entry edited or
removed mid-session can't hand the session another account's key.
"""

from __future__ import annotations

from typing import Any

from agent.custom_entry_pool import SNAPSHOT_OWNER_KEY, runtime_entry_owner
from hermes_cli.timeouts import get_provider_request_timeout


def explicit_credential_route(agent) -> bool:
    """Whether the route's credential is the caller's own key and no pool serves it: resolution sent
    that key and attached no pool, so a restore after a fallback must make the same choice rather than
    reselect a stored pool entry over it (#180741)."""
    return (str(getattr(agent, "credential_source", "") or "").strip().lower() == "explicit"
            and getattr(agent, "_credential_pool", None) is None)


def _snapshot_primary_runtime(agent):
    # Per-turn restoration snapshot: after a fallback, the next turn restores these so the
    # preferred model gets a fresh attempt.
    _cc = agent.context_compressor
    agent._primary_runtime = {
        "model": agent.model,
        "provider": agent.provider,
        "requested_provider": agent.requested_provider,
        SNAPSHOT_OWNER_KEY: runtime_entry_owner(agent.provider, agent.requested_provider, agent.base_url),
        "base_url": agent.base_url,
        "api_mode": agent.api_mode,
        "api_key": getattr(agent, "api_key", ""),
        "explicit_credential": explicit_credential_route(agent),
        "request_overrides": dict(getattr(agent, "request_overrides", {}) or {}),
        "client_kwargs": dict(agent._client_kwargs),
        "use_prompt_caching": agent._use_prompt_caching,
        "use_native_cache_layout": agent._use_native_cache_layout,
        # Without this, restore_primary_runtime keeps the fallback's re-resolved effort (e.g. none).
        "reasoning_config": dict(agent.reasoning_config) if getattr(agent, "reasoning_config", None) else None,
        "reasoning_echo_flag": getattr(agent, "_reasoning_echo_flag", False),
        # Engine state _try_activate_fallback() overwrites (getattr: plugin engines may lack them).
        "compressor_model": getattr(_cc, "model", agent.model),
        "compressor_base_url": getattr(_cc, "base_url", agent.base_url),
        "compressor_api_key": getattr(_cc, "api_key", ""),
        "compressor_provider": getattr(_cc, "provider", agent.provider),
        "compressor_context_length": _cc.context_length,
        "config_context_length": getattr(agent, "_config_context_length", None),
        "compressor_threshold_tokens": _cc.threshold_tokens,
    }
    if agent.api_mode == "anthropic_messages":
        agent._primary_runtime.update({
            "anthropic_api_key": agent._anthropic_api_key,
            "anthropic_base_url": agent._anthropic_base_url,
            "is_anthropic_oauth": agent._is_anthropic_oauth,
        })
        # Anthropic-on-Vertex needs project + region on the snapshot so
        # restore/rebuild sites can reconstruct the AnthropicVertex client
        # without re-reading config.yaml or credentials. Same reason bedrock
        # stashes ``_bedrock_region`` — the rebuild path is turn-hot and
        # should not hit disk. Guarded above by
        # ``api_mode == "anthropic_messages"``, so ``provider == "vertex"``
        # here unambiguously means the Claude-on-Vertex dispatch (Gemini
        # on Vertex uses ``chat_completions`` and never reaches this branch).
        if agent.provider == "vertex":
            agent._primary_runtime.update({
                "vertex_project_id": getattr(agent, "_vertex_project_id", None),
                "vertex_region": getattr(agent, "_vertex_region", None),
            })


def live_pool_entry(agent, rt: dict[str, Any]) -> Any:
    """The pool entry the primary holds now when a rotation replaced ``rt``'s key since the snapshot
    was taken; None when nothing rotated or the bound pool is not the primary's. A custom route's
    pool is matched against the owner the snapshot saved, never the live config, so an entry edited
    or removed after the rotation doesn't resend the rotated-out key."""
    if rt.get("explicit_credential"):
        return None  # the route's own key: no pool entry of it to carry across a rebuild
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


def _build_primary_runtime_snapshot(agent, api_mode) -> dict[str, Any]:
    """The ``_primary_runtime`` record that persists a switch across turns."""
    cc = getattr(agent, "context_compressor", None) or None
    rt = {
        "model": agent.model,
        "provider": agent.provider,
        "requested_provider": agent.requested_provider,
        SNAPSHOT_OWNER_KEY: runtime_entry_owner(agent.provider, agent.requested_provider, agent.base_url),
        "base_url": agent.base_url,
        "api_mode": agent.api_mode,
        "api_key": getattr(agent, "api_key", ""),
        "client_kwargs": dict(agent._client_kwargs),
        "use_prompt_caching": agent._use_prompt_caching,
        "use_native_cache_layout": agent._use_native_cache_layout,
        # Provenance rides with the route: a provider switch resets it (that key is resolved from
        # config), a same-provider re-pick keeps the session's own.
        "explicit_credential": explicit_credential_route(agent),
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
        "config_context_length": getattr(agent, "_config_context_length", None),
        "compressor_api_mode": getattr(cc, "api_mode", agent.api_mode),
        "compressor_threshold_tokens": cc.threshold_tokens if cc else 0,
    }
    if api_mode == "anthropic_messages":
        rt.update({
            "anthropic_api_key": agent._anthropic_api_key,
            "anthropic_base_url": agent._anthropic_base_url,
            "is_anthropic_oauth": agent._is_anthropic_oauth,
        })
        # Anthropic-on-Vertex: stash project + region so restore/rebuild
        # can reconstruct AnthropicVertex without re-reading config.yaml.
        # Guarded above by ``api_mode == "anthropic_messages"``, so
        # ``provider == "vertex"`` here can only mean Claude-on-Vertex.
        # Written into ``rt``, not ``agent._primary_runtime``: the caller
        # REPLACES the snapshot with this return value, so mutating the old
        # one here would drop both fields.
        if agent.provider == "vertex":
            rt.update({
                "vertex_project_id": getattr(agent, "_vertex_project_id", None),
                "vertex_region": getattr(agent, "_vertex_region", None),
            })
    return rt


def _build_anthropic_client_from_runtime(agent, rt: dict[str, Any]) -> None:
    """Rebuild the Anthropic client from a ``_primary_runtime`` snapshot.

    Both rebuild paths — ``try_recover_primary_transport`` and
    ``restore_primary_runtime`` — reach it via ``_rebuild_primary_client``, so
    the vertex dispatch below must stay in this function rather than at either
    call site. Bedrock never gets here: ``_rebuild_primary_client`` routes it to
    ``bind_bedrock_runtime`` first.
    """
    agent._anthropic_api_key = rt["anthropic_api_key"]
    agent._anthropic_base_url = rt["anthropic_base_url"]
    agent._is_anthropic_oauth = rt["is_anthropic_oauth"]
    # Anthropic-on-Vertex uses the shared ``vertex`` provider — the
    # dispatch to AnthropicVertex vs. the OpenAI-compat Gemini path is
    # decided at runtime-resolution time by ``is_anthropic_vertex_model``.
    # Inside this ``anthropic_messages`` path, ``provider=="vertex"``
    # is unambiguous: it means Claude-on-Vertex.
    if agent.provider == "vertex":
        from agent.anthropic_vertex_adapter import build_anthropic_vertex_client
        agent._vertex_project_id = rt.get("vertex_project_id")
        agent._vertex_region = rt.get("vertex_region") or "global"
        agent._anthropic_client = build_anthropic_vertex_client(
            agent._vertex_project_id, agent._vertex_region,
            timeout=get_provider_request_timeout(agent.provider, agent.model),
        )
    else:
        from agent.anthropic_adapter import build_anthropic_client
        agent._anthropic_client = build_anthropic_client(
            rt["anthropic_api_key"], rt["anthropic_base_url"], requested_provider=agent.requested_provider,
            timeout=get_provider_request_timeout(agent.provider, agent.model), provider=agent.provider,
        )
    agent.client = None
