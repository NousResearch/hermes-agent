"""Bind a provider route onto a live agent in place, and put the primary route back.

``bind_route_entry`` is the fallback chain's swap (client, pool, compressor, reasoning,
extra_body) shared with per-turn routes such as the voice-chat model; ``reinstall_primary_runtime``
is the inverse that ``restore_primary_runtime`` runs once its gates pass.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, NamedTuple, Optional, Tuple

from utils import base_url_host_matches

logger = logging.getLogger(__name__)


def _notify_route_change(agent: Any) -> None:
    """Tell a live observer (a delegated child relay) which route is now serving. Observers are
    display-only: a broken callback must never affect the route, and its exception text is not logged."""
    callback = getattr(agent, "route_change_callback", None)
    if not callable(callback):
        return
    try:
        callback(model=agent.model, provider=agent.provider)
    except Exception:
        logger.warning("Route change callback failed")


class RouteEntryClient(NamedTuple):
    """What the fallback swap builds for an entry. ``client`` is None when the provider has no
    usable client; ``model`` is normalized for the provider (a MoA entry keeps its preset name)."""

    client: Any
    model: str
    api_mode_explicit: bool
    api_mode: str
    pool_choice: Any = None  # hermes_cli.runtime_provider.PoolChoice: the pool entry whose key the client carries


def resolve_route_entry_client(entry: dict[str, Any], provider: str, model: str, *,
                               raw_codex: bool = True) -> RouteEntryClient:
    """The client :func:`bind_route_entry` binds for ``entry``, shared with ``hermes fallback check
    --live`` so a readiness probe talks to exactly what the swap would. ``raw_codex=False`` returns
    the chat-completions adapter for Codex/Responses providers. A registry API-key provider's key
    comes from its credential pool the way a direct pick takes it; the pool is not touched until the
    caller commits ``pool_choice``."""
    from agent.auxiliary_client import resolve_provider_client
    from agent.chat_completion_helpers import _fallback_api_mode_hint
    from hermes_cli.fallback_config import resolve_entry_api_key
    from hermes_cli.runtime_provider import PoolChoice
    # Pass the entry's base_url/api_key so custom endpoints (Ollama Cloud) resolve instead
    # of falling through to OpenRouter defaults.
    base_url_hint = (entry.get("base_url") or "").strip() or None
    api_key_hint = resolve_entry_api_key(entry)
    api_mode_explicit, api_mode = _fallback_api_mode_hint(entry, provider, base_url_hint)
    # Ollama Cloud: OLLAMA_API_KEY from env when the entry has no key. Host match, not
    # substring — GHSA-76xc-57q6-vm5m.
    if base_url_hint and base_url_host_matches(base_url_hint, "ollama.com") and not api_key_hint:
        from agent.secret_scope import get_secret
        api_key_hint = get_secret("OLLAMA_API_KEY") or None
    choice = PoolChoice(model) if provider != "moa" else None  # MoA keys stay with the preset's own resolution
    client, _resolved_model = resolve_provider_client(
        provider, model=model, raw_codex=raw_codex, explicit_base_url=base_url_hint, explicit_api_key=api_key_hint,
        api_mode=api_mode, pool_choice=choice)
    if client is not None and provider != "moa":
        try:
            from hermes_cli.model_normalize import normalize_model_for_provider, strip_ollama_prefix
            model = normalize_model_for_provider(strip_ollama_prefix(model, str(client.base_url)), provider)
        except Exception as norm_err:  # health: allow BLE001 -- a bad catalog entry keeps the raw id
            logger.warning("Could not normalize fallback model %r for provider %r: %s", model, provider, norm_err)
    return RouteEntryClient(client, model, api_mode_explicit, api_mode, choice if client is not None else None)


def bind_route_entry(agent: Any, entry: dict[str, Any], provider: str, model: str, *,
                     commit_pool_choice: bool = True) -> Optional[tuple[str, str]]:
    """Swap ``agent`` onto ``entry`` (a fallback-chain-shaped dict). Returns ``(old_model,
    old_provider)``, or None when the provider has no usable client. Sets ``_fallback_activated``
    so the next turn's ``restore_primary_runtime`` reverts it; raises on a failed swap.
    ``commit_pool_choice=False`` leaves the pool's pick uncounted in ``agent._route_pool_choice``
    for a caller that may still refuse the route (it calls ``.commit()`` once it keeps it)."""
    from agent.chat_completion_helpers import (
        _fallback_api_mode_resolved, _rebind_fallback_credential_pool,
        _reresolve_fallback_reasoning_config, _rescope_fallback_extra_body, _update_fallback_context_compressor,
    )
    # raw_codex=True: the main agent needs direct responses.stream() access for Codex providers.
    route = resolve_route_entry_client(entry, provider, model)
    client, model, api_mode_explicit, api_mode = route.client, route.model, route.api_mode_explicit, route.api_mode
    if client is None:
        return None
    if provider == "moa":
        # A MoA entry means the preset itself, exactly like ``provider: moa`` in config. The client
        # is the preset's aggregator and only proves the preset resolves; bind the facade with the
        # same pins every other MoA build site uses (#112525, #112623).
        base_url, api_mode = "moa://local", "chat_completions"
    else:
        base_url = str(client.base_url)
        from hermes_cli.providers import is_actual_route
        if is_actual_route(provider, base_url):
            api_mode = "chat_completions"
        elif not api_mode_explicit and api_mode == "chat_completions":
            api_mode = _fallback_api_mode_resolved(agent, provider, model, base_url)

    from agent.route_verdicts import reset_route_verdicts, save_primary_route_verdicts
    save_primary_route_verdicts(agent)  # before the swap: stamped with the endpoint that earned them
    old_model, old_provider, old_base_url = agent.model, agent.provider, agent.base_url
    old_client = getattr(agent, "client", None)
    pre_swap = None if getattr(agent, "_fallback_activated", False) else _capture_pre_swap_route(agent)
    _record_session_reasoning(agent)
    # Remember an explicitly configured key so the pre-request Anthropic refresh does not replace it.
    from hermes_cli.fallback_config import resolve_entry_api_key
    agent._explicit_route_api_key = resolve_entry_api_key(entry) or None
    agent._explicit_route_entry = entry  # its key_env is re-read on refresh, so a rotated key follows
    # Clear the per-config context_length override so the new model's own context window is
    # resolved instead of the previous model's stale value (#22387).
    from agent.agent_init import set_config_context_length
    set_config_context_length(agent, None)
    agent.model, agent.provider, agent.requested_provider = model, provider, provider
    agent.base_url, agent.api_mode = base_url, api_mode
    # reasoning_content echo opt-in travels with the active provider; restore_primary_runtime reverts it.
    agent._reasoning_echo_flag = bool(entry.get("reasoning_echo", False))
    if hasattr(agent, "_transport_cache"):
        agent._transport_cache.clear()
    reset_route_verdicts(agent)

    choice = agent._route_pool_choice = route.pool_choice
    try:
        _rebind_fallback_credential_pool(agent, provider, model, choice.pool if choice is not None else None)
        if provider == "moa":
            from agent.moa_loop import bind_moa_runtime
            bind_moa_runtime(agent, model, retire_previous=False)
        else:
            from agent.client_lifecycle import _swap_fallback_clients
            _swap_fallback_clients(agent, client, provider, model, base_url, api_mode)
    except Exception:
        if pre_swap is not None:
            _undo_failed_install(agent, pre_swap)
        raise
    # Only once the fallback client is installed: ``try_recover_primary_transport`` skips an
    # "active" fallback, so a failed install must leave the primary's deferred rebuild owed.
    agent._fallback_activated = True
    from agent.moa_accounting import retire_moa_facade
    retire_moa_facade(agent, old_client, getattr(agent, "client", None), model=old_model)

    from agent.agent_runtime_helpers import sync_credential_pool_entry_id
    sync_credential_pool_entry_id(agent)

    agent._use_prompt_caching, agent._use_native_cache_layout = agent._anthropic_prompt_cache_policy(
        provider=provider, base_url=base_url, api_mode=api_mode, model=model)
    agent._ensure_lmstudio_runtime_loaded()  # LM Studio: preload before probing context length
    _update_fallback_context_compressor(agent)
    _reresolve_fallback_reasoning_config(agent)
    agent._fallback_reasoning = (getattr(agent, "reasoning_config", None),)
    _rescope_fallback_extra_body(agent, old_model, old_provider, old_base_url)
    if commit_pool_choice and choice is not None:
        choice.commit()
    _notify_route_change(agent)
    return old_model, old_provider


# Set by ``bind_route_entry`` before the client install and not covered by the route snapshot.
_INSTALL_ROLLBACK_FIELDS = (
    "_explicit_route_api_key", "_explicit_route_entry", "_config_context_length", "_reasoning_echo_flag",
    "_route_pool_choice", "_credential_pool", "_credential_pool_entry_id",
)


def _capture_pre_swap_route(agent: Any) -> Optional[dict[str, Any]]:
    """The live route a fallback install leaves (not the startup ``_primary_runtime``: a pool
    rotation since then moved the key), or None when it cannot be recorded."""
    from agent.primary_runtime_snapshot import _build_primary_runtime_snapshot
    from agent.route_verdicts import ROUTE_VERDICT_FIELDS
    try:
        snapshot = _build_primary_runtime_snapshot(agent, agent.api_mode)
    except Exception:  # health: allow BLE001 -- no record only loses the rollback, never the bind
        logger.debug("Could not record the pre-swap route", exc_info=True)
        return None
    fields = (*_INSTALL_ROLLBACK_FIELDS, *ROUTE_VERDICT_FIELDS)
    return {"snapshot": snapshot, "fields": {name: getattr(agent, name, None) for name in fields}}


def _undo_failed_install(agent: Any, pre_swap: dict[str, Any]) -> None:
    """Put an agent whose fallback install failed back on the route it left, unmarked, so the
    turn's deferred primary rebuild still runs on one consistent route. If that route cannot be
    reinstalled either, mark the fallback active: the next turn's ``restore_primary_runtime``
    then reverts the half-swapped route, as it did before."""
    try:
        reinstall_runtime_snapshot(agent, pre_swap["snapshot"])
    except Exception:  # health: allow BLE001 -- any reinstall failure keeps the next-turn restore
        logger.warning("Could not reinstall the route a failed fallback install left", exc_info=True)
        agent._fallback_activated = True
        return
    for name, value in pre_swap["fields"].items():
        setattr(agent, name, value)


def _is_swap_effort(agent: Any, effort: Any) -> bool:
    """Whether ``effort`` is still the object a fallback swap set. Compared by identity: a user who picks the
    backup's own level, or a gateway re-applying the session's, has set a new object of equal value."""
    bound = getattr(agent, "_fallback_reasoning", None)
    return isinstance(bound, tuple) and effort is bound[0]


def _record_session_reasoning(agent: Any) -> None:
    """Keep the session's effort for the restore as a swap leaves it: the live one, or the one a voice turn
    has set aside. An effort an earlier swap set is not the session's."""
    voice, primary = getattr(agent, "_voice_route_state", None), getattr(agent, "_primary_runtime", None)
    effort = voice["reasoning_config"] if isinstance(voice, dict) else getattr(agent, "reasoning_config", None)
    if isinstance(primary, dict) and not _is_swap_effort(agent, effort):
        primary["reasoning_config"] = copy.deepcopy(effort)


def reasoning_after_restore(agent: Any, rt: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The effort ``agent`` runs with once the primary ``rt`` is back: the recorded one, unless another was set
    while the fallback was serving."""
    live = getattr(agent, "reasoning_config", None)
    swap_recorded = isinstance(getattr(agent, "_fallback_reasoning", None), tuple)
    if "reasoning_config" not in rt or (swap_recorded and not _is_swap_effort(agent, live)):
        return live
    return copy.deepcopy(rt["reasoning_config"])


def _rebind_primary_credential_pool(agent, primary_provider, primary_model, matches_primary, load_primary_pool, prefetched_pool, prefetched,
                                    explicit_credential: bool = False) -> None:
    """Rebind and re-select the primary credential pool after a fallback turn. A cross-provider
    fallback attaches its own pool, which would trip the provider-mismatch guard on the next
    401/429: reload the primary pool, else clear it. The snapshot api_key may be stale after rotation;
    re-select the best entry serving the snapshot's base_url, else keep the snapshot key (as rotation does).
    A primary whose credential was explicit sent no pool at startup, so a fallback's pool (same provider
    or not) is dropped and the snapshot's own key stays (#180741)."""
    if explicit_credential:
        # Never let a fallback's stored account replace the key the session was started with; keep the
        # provenance a later same-route switch reads, which a one-turn switch had cleared.
        agent.credential_source = "explicit"
        agent._credential_pool = agent._credential_pool_entry_id = None
        return
    pool = getattr(agent, "_credential_pool", None)
    pool_provider = str(getattr(pool, "provider", "") or "").strip().lower()
    if pool is not None and pool_provider and not matches_primary(pool):
        agent._credential_pool = None
        agent._credential_pool_entry_id = None
        try:
            # Reuse the pool the reset-aware gate already loaded (avoids a second auth.json read).
            agent._credential_pool = prefetched_pool if prefetched else load_primary_pool()
        except Exception as exc:
            logger.warning(
                "Restore could not reload primary credential pool for %s: %s", primary_provider, exc
            )
    agent._credential_pool_entry_id = None
    pool = getattr(agent, "_credential_pool", None)
    entry = pool.select(model=primary_model or None, endpoint_url=getattr(agent, "base_url", None) or None) if pool is not None and pool.has_available(model=primary_model or None) else None
    if entry is None or not (getattr(entry, "runtime_api_key", None) or getattr(entry, "access_token", "")):
        return
    if matches_primary(entry):
        # ``_swap_credential`` rebuilds the OpenAI/Anthropic client, reapplies base-url-scoped headers, and
        # carries the accumulated base_url / OAuth-detection fixes (#33163).
        agent._swap_credential(entry)
        logger.info(
            "Restore re-selected pool entry %s (%s)",
            getattr(entry, "id", "?"), getattr(entry, "label", "?"),
        )
    else:
        logger.info(
            "Restore skipped pool entry %s (%s): provider %s does not match primary provider %s",
            getattr(entry, "id", "?"), getattr(entry, "label", "?"),
            str(getattr(entry, "provider", "") or "").strip().lower() or "?",
            primary_provider or "?",
        )


def reinstall_runtime_snapshot(agent: Any, rt: dict[str, Any]) -> None:
    """Put ``agent`` on the runtime recorded in ``rt`` (a ``_primary_runtime``-shaped snapshot):
    identity, client, caching flags, compressor, reasoning and prompt identity. Credential pool
    and fallback bookkeeping are the caller's. Raises on failure."""
    from agent.agent_runtime_helpers import (
        _apply_primary_runtime_fields, _rebuild_primary_client, _restore_runtime_capabilities,
    )
    _apply_primary_runtime_fields(agent, rt)
    from agent.route_verdicts import reset_route_verdicts
    reset_route_verdicts(agent)
    _restore_runtime_capabilities(agent, rt)
    agent._use_prompt_caching = rt["use_prompt_caching"]
    # Default to native layout for snapshots predating the native-vs-proxy split.
    agent._use_native_cache_layout = rt.get(
        "use_native_cache_layout",
        agent.api_mode == "anthropic_messages" and agent.provider == "anthropic",
    )
    # An operator cache disable (_cache_disabled) must survive snapshot restoration.
    if getattr(agent, "_cache_disabled", False):
        agent._use_prompt_caching = False
        agent._use_native_cache_layout = False
    _rebuild_primary_client(agent, rt, reason="restore_primary")
    window = rt["compressor_context_length"]
    if window is None:  # Pin removed by a settings edit while the primary was inactive.
        from agent.model_metadata import get_model_context_length
        window = get_model_context_length(rt["compressor_model"], base_url=rt["compressor_base_url"],
                                          api_key=rt["compressor_api_key"], provider=rt["compressor_provider"],
                                          custom_providers=getattr(agent, "_custom_providers", None))
    from agent.compaction.output_reservation import refresh_compressor_output_reservation
    refresh_compressor_output_reservation(agent)  # update_model() keeps the old route's reservation
    agent.context_compressor.update_model(
        model=rt["compressor_model"], context_length=window,
        base_url=rt["compressor_base_url"], api_key=rt["compressor_api_key"],
        provider=rt["compressor_provider"], api_mode=rt.get("compressor_api_mode", ""),
    )
    if "config_context_length" in rt:
        from agent.agent_init import set_config_context_length
        set_config_context_length(agent, rt["config_context_length"])
    # Same rule as fallback activation: refresh an existing verdict only; never-probed sessions stay lazy.
    if getattr(agent, "_compression_feasibility_checked", False) is True:
        from agent.compaction._feasibility import revalidate_compression_feasibility
        revalidate_compression_feasibility(agent)
    # Older snapshots have no reasoning_config key; keep the current value. A recorded None is the
    # route's own default and must replace a fallback's per-model override.
    if "reasoning_config" in rt:
        saved_reasoning = rt["reasoning_config"]
        agent.reasoning_config = dict(saved_reasoning) if saved_reasoning else None
    # Reset the stale-call circuit breaker: its streak measured the route being left.
    from agent.chat_completion_helpers import _reset_stale_streak, rewrite_prompt_model_identity
    _reset_stale_streak(agent)
    # Undo the identity rewrite so the prompt is byte-identical to the stored copy again
    # (prefix cache match).
    rewrite_prompt_model_identity(agent, rt["model"], rt["provider"])


def reinstall_primary_runtime(
    agent: Any, rt: dict[str, Any], primary_provider: str, primary_model: str, matches_primary,
    load_primary_pool, prefetched_pool=None, prefetched: bool = False,
) -> None:
    """Put ``agent`` back on its ``_primary_runtime`` snapshot ``rt`` and clear the fallback state."""
    reasoning = reasoning_after_restore(agent, rt)  # read before the snapshot replaces the live effort
    reinstall_runtime_snapshot(agent, rt)
    agent.reasoning_config, agent._fallback_reasoning = reasoning, None
    _rebind_primary_credential_pool(
        agent, primary_provider, primary_model, matches_primary, load_primary_pool, prefetched_pool, prefetched,
        explicit_credential=bool(rt.get("explicit_credential")),
    )
    from agent.route_verdicts import restore_primary_route_verdicts
    restore_primary_route_verdicts(agent, rt)
    agent._explicit_route_api_key = agent._explicit_route_entry = None
    agent._fallback_activated = False
    agent._fallback_index = 0
    agent._rate_limit_backoff_count = 0
    _notify_route_change(agent)
