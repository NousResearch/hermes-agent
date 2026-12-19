"""Bind a provider route onto a live agent in place, and put the primary route back.

``bind_route_entry`` is the fallback chain's swap (client, pool, compressor, reasoning,
extra_body) shared with per-turn routes such as the voice-chat model; ``reinstall_primary_runtime``
is the inverse that ``restore_primary_runtime`` runs once its gates pass.
"""

from __future__ import annotations

import copy
import logging
from functools import wraps
from contextlib import contextmanager
from typing import Any, Dict, NamedTuple, Optional, Tuple

from utils import base_url_host_matches

logger = logging.getLogger(__name__)

_NO_REASONING_MARKER = object()


@contextmanager
def internal_reasoning_assignment(agent):
    """Mark route-owned assignments, which must not become session edits."""
    state = vars(agent)
    previous = state.get("_internal_reasoning_assignment", _NO_REASONING_MARKER)
    state["_internal_reasoning_assignment"] = True
    try:
        yield
    finally:
        if previous is _NO_REASONING_MARKER:
            state.pop("_internal_reasoning_assignment", None)
        else:
            state["_internal_reasoning_assignment"] = previous


def _turn_reasoning_edited(agent, state):
    current = agent.reasoning_config
    return (state.get("edited", False) or type(current) is not type(state["marker"])
            or current != state["marker"])


@contextmanager
def turn_reasoning_override(agent, override):
    """Install a one-turn choice without converting it into a session edit.

    The agent is often a cached fallback agent whose marker
    (``_fallback_reasoning_at_bind``) makes every plain assignment a session edit.
    A ``/model --once --reasoning`` or API ``reasoning_effort`` is not one: it is
    route-owned, so it is assigned with the edit tracking disabled and put back
    afterwards unless the user changed it during the turn. Route transitions run
    against the session value (``_with_underlying_reasoning``), so a fallback or
    primary restore decided inside the turn cannot record the override.
    """
    state = {"underlying": copy.deepcopy(agent.reasoning_config), "marker": copy.deepcopy(override)}
    agent._turn_reasoning_override = state
    with internal_reasoning_assignment(agent):
        agent.reasoning_config = copy.deepcopy(override)
    try:
        yield
    finally:
        edited = _turn_reasoning_edited(agent, state)
        vars(agent).pop("_turn_reasoning_override", None)
        # An explicit mid-turn edit is authoritative and stays; an untouched
        # override never outlives its turn.
        if not edited:
            with internal_reasoning_assignment(agent):
                agent.reasoning_config = state["underlying"]


def _with_underlying_reasoning(fn):
    """Route transitions track the session value while the turn uses its override.

    The transition's own reasoning notifications go to the agent's markers; the
    override is installed back so the turn continues with the level it asked for.
    """
    @wraps(fn)
    def wrapped(agent, *args, **kwargs):
        state = vars(agent).get("_turn_reasoning_override")
        if state is None or _turn_reasoning_edited(agent, state):
            return fn(agent, *args, **kwargs)
        override = agent.reasoning_config
        with internal_reasoning_assignment(agent):
            agent.reasoning_config = state["underlying"]
        try:
            return fn(agent, *args, **kwargs)
        finally:
            state["underlying"] = copy.deepcopy(agent.reasoning_config)
            with internal_reasoning_assignment(agent):
                agent.reasoning_config = override
    return wrapped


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
            from hermes_cli.model_normalize import normalize_model_for_provider
            model = normalize_model_for_provider(model, provider)
        except Exception as norm_err:  # health: allow BLE001 -- a bad catalog entry keeps the raw id
            logger.warning("Could not normalize fallback model %r for provider %r: %s", model, provider, norm_err)
    return RouteEntryClient(client, model, api_mode_explicit, api_mode, choice if client is not None else None)


@_with_underlying_reasoning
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
    pre_swap = None if getattr(agent, "_fallback_activated", False) else _capture_pre_swap_route(agent)
    # Remember an explicitly configured key so the pre-request Anthropic refresh does not replace it.
    from hermes_cli.fallback_config import resolve_entry_api_key
    agent._explicit_route_api_key = resolve_entry_api_key(entry) or None
    agent._explicit_route_entry = entry  # its key_env is re-read on refresh, so a rotated key follows
    # Record what this route's owner (the session, not the fallback) had configured before the swap,
    # so restoring the primary route cannot resurrect a stale snapshot over a later session edit.
    prior = vars(agent).get("_fallback_reasoning_at_bind", _NO_REASONING_MARKER)
    current = getattr(agent, "reasoning_config", None)
    voice = vars(agent).get("_voice_route_state")
    if voice and "reasoning_at_bind" in voice:
        voice["fallback_bound"] = True
        voice_marker = voice["reasoning_at_bind"]
        if type(current) is not type(voice_marker) or current != voice_marker:
            voice["reasoning_session_edit"] = (copy.deepcopy(current),)
    if prior is _NO_REASONING_MARKER:
        agent._fallback_reasoning_primary = copy.deepcopy(
            voice["reasoning_config"] if voice and "reasoning_at_bind" in voice and "snapshot" not in voice
            else current)
    elif (type(current) is not type(prior) or current != prior or
          (vars(agent).get("_fallback_reasoning_session_edit") is not None and
           (not voice or voice.get("reasoning_session_edit") is not None))):
        # Reconcile the edit snapshot with the live value, even if a later
        # mutation brought it back to the previous bind value. A voice route's
        # own override is not a session edit.
        agent._fallback_reasoning_session_edit = (copy.deepcopy(current),)

    # Clear the per-config context_length override so the new model's own context window is
    # resolved instead of the previous model's stale value (#22387).
    agent._config_context_length = None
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
            bind_moa_runtime(agent, model)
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

    from agent.agent_runtime_helpers import sync_credential_pool_entry_id
    sync_credential_pool_entry_id(agent)

    agent._use_prompt_caching, agent._use_native_cache_layout = agent._anthropic_prompt_cache_policy(
        provider=provider, base_url=base_url, api_mode=api_mode, model=model)
    agent._ensure_lmstudio_runtime_loaded()  # LM Studio: preload before probing context length
    _update_fallback_context_compressor(agent)
    # A recorded edit is authoritative even when its value is None or happens
    # to be an unchanged ProfileReasoningConfig. Its snapshot is for restoring;
    # keep the live value here (it may have been mutated after assignment).
    # A restored explicit None is not the same as an unset profile default.
    if (vars(agent).get("_fallback_reasoning_session_edit") is None and not
            (current is None and vars(agent).get("_reasoning_explicit_none", False))):
        with internal_reasoning_assignment(agent):
            _reresolve_fallback_reasoning_config(agent)
    # Record what the fallback itself installed, not the primary's snapshot. A later
    # session edit must not be overwritten when the primary route comes back.
    agent._fallback_reasoning_at_bind = copy.deepcopy(getattr(agent, "reasoning_config", None))
    if voice and "reasoning_at_bind" in voice:
        voice["reasoning_at_bind"] = copy.deepcopy(agent.reasoning_config)
    _rescope_fallback_extra_body(agent, old_model, old_provider, old_base_url)
    if commit_pool_choice and choice is not None:
        choice.commit()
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
    agent.context_compressor.update_model(
        model=rt["compressor_model"], context_length=rt["compressor_context_length"],
        base_url=rt["compressor_base_url"], api_key=rt["compressor_api_key"],
        provider=rt["compressor_provider"], api_mode=rt.get("compressor_api_mode", ""),
    )
    # Same rule as fallback activation: refresh an existing verdict only; never-probed sessions stay lazy.
    if getattr(agent, "_compression_feasibility_checked", False) is True:
        from agent.conversation_compression_feasibility import revalidate_compression_feasibility
        revalidate_compression_feasibility(agent)
    # Older snapshots have no reasoning_config; keep the current value.
    saved_reasoning = rt.get("reasoning_config")
    if saved_reasoning is not None:
        agent.reasoning_config = copy.deepcopy(saved_reasoning)
    # Reset the stale-call circuit breaker: its streak measured the route being left.
    from agent.chat_completion_helpers import _reset_stale_streak, rewrite_prompt_model_identity
    _reset_stale_streak(agent)
    # Undo the identity rewrite so the prompt is byte-identical to the stored copy again
    # (prefix cache match).
    rewrite_prompt_model_identity(agent, rt["model"], rt["provider"])


@_with_underlying_reasoning
def reinstall_primary_runtime(
    agent: Any, rt: dict[str, Any], primary_provider: str, primary_model: str, matches_primary,
    load_primary_pool, prefetched_pool=None, prefetched: bool = False,
) -> None:
    """Put ``agent`` back on its ``_primary_runtime`` snapshot ``rt`` and clear the fallback state."""
    from agent.agent_runtime_helpers import _rebind_primary_credential_pool
    marker = vars(agent).get("_fallback_reasoning_at_bind", _NO_REASONING_MARKER)
    marker_present = marker is not _NO_REASONING_MARKER
    edit = vars(agent).get("_fallback_reasoning_session_edit")
    current = getattr(agent, "reasoning_config", None)
    if marker_present and (edit is not None or type(current) is not type(marker) or current != marker):
        # Once an assignment is recorded, the live value wins over its snapshot
        # even when it happens to equal the fallback bind marker.
        edit = (current,)
    if edit is None and not marker_present:
        # Zero trust: the markers are the only record that a value was installed by a
        # fallback rather than chosen by the session, and ``_fallback_activated`` can be set
        # without them — a one-turn ``/model ... --once`` restore forces it around a
        # ``_primary_runtime`` snapshot that predates a session ``/reasoning`` change
        # (cli_model_switch_mixin._restore_model_runtime_snapshot), and an init-time fallback
        # activation never binds through ``bind_route_entry``. A differing current value is
        # then indistinguishable from a session edit, so keep it instead of resurrecting the
        # snapshot's older value. (The voice route is NOT such a source: it restores
        # ``_fallback_activated`` alongside the markers.) Only a value the snapshot would
        # actually overwrite needs this; an absent snapshot key already leaves the current value.
        saved = rt.get("reasoning_config")
        if saved is not None and (type(current) is not type(saved) or current != saved):
            edit = (current,)
    if edit is not None:
        agent._reasoning_explicit_none = current is None
    elif marker_present:
        # The original primary value is a baseline, not necessarily a session edit.
        edit = (vars(agent).get("_fallback_reasoning_primary"),)
    if edit is not None:
        current = copy.deepcopy(edit[0])
    with internal_reasoning_assignment(agent):
        reinstall_runtime_snapshot(agent, rt)
        if edit is not None:
            agent.reasoning_config = current
    vars(agent).pop("_fallback_reasoning_at_bind", None)
    vars(agent).pop("_fallback_reasoning_session_edit", None)
    vars(agent).pop("_fallback_reasoning_primary", None)
    _rebind_primary_credential_pool(
        agent, primary_provider, primary_model, matches_primary, load_primary_pool, prefetched_pool, prefetched
    )
    from agent.route_verdicts import restore_primary_route_verdicts
    restore_primary_route_verdicts(agent, rt)
    agent._explicit_route_api_key = agent._explicit_route_entry = None
    agent._fallback_activated = False
    agent._fallback_index = 0
    agent._rate_limit_backoff_count = 0
