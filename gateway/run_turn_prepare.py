"""Gateway turn prepare phases; inherited by GatewayTurnMixin."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING
import asyncio
import dataclasses
import inspect
import json
import os
import queue
import threading
import time
from agent.i18n import t
from agent.session_activity import format_iteration_progress
from contextlib import nullcontext, suppress
from contextvars import ContextVar, copy_context
from gateway.config import Platform
from gateway.media_repair import repair_explicit_computer_use_media_paths
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent
from gateway.session import (
    SessionSource, _session_key_namespace, build_channel_continuity_note,
    build_session_context,
)
from gateway.session_transcript import TranscriptReadError
from gateway.turn_context import TurnContext
from gateway.turn_lease import DEFAULT_LEASE_WAIT, TurnLeaseTimeoutError
from hermes_constants import get_hermes_home_override
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from utils import base_url_hostname

if TYPE_CHECKING:  # string annotations only; never imported at runtime (cycle)
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")
# ``_resolve_turn_agent_config``'s default tier: the runner's per-turn ``_service_tier``.
_TIER_FROM_RUNNER = object()
# Serializes a first contact's read-check-latch of the one-time profile-build offer (taken in the
# worker thread). One process-wide lock: first contacts are rare and the latch is per install.
_FIRST_CONTACT_CLAIM = threading.Lock()


# One model/credential resolution per turn: the hygiene pre-check resolves off the event loop and
# parks the result in a slot in the turn's context; the turn's worker takes it out of that slot.
@dataclasses.dataclass(frozen=True)
class _TurnRuntime:
    session_key: Optional[str]
    turn: Any  # the run generation the hygiene check ran for; None = unknown, never reused
    route_inputs: Any  # what the resolver read to pick the route (``_route_inputs``)
    credentials: Any  # secret scope + credential stores it read (``_credential_state``)
    at: float
    model: str
    runtime: dict
    fallback: tuple
    primary_auth_failure: Any


class _TurnRuntimeSlot:
    """Holds one memo. Shared by reference with every context copied from the turn's (an executor
    copy included), so taking it empties it for all of them: exactly one consumer."""

    def __init__(self, memo: _TurnRuntime) -> None:
        self._memo, self._lock = memo, threading.Lock()

    def take(self) -> Optional[_TurnRuntime]:
        with self._lock:
            memo, self._memo = self._memo, None
        return memo


_TURN_RUNTIME: ContextVar[Optional[_TurnRuntimeSlot]] = ContextVar("gateway_turn_runtime", default=None)
# The hygiene check normally runs milliseconds before the worker; past this, resolve afresh.
_TURN_RUNTIME_MAX_AGE_S = 30.0


def discard_turn_runtime() -> None:
    """Drop this turn's parked resolution (another resolution, e.g. compression's, superseded it)."""
    slot = _TURN_RUNTIME.get()
    if slot is not None:
        slot.take()


def _credential_state():
    """The secret scope and the profile's credential stores as of now: a scope switch, a secret
    change, or any auth-store/pool write (refresh, rotation, exhaustion) between the hygiene check
    and the worker makes the parked resolution stale."""
    from agent.secret_scope import current_secret_scope, current_secret_scope_home
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    secrets = current_secret_scope()
    stores = []
    for name in ("auth.json", ".env"):
        try:
            st = (home / name).stat()
            stores.append((name, st.st_mtime_ns, st.st_size))
        except OSError:
            stores.append((name, None, None))
    return (str(home), current_secret_scope_home(),
            hash(frozenset(secrets.items())) if secrets is not None else None, tuple(stores))


def _route_inputs(runner, source, session_key, user_config):
    """What ``_resolve_session_agent_runtime`` reads to choose the route, read the same way it does.

    A launch-policy session resolves ``policy.effective`` (its frozen config, or the owning profile's
    current one when following; a bot room reads the live profile only inside the turn's policy
    scope, which the worker holds and the hygiene check does not). Any other session resolves the
    gateway config plus the session's ``/model`` override. ``None`` = unknown, never reused."""
    from gateway.session_policy import policy_for_source
    from gateway.session_authorities import active_authority
    try:
        policy = policy_for_source(runner, source) if source is not None else None
        if policy is not None:
            return ("policy", policy.effective(active_authority(runner), secrets=False))
        skey = runner._resolve_session_key_or_none(source, session_key)
        state = runner._peek_session_state(skey) if skey else None
        override = state.conversation.model_override if state else None
        return ("config", user_config, dict(override) if override else None)
    except Exception:  # an unreadable route is never reused; the worker then resolves afresh
        logger.debug("turn runtime: route inputs unreadable; not reusing the hygiene resolution", exc_info=True)
        return None


def _resolve_and_capture(runner, source, session_key, user_config, turn) -> _TurnRuntime:
    """Resolve in a worker thread, capturing the one-shot fallback notices the resolution records."""
    from agent.primary_auth_fallback import take_pending_fallback, take_pending_primary_auth_failure
    inputs = _route_inputs(runner, source, session_key, user_config)
    model, runtime = runner._resolve_session_agent_runtime(
        source=source, session_key=session_key, user_config=user_config)
    return _TurnRuntime(session_key, turn, inputs, _credential_state(), time.monotonic(), model, dict(runtime),
                        take_pending_fallback(), take_pending_primary_auth_failure())


async def resolve_turn_runtime_off_loop(runner, *, source, session_key, user_config, turn=None) -> tuple[str, dict]:
    """The hygiene pre-check's resolution: off the event loop (auth-store lock, config and pool
    reads), parked for this turn's (``turn`` = run generation) worker."""
    memo = await asyncio.to_thread(_resolve_and_capture, runner, source, session_key, user_config, turn)
    _TURN_RUNTIME.set(_TurnRuntimeSlot(memo))
    return memo.model, dict(memo.runtime)


def _memo_still_fresh(memo, runner, source, session_key, user_config, turn) -> bool:
    """Same session and turn, young, and the route and credential inputs read again match."""
    return (memo.session_key == session_key and memo.turn is not None and memo.turn == turn
            and memo.route_inputs is not None and time.monotonic() - memo.at < _TURN_RUNTIME_MAX_AGE_S
            and _route_inputs(runner, source, session_key, user_config) == memo.route_inputs
            and _credential_state() == memo.credentials)


def resolve_turn_runtime(runner, *, source, session_key, user_config, turn=None) -> tuple[str, dict]:
    """The turn worker's resolution: take the one the hygiene check parked for this same session and
    turn (out of the slot, so no other worker can) when the resolver's route and credential inputs,
    read again here, are unchanged, restoring its one-shot fallback notices; else resolve afresh. A
    profile, ``/model``, secret or auth-store change in between re-resolves."""
    slot = _TURN_RUNTIME.get()
    memo = slot.take() if slot is not None else None
    if memo is not None and _memo_still_fresh(memo, runner, source, session_key, user_config, turn):
        from agent.primary_auth_fallback import set_pending_fallback, set_pending_primary_auth_failure
        set_pending_fallback(*memo.fallback)
        set_pending_primary_auth_failure(memo.primary_auth_failure)
        return memo.model, dict(memo.runtime)
    return runner._resolve_session_agent_runtime(source=source, session_key=session_key, user_config=user_config)


def _resolve_policy_agent_runtime(runner, policy, *, fallback=True, record_notice=True) -> tuple[str, dict]:
    """``_resolve_session_agent_runtime`` for a session bound to a launch policy: the route's FROZEN
    config and launch credential, walking its own fallback chain on an AuthError unless
    ``fallback=False`` (a session control asking which route the session itself runs). Module-level
    so tests that bind the method onto bare namespaces still reach it. ``record_notice=False``
    leaves the turn's one-shot fallback notice alone (see ``_resolve_session_agent_runtime``)."""
    from gateway.run import _runtime_agent_kwargs
    from gateway.session_policy import route_launch_key
    from gateway.session_worker_construct import route_runtime
    from gateway.session_authorities import active_authority
    authority = active_authority(runner)
    # A follow_profile_config session's route is the profile's current one, model and endpoint from one read.
    frozen, model = policy.effective(authority)
    provider = (frozen.get('model') or {}).get('provider')
    runtime, fallback_entry = route_runtime(policy, frozen, model, route_launch_key(authority, policy, frozen),
                                            fallback=fallback)
    if fallback_entry is not None:
        from hermes_cli.fallback_config import pre_agent_fallback_notice
        from agent.primary_auth_fallback import RUNTIME_KEY, set_pending_fallback, set_pending_primary_auth_failure
        set_pending_primary_auth_failure(runtime.get(RUNTIME_KEY))
        notice = pre_agent_fallback_notice(
            provider or '', model or '',
            runtime.get('provider') or fallback_entry.get('provider') or 'unknown',
            fallback_entry.get('model') or 'default')
        if record_notice:
            set_pending_fallback(notice, {"provider": provider, "model": model})
        return fallback_entry['model'], _runtime_agent_kwargs(runtime)
    kwargs = _runtime_agent_kwargs(runtime)
    return _default_model_if_unset(model, kwargs), kwargs


def _default_model_if_unset(model, runtime_kwargs: dict):
    """Provider resolved but no model.default (`hermes auth add` without `hermes model`): use the
    provider's first catalog model. Returns *model* unchanged when set or when no default resolves."""
    provider = runtime_kwargs.get("provider")
    if model or not provider:
        return model
    with suppress(Exception):
        from hermes_cli.models import get_default_model_for_provider
        if default := get_default_model_for_provider(provider):
            logger.info("No model configured — defaulting to %s for provider %s", default, provider)
            return default
    return model


def _recover_or_remember_model(runner, skey, model):
    """Last step of ``_resolve_session_agent_runtime``: remember a good model, recover an empty one."""
    # Final safety net: an empty model (transient config-cache miss) makes every API call 400 and
    # the session goes silent — reuse the last model resolved for this session, else process-wide.
    if not model:
        _lr_state = runner._peek_session_state(skey) if skey else None
        _lr_star = runner._peek_session_state("*")
        _recovered = (
            (_lr_state.conversation.last_resolved_model if _lr_state else "")
            or (_lr_star.conversation.last_resolved_model if _lr_star else "")
        )
        if _recovered:
            logger.warning(
                "Empty model resolved for session=%s — recovering "
                "last-known-good model %s (config read likely returned "
                "empty; see #35314)", skey or "", _recovered,
            )
            model = _recovered
    else:
        # Cache the good resolution for future recovery turns.
        if skey:
            runner._session_state(skey).conversation.last_resolved_model = model
        runner._session_state("*").conversation.last_resolved_model = model
    return model


_MANAGED_OAUTH_AUTH_TYPES = frozenset({"oauth_external", "oauth_device_code", "oauth_minimax"})


def _oauth_registry_row(provider: str):
    """Resolve *provider* (or a registered alias) to its canonical ``PROVIDER_REGISTRY`` row."""
    from hermes_cli.auth import PROVIDER_REGISTRY
    from providers import get_provider_profile

    key = str(provider or "").strip().lower()
    if not key:
        return None
    row = PROVIDER_REGISTRY.get(key)
    if row is None and (profile := get_provider_profile(key)) is not None:
        row = PROVIDER_REGISTRY.get(profile.name)
    return row


def _managed_oauth_env_host(provider: str, base_url_env_var: Optional[str] = None) -> str:
    """The profile's documented host override for a managed OAuth provider, read through the
    secret scope like the resolver reads it: the process env holds the launch profile's value."""
    from agent.secret_scope import get_secret_str
    from hermes_cli.auth_constants import OAUTH_BASE_URL_ENV_VARS

    if provider == "xai-oauth":
        from hermes_cli.auth_xai import DEFAULT_XAI_OAUTH_BASE_URL, _xai_validate_inference_base_url

        raw = get_secret_str("HERMES_XAI_BASE_URL", "").strip() or get_secret_str("XAI_BASE_URL", "").strip()
        return _xai_validate_inference_base_url(raw, fallback=DEFAULT_XAI_OAUTH_BASE_URL)
    env_var = base_url_env_var or OAUTH_BASE_URL_ENV_VARS.get(provider)
    return get_secret_str(env_var, "").strip() if env_var else ""


def _session_override_uses_managed_oauth(override: Optional[dict]) -> bool:
    """Only official OAuth routes (Anthropic and OAuth providers/plugins on their managed host)
    borrow the profile's current OAuth credential.

    A direct alias can retain the provider label but owns its endpoint/key. Never refresh a
    custom host's credential from the official provider's store (or the reverse).
    """
    from agent.anthropic_credentials import is_native_anthropic_host

    if not override or override.get("owns_credentials"):
        return False
    provider = str(override.get("provider") or "").strip().lower()
    base_url = (override.get("base_url") or "").rstrip("/")
    if not provider or not base_url:
        return False
    if provider == "anthropic":
        # A refresh revokes the previous OAuth access token. Not gated on the recorded key's shape:
        # a turn that ran on the pool's Console-key backup must still return to the subscription.
        return is_native_anthropic_host(base_url)
    pconfig = _oauth_registry_row(provider)
    if pconfig is None or pconfig.auth_type not in _MANAGED_OAUTH_AUTH_TYPES:
        return False
    managed_hosts = {
        (pconfig.inference_base_url or "").rstrip("/"),
        str((pconfig.extra or {}).get("cn_inference_base_url") or "").rstrip("/"),
        _managed_oauth_env_host(pconfig.id, pconfig.base_url_env_var).rstrip("/"),
    } - {""}
    return base_url in managed_hosts


def resolve_override_runtime_kwargs(provider: str, model: Optional[str], base_url: Optional[str]) -> dict:
    """Credentials for a saved /model override: the provider's ordinary route (its api_mode and key
    order) when it serves the saved endpoint; a bare ``custom`` override at another endpoint (a model
    alias) is resolved for that endpoint, never handed the profile route's key (#161848)."""
    from gateway.run import _resolve_runtime_agent_kwargs_for_provider as resolve
    from hermes_cli.runtime_provider_custom import _route_key
    pinnable = str(provider).strip().lower() == "custom" and bool(_route_key(base_url))
    try:
        runtime = resolve(provider, target_model=model or None)
    except RuntimeError:
        if not pinnable:
            raise
        runtime = {}  # the profile route has no credential; the saved endpoint may still have its own
    if not pinnable:
        from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES
        from hermes_cli.runtime_provider_missing_key import NO_KEY_PLACEHOLDER
        from utils import same_base_url_origin
        resolved = str(runtime.get("base_url") or "")
        if base_url and resolved and str(provider).strip().lower() not in LLAMACPP_ALIASES \
                and not same_base_url_origin(str(base_url), resolved):
            # A named provider's alias at another host: its official key stays home (as on a live switch).
            runtime = {**runtime, "api_key": NO_KEY_PLACEHOLDER, "credential_pool": None}
        return runtime
    if _route_key(base_url) == _route_key(runtime.get("base_url")):
        return runtime
    return resolve(provider, target_model=model or None, base_url=base_url)


def _resolve_session_override_runtime(override: dict, *, managed_oauth: bool) -> dict:
    runtime = resolve_override_runtime_kwargs(override["provider"], override.get("model"), override.get("base_url"))
    if managed_oauth:
        expected = {override["provider"], str(override["provider"]).strip().lower()}
        pconfig = _oauth_registry_row(override["provider"])
        if pconfig is not None and pconfig.id:
            expected.add(pconfig.id)
        if (runtime.get("provider") not in expected
                or (runtime.get("base_url") or "").rstrip("/") != override["base_url"].rstrip("/")
                or not runtime.get("api_key")):
            raise RuntimeError("Managed OAuth resolution no longer matches the session route")
        # _apply_session_model_override reads this dict again: replacing only the returned
        # runtime would re-overlay the switch-time key and its obsolete pool.
        override.update(api_key=runtime["api_key"], credential_pool=runtime.get("credential_pool"))
    return runtime


def _log_missing_session_override(runner, skey, model) -> None:
    # The override_keys scan walks every session; only pay for it when DEBUG is on.
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "No session model override: session=%s config_model=%s override_keys=%s",
            skey or "", model,
            [key for key, state in list(runner._sessions_map().items())
             if state.conversation.model_override is not None][:5] or "[]",
        )


def _session_override_snapshot(override: dict) -> dict:
    runtime = {key: override.get(key) for key in (
        "provider", "requested_provider", "api_key", "base_url", "api_mode",
        "max_tokens", "credential_pool", "request_overrides", "capabilities",
    )}
    runtime["capabilities"] = dict(runtime["capabilities"] or {})
    return runtime


def _channel_override(runner, source):
    from gateway.run import _get_channel_override

    cfg = runner._serving_channel_config(source) if source is not None else None
    return _get_channel_override(
        cfg, source.platform, str(source.chat_id) if source.chat_id else "",
        thread_id=str(source.thread_id) if getattr(source, "thread_id", None) else None,
        parent_id=str(source.parent_chat_id) if getattr(source, "parent_chat_id", None) else None,
    ) if cfg else None


def _resolve_channel_runtime(runner, source, model, runtime_kwargs, keep_model=False) -> tuple[str, dict]:
    from gateway.run import _resolve_runtime_agent_kwargs_for_provider

    ch = _channel_override(runner, source)
    if ch:
        if ch.model and not (keep_model and not ch.provider):  # a fallback entry's model outranks a provider-less one
            model = ch.model
        if ch.provider:
            runtime_kwargs = _resolve_runtime_agent_kwargs_for_provider(ch.provider, target_model=model or None)
            ch_runtime_model = runtime_kwargs.pop("model", None)
            # Adopt the provider's bundled model only when the override named none.
            if ch_runtime_model and not ch.model:
                model = ch_runtime_model
    return model, runtime_kwargs


class GatewayTurnPrepareMixin:
    def _run_still_current_fn(self, session_key: Optional[str], run_generation: Optional[int]) -> Callable[[], bool]:
        """Predicate: does this run's generation still own ``session_key``? (always True when untracked)."""
        def _run_still_current() -> bool:
            if run_generation is None or not session_key:
                return True
            return self._is_session_run_current(session_key, run_generation)
        return _run_still_current

    def _resolve_session_agent_runtime(
        self, *, source: Optional[SessionSource] = None, session_key: Optional[str] = None,
        user_config: Optional[dict] = None, fallback: bool = True, record_notice: bool = True,
    ) -> tuple[str, dict]:
        """Resolve model/runtime for a session.

        Priority (highest first): session ``/model`` → ``channel_overrides`` → global config/env
        (``_resolve_gateway_model(user_config)`` and default provider resolution). ``fallback=False``
        keeps a launch-policy session on its own route (see ``_resolve_policy_agent_runtime``).

        ``record_notice=False`` is for read-only lookups (``/status``): the pending fallback (notice and
        primary route, ``set_pending_fallback``) is one turn's one-shot slot, so such a lookup must neither
        clear a pending notice nor leave one of its own for the next turn to consume."""
        from gateway.run import (
            _credential_pool_for_provider, _resolve_gateway_model, _resolve_runtime_agent_kwargs,
        )
        from hermes_cli.runtime_provider import _get_model_config
        from gateway.session_policy import policy_for_source
        # Every exit path starts clean: a stale notice must never attach to another session's next
        # turn (#74349). Set again below only when THIS resolution fell back.
        from agent.primary_auth_fallback import set_pending_fallback, set_pending_primary_auth_failure
        if record_notice:
            set_pending_fallback(None)
        # This turn's context only (each gateway turn runs in its own context copy), so no record_notice gate.
        set_pending_primary_auth_failure(None)
        policy = policy_for_source(self, source) if source is not None else None
        if policy is not None:
            return _resolve_policy_agent_runtime(self, policy, fallback=fallback, record_notice=record_notice)
        skey = self._resolve_session_key_or_none(source, session_key)
        model = _resolve_gateway_model(user_config)
        if skey:
            self._rehydrate_session_model_override(skey)
        _override_state = self._peek_session_state(skey) if skey else None
        override = _override_state.conversation.model_override if _override_state else None
        managed_oauth = _session_override_uses_managed_oauth(override)
        if override:
            override_model = override.get("model", model)
            override_runtime = _session_override_snapshot(override)
            if override_runtime.get("api_key") and not managed_oauth:
                if override_runtime.get("credential_pool") is None:
                    override_runtime["credential_pool"] = _credential_pool_for_provider(override.get("provider"), override_model, override.get("base_url"))
                logger.debug(
                    "Session model override (fast): session=%s config_model=%s -> override_model=%s provider=%s",
                    skey or "", model, override_model, override_runtime.get("provider"),
                )
                return override_model, override_runtime
            # Managed OAuth keys are snapshots, not authority. Resolve them (and keyless
            # rehydrated overrides) for this provider, never over the default route.
            logger.debug(
                "Session model override (provider resolution): session=%s config_model=%s override_model=%s",
                skey or "", model, override_model,
            )
        else:
            _log_missing_session_override(self, skey, model)

        runtime_kwargs, unavailable_override, primary_route, ch = None, None, None, None
        if override and override.get("provider"):
            try:
                runtime_kwargs = _resolve_session_override_runtime(override, managed_oauth=managed_oauth)
            except Exception as exc:
                if managed_oauth and override_runtime.get("api_key"):
                    # The auth store cannot vouch for a newer bearer: keep the session's last-known one
                    # (pre-refresh behaviour) rather than silently moving the session off its route.
                    logger.warning("Session /model override %s: auth store did not resolve (%s); keeping the "
                                   "session's last-known credential", override["provider"], exc)
                    if override_runtime.get("credential_pool") is None:
                        override_runtime["credential_pool"] = _credential_pool_for_provider(override.get("provider"), override_model, override.get("base_url"))
                    return _recover_or_remember_model(self, skey, override_model), override_runtime
                # Layering the override on the default runtime sent its model to the default provider's
                # endpoint (openai-codex on the Nous URL). Run this turn on the whole default route and say
                # so; the persisted override is kept, so the next turn retries it.
                logger.warning("Session /model override provider %s unavailable: %s", override["provider"], exc,
                               exc_info=True)
                unavailable_override, override = override, None
            else:
                if managed_oauth:
                    # A validated session route outranks the channel entirely. Only auth rotates;
                    # retain the user's selected transport/options and clear an absent pool.
                    override_runtime.update(
                        api_key=override["api_key"], credential_pool=override["credential_pool"])
                    return _recover_or_remember_model(self, skey, override_model), override_runtime
        if runtime_kwargs is None:
            # The default provider serves a provider-less /model or channel model: resolve (and fall back) for it.
            ch = _channel_override(self, source)
            target = (override or {}).get("model") or (ch.model if ch and not ch.provider else None)
            runtime_kwargs, model = _resolve_runtime_agent_kwargs(target) if target else _resolve_runtime_agent_kwargs(), target or model
            primary_route = unavailable_override or {"provider": _get_model_config().get("provider"), "model": model}
        # Private notice metadata must never reach an ``AIAgent(**runtime_kwargs)`` spread; the turn
        # runner surfaces it through the agent's one-shot fallback notice (#74349).
        notice = runtime_kwargs.pop("_fallback_notice", None)
        fell_back = bool(notice)  # the default route fell back: the entry's model runs, not a provider-less override's
        from agent.primary_auth_fallback import RUNTIME_KEY, failure_for_route, route_snapshot
        primary_auth_failure, resolved_route = runtime_kwargs.pop(RUNTIME_KEY, None), route_snapshot(runtime_kwargs)
        runtime_model = runtime_kwargs.pop("model", None)
        if runtime_model:
            logger.info("Runtime provider supplied explicit model override: %s -> %s", model, runtime_model)
            model = runtime_model
        if unavailable_override and not notice:
            from hermes_cli.fallback_config import pre_agent_fallback_notice
            notice = pre_agent_fallback_notice(
                unavailable_override["provider"], unavailable_override.get("model"), runtime_kwargs.get("provider"), model)
        replaced = bool(ch and ch.provider)  # the channel's own provider selected the route, whatever it resolved to
        model, runtime_kwargs = _resolve_channel_runtime(self, source, model, runtime_kwargs, keep_model=fell_back)
        if override and skey and not (fell_back and not replaced):
            model, runtime_kwargs = self._apply_session_model_override(skey, model, runtime_kwargs)
        # A channel's own provider or the session's /model replaced the route resolution fell back to.
        set_pending_primary_auth_failure(failure_for_route(primary_auth_failure, resolved_route, runtime_kwargs))
        if record_notice:  # with the route the fallback stands in for, kept on the session (#167360)
            set_pending_fallback(*(() if replaced else (notice, primary_route)))

        model = _default_model_if_unset(model, runtime_kwargs)
        return _recover_or_remember_model(self, skey, model), runtime_kwargs

    def _resolve_turn_agent_config(self, user_message: str, model: str, runtime_kwargs: dict, *,
                                   tier: Any = _TIER_FROM_RUNNER) -> dict:
        """Effective model/runtime config for one turn. With `/fast` priority on, fast-mode
        ``request_overrides`` are deep-merged OVER the per-provider ones so both reach the model.
        ``tier`` defaults to the runner's per-turn ``_service_tier``; an off-turn builder (a cold
        ``/review``) passes the session's own instead of writing that shared slot."""
        from gateway.run import _deep_merge_request_overrides
        from agent.fast_mode import STATIC_TIERS
        from hermes_cli.models import resolve_fast_mode_overrides
        # Tests bind this method onto bare namespaces, so no class-level tables here.
        runtime = {
            k: runtime_kwargs.get(k) for k in (
                "api_key", "base_url", "provider", "requested_provider", "api_mode", "command", "args",
                "credential_pool", "max_tokens", "capabilities",
            )
        }
        runtime["args"] = list(runtime["args"] or [])
        runtime["capabilities"] = dict(runtime["capabilities"] or {})
        base_request_overrides = dict(runtime_kwargs.get("request_overrides") or {})
        route = {
            "model": model,
            "runtime": runtime,
            "signature": (
                model, runtime["provider"], runtime["requested_provider"], runtime["base_url"],
                runtime["api_mode"], runtime["command"], tuple(runtime["args"]),
            ),
        }
        if tier is _TIER_FROM_RUNNER:
            tier = getattr(self, "_service_tier", None)
        route["service_tier"] = tier  # the tier this turn's agent runs, carried with its overrides
        if tier not in STATIC_TIERS:
            # None / auto / cold: the bounded window is applied per request by agent.fast_mode.
            route["request_overrides"] = base_request_overrides
            return route
        try:
            overrides = resolve_fast_mode_overrides(
                route["model"], provider=runtime["provider"], base_url=runtime["base_url"], tier=tier,
            )
        except Exception:
            overrides = None
        # Fast-mode keys (service_tier / speed) are top-level and don't collide with extra_body.
        route["request_overrides"] = _deep_merge_request_overrides(base_request_overrides, overrides or {})
        return route

    def _sync_session_model_from_agent(self, session_id: str, agent: Any) -> None:
        """Persist the runtime model/provider a gateway turn actually used (provider fallback can
        switch them after the row was created). Runs in the ``run_sync`` executor thread, so it
        calls the plain verbs, not their awaitable view."""
        store = self.persistence
        if not session_id or agent is None or store is None:
            return
        model = getattr(agent, "model", None)
        if not model:
            return
        from hermes_cli.runtime_provider_custom import session_provider_identity
        from persistence.conversation.sessions import ReplaceSessionConfig
        # A fallback serves this turn only: the column records it, the session's route stays the primary (#167360).
        pre = getattr(agent, "_pre_agent_fallback", False) is True
        primary = getattr(agent, "_pre_agent_primary_route" if pre else "_primary_runtime", None)
        use_primary = (pre or getattr(agent, "_provider_fallback_active", False) is True) and isinstance(primary, dict) \
            and bool(primary.get("provider") and primary.get("model"))
        route = primary.get if use_primary else (lambda k: getattr(agent, k, None))
        runtime = {
            "provider": session_provider_identity(route("provider"), route("requested_provider"),
                                                  route("base_url"), route("model")),
            "base_url": route("base_url"),
            "api_mode": route("api_mode"),
            "model": route("model"),
        }
        runtime["fallback_active"] = pre or bool(getattr(agent, "_fallback_activated", False))
        runtime = {k: v for k, v in runtime.items() if v not in (None, "")}
        try:
            row = store.sessions.get(session_id)
            if not row:
                return
            # Legacy backfill: canonical Bot Chats created BEFORE the follow_profile_config contract existed
            # carry no marker, yet they are still the plugin-owned forever-DM. The plugin's own identity
            # rule is "the profile's session titled exactly 'Bot Chat'" (UNIQUE(title) makes that an exact
            # registry, and pre-policy rows may be visible OR hidden), so mirror that rule here. Without
            # this, every Bot Chat that already exists in the field stays pinned to its stale stored
            # provider until the user deletes it — the exact live-report shape (#89497 / #94818).
            config = dict(row.model_config)
            gateway_runtime = dict(config.get("gateway_runtime") or {})
            if pre and gateway_runtime.get("provider"):
                runtime = {**gateway_runtime, "fallback_active": True}
            if row.model == model and all(gateway_runtime.get(k) == v for k, v in runtime.items()):
                return
            config["gateway_runtime"] = runtime
            store.sessions.replace_session_config(session_id, ReplaceSessionConfig(model_config=config, model=model))
        except Exception:
            logger.debug("Failed to sync gateway session model metadata", exc_info=True)

    async def _hmwa_resolve_session(self, event, source):
        """Resolve ``source`` to its session entry (topic recovery, internal-route guards, Telegram
        topic-binding heal). Returns ``(source, session_entry, session_key)`` or ``None`` to drop
        the event."""
        # Topic-mode DMs: rewrite a stale/foreign thread_id to the user's last-active topic so a
        # cross-topic Reply doesn't fragment the conversation.
        event_metadata = getattr(event, "metadata", None) or {}
        expected_session_key = str(event_metadata.get("gateway_session_key") or "").strip()
        # Plain lobby recovery here even with ``dm_topic_auto_transfer`` on: the opt-in topic transfer
        # already ran at adapter ingress (``apply_root_dm_topic_transfer`` -> runner hook
        # ``_transfer_telegram_root_dm``), before session keying.
        recovered = (await asyncio.to_thread(self._recover_telegram_lobby_thread_id, source)
                     if not expected_session_key else None)
        if recovered is not None:
            logger.info(
                "telegram topic recovery: chat=%s user=%s %r -> %s",
                source.chat_id, source.user_id, source.thread_id, recovered,
            )
            source = dataclasses.replace(source, thread_id=recovered)
            with suppress(Exception):
                event.source = source

        if expected_session_key:
            derived_session_key = self._session_key_for_source(source)
            if derived_session_key != expected_session_key:
                logger.warning(
                    "Dropping internally routed event after route recovery: expected session=%s derived=%s",
                    expected_session_key, derived_session_key,
                )
                return

        strict_session = bool(event_metadata.get("gateway_session_strict"))
        pinned_session_id = str(event_metadata.get("gateway_session_id") or "").strip()
        if strict_session:
            session_entry = await self.async_session_store.lookup_by_session_key(expected_session_key)
            if session_entry is None or not pinned_session_id or session_entry.session_id != pinned_session_id:
                logger.warning(
                    "Dropping internally routed event: expected session id=%s is no longer current for key=%s",
                    pinned_session_id or "missing", expected_session_key or "missing",
                )
                return
        else:
            # Internal wakes observe reset policy without counting as user activity, or periodic
            # notifications keep the routing key alive across every daily/idle boundary.
            session_entry = await self.async_session_store.get_or_create_session(
                source, touch_activity=not bool(getattr(event, "internal", False)),
            )
        session_key = session_entry.session_key
        claim = getattr(event, "_claimed_owner", None)
        if claim is not None:
            from gateway.session_authorities import active_authority
            from gateway.session_persistence import authority_persistence
            from persistence.core.errors import StoreUnavailable
            authority, (owner, generation) = active_authority(self), claim
            # /new and /reset latch a Stop for the claimed generation before they move the route;
            # /resume, /branch and compression don't, so those turns run where the route points.
            stopped = generation in (authority.pending_stops.get(owner), authority.delivered_stops.get(owner))
            if stopped and (store := authority_persistence(authority)) is None:
                raise StoreUnavailable(f"no storage handle for {authority.profile_id}")
            if stopped and session_entry.session_id not in await asyncio.to_thread(
                    store.lineage.chain, owner):  # preflight's continuation walk
                # It settles interrupted, as that Stop would have, and never runs on the fresh one.
                logger.warning("Dropping a stopped claimed turn: its route moved from %s to %s before it ran",
                               owner, session_entry.session_id)
                from gateway.session_results import execution_result
                captured = execution_result.get()
                if captured is not None:
                    captured['result'] = {'final_response': '', 'messages': [], 'interrupted': True}
                return
        if not strict_session and pinned_session_id:
            resolved_entry = await self._resolve_async_delegation_session(session_entry, pinned_session_id, event_metadata.get("gateway_proven_session_id") or "", event_metadata.get("gateway_completion_ids") or ())
            if resolved_entry is None:
                return
            session_entry = resolved_entry
        self._cache_session_source(session_key, source)
        if await asyncio.to_thread(self._is_telegram_topic_lane, source):
            session_entry = await self._hmwa_heal_telegram_topic_binding(source, session_entry, session_key)
        from gateway.run_heartbeat_acceptance import resolve_heartbeat_owner
        if not await resolve_heartbeat_owner(self, event, session_entry):
            return
        from gateway.run_loop_acceptance import loop_tick_is_current
        if not await loop_tick_is_current(self, event, session_entry.session_id):
            return  # its /loop was stopped or replaced while the tick waited in the queue
        return source, session_entry, session_key

    async def _hmwa_heal_telegram_topic_binding(self, source, session_entry, session_key):
        """Follow the (chat_id, thread_id) topic binding — healed to its compression tip — or record
        a fresh one. Returns the (possibly switched) session entry."""
        publication = self._telegram_topic_publication_token(source)
        binding = None
        try:
            if (store := self.persistence) is not None:
                binding = await store.aio.routing.get_topic_binding(
                    chat_id=str(source.chat_id), thread_id=str(source.thread_id),
                    profile_name=self._telegram_topic_profile_name(source),
                )
        except Exception:
            logger.debug("Failed to read Telegram topic binding", exc_info=True)
        if not binding:
            if self._telegram_topic_publication_moved(source, publication):
                return session_entry  # the switch in flight writes the binding itself
            try:
                await asyncio.to_thread(self._record_telegram_topic_binding, source, session_entry)
            except Exception:
                logger.debug("Failed to record Telegram topic binding", exc_info=True)
            return session_entry
        stored_session_id = str(binding.session_id or "")
        bound_session_id = stored_session_id
        # A binding pointing at a pre-compression parent is walked forward to the tip so the next
        # message resumes the compressed child instead of reloading the oversized parent.
        # Returns the input unchanged when the session isn't a compression parent, so this is cheap and
        # safe. See #20470, #29712, #33414.
        if bound_session_id and (store := self.persistence) is not None:
            try:
                canonical_session_id = await store.aio.lineage.tip(bound_session_id)
            except Exception:
                logger.debug("compression-tip lookup failed for %s", bound_session_id, exc_info=True)
                canonical_session_id = bound_session_id
            if canonical_session_id and canonical_session_id != bound_session_id:
                bound_session_id = canonical_session_id
        if bound_session_id and bound_session_id != session_entry.session_id:
            # A binding whose sessions row is gone (deleted with foreign_keys OFF, so ON DELETE CASCADE
            # never fired) is stale, not a resume target: switching onto it lets the next peer refresh
            # re-create the row and the topic silently re-adopts an old transcript (#139283).
            # A binding naming a delegate subagent's row (written while the route was captured by it,
            # #138210) is not the topic's conversation either: following it hands the user to the worker.
            store = self.persistence
            bound_row = await store.aio.sessions.get(bound_session_id) if store is not None else None
            from gateway.session_lifecycle import is_delegate_child_row
            if store is not None and (not bound_row or is_delegate_child_row(bound_row.as_session_row())):
                logger.warning("Telegram topic binding for %s points at session %s with %s; keeping the "
                               "current session and rebinding", session_key, bound_session_id,
                               "a delegate subagent's row" if bound_row else "no sessions row")
                try:  # CAS on the stale id: a /new that rebound the topic during the await wins
                    await asyncio.to_thread(self._record_telegram_topic_binding, source, session_entry,
                                            expected_session_id=stored_session_id)
                except Exception:
                    logger.debug("Failed to record Telegram topic binding", exc_info=True)
                return session_entry
            if self._telegram_topic_publication_moved(source, publication):
                # A /resume, /branch --here or handoff is moving this topic (or moved it since the
                # binding was read): its binding write is authoritative, and following the binding
                # read here would switch the route back to the session it just left.
                return session_entry
            # Route through SessionStore so the key → id mapping persists and the previous lane
            # session ends cleanly (in-place mutation split-brained the JSON index). The two DB
            # awaits above are a window for /new or /resume to move the route; the CAS on the
            # snapshot id lets that win instead of being clobbered by a stale binding.
            switched = await self.async_session_store.switch_session(
                session_key, bound_session_id, expected_session_id=session_entry.session_id,
            )
            if switched is not None:
                session_entry = switched
        if bound_session_id and bound_session_id != stored_session_id and (
                not self._telegram_topic_publication_moved(source, publication)):
            # The stored binding pointed at a parent: rewrite it to the canonical descendant.
            await asyncio.to_thread(
                self._sync_telegram_topic_binding, source, session_entry, reason="compression-tip-walk",
            )
        return session_entry

    async def _hmwa_open_session(self, session_entry, session_key, source):
        """Consume auto-reset / fresh-reset flags and emit ``session:start`` for new sessions.
        Returns ``(_was_auto_reset, _is_new_session)``."""
        # Capture and immediately consume was_auto_reset so it does not re-fire on subsequent messages —
        # preventing the cleanup from wiping model/reasoning overrides set between turns (Closes #48031).
        _was_auto_reset = getattr(session_entry, "was_auto_reset", False)
        if _was_auto_reset:
            # Conversation boundary: the funnel clears every conversation-scoped dict; evict the cached
            # agent so context_compressor._previous_summary cannot leak into new summaries.
            # Treat auto-reset as a full conversation boundary — clear every conversation-scoped per-session
            # dict in one funnel call so the fresh session does not inherit the previous conversation's
            # model/reasoning overrides, a queued "/model switched" note, or a stale resolved-model cache
            # (#48031, #58403). See _CONVERSATION_SCOPED_STATE.
            self._clear_conversation_scope(session_key, reason="auto_reset")
            self._evict_cached_agent(session_key)
            session_entry.was_auto_reset = False

        _is_fresh_reset = getattr(session_entry, "is_fresh_reset", False)
        _is_new_session = session_entry.created_at == session_entry.updated_at or _was_auto_reset or _is_fresh_reset
        # Consume is_fresh_reset so it doesn't leak onto later messages in the same session.
        if _is_fresh_reset:
            # See #6508.
            session_entry.is_fresh_reset = False
        if _is_new_session:
            await self.hooks.emit("session:start", {
                "platform": source.platform.value if source.platform else "",
                "user_id": source.user_id,
                "session_id": session_entry.session_id,
                "session_key": session_key,
            })
        return _was_auto_reset, _is_new_session

    async def _hmwa_deliver_auto_reset_notice(self, session_entry, source, turn_sidecar_notes):
        """Stage the auto-reset sidecar note for the agent and notify the user (policy-gated)."""
        from gateway.run import _AUTO_RESET_CONTEXT_NOTES
        reset_reason = getattr(session_entry, 'auto_reset_reason', None) or 'suspended'
        context_note = _AUTO_RESET_CONTEXT_NOTES.get(reset_reason, _AUTO_RESET_CONTEXT_NOTES["suspended"])
        # Long-lived channels: point the agent at the prior same-channel session for session_search.
        try:
            # Returns None (appends nothing) for other platforms or when there's no prior activity to
            # recall. Deterministic — no extra API/DB calls (#36220).
            continuity_note = build_channel_continuity_note(session_entry, source)
        except Exception:
            continuity_note = None
        if continuity_note:
            context_note = context_note + "\n\n" + continuity_note
        turn_sidecar_notes.append(context_note)

        try:
            from gateway.bot_peer_notices import automatic_notices_allowed
            should_notify = reset_reason == "suspended" and automatic_notices_allowed(source)
            adapter = self._delivery_adapter_for(source) if should_notify else None
            if adapter:
                notice = t("gateway.session.auto_reset_notice")
                with suppress(Exception):
                    session_info = await asyncio.to_thread(self._reset_notice_session_info, source)
                    if session_info:
                        notice = f"{notice}\n\n{session_info}"
                await adapter.send(source.chat_id, notice, metadata=self._thread_metadata_for_source(source))
        except Exception as e:
            logger.debug("Auto-reset notification failed (non-fatal): %s", e)

        # was_auto_reset was consumed in _hmwa_open_session; only the reason needs clearing.
        session_entry.auto_reset_reason = None

    def _hmwa_auto_load_skills(self, event, _auto, _quick_key, session_key):
        """Prepend topic/channel-bound skill payload(s) to ``event.text`` on a new session."""
        _skill_names = [_auto] if isinstance(_auto, str) else list(_auto)
        try:
            from agent.skill_commands import _load_skill_payload, _build_skill_message
            from session_rules.turns import register_auto_load_scaffold
            _combined_parts: list[str] = []
            _loaded_names: list[str] = []
            for _sname in _skill_names:
                _loaded = _load_skill_payload(_sname, task_id=_quick_key)
                if not _loaded:
                    logger.warning("[Gateway] Auto-skill '%s' not found", _sname)
                    continue
                _loaded_skill, _skill_dir, _display_name = _loaded
                _part = _build_skill_message(
                    _loaded_skill, _skill_dir,
                    f'[IMPORTANT: The "{_display_name}" skill is auto-loaded. '
                    f"Follow its instructions for this session.]",
                )
                if _part:
                    _combined_parts.append(_part)
                    _loaded_names.append(_sname)
            if _combined_parts:
                # The exact boundary, so memory providers keep the typed text even when it
                # looks like scaffolding (a pasted setup note or footer sentence).
                _scaffold = "\n\n".join(_combined_parts) + "\n\n"
                register_auto_load_scaffold(_scaffold)
                event.text = _scaffold + (event.text or "")  # user's original text after the payloads
                logger.info("[Gateway] Auto-loaded skill(s) %s for session %s", _loaded_names, session_key)
        except Exception as e:
            logger.warning("[Gateway] Failed to auto-load skill(s) %s: %s", _skill_names, e)

    async def _hmwa_acquire_turn_lease(self, _quick_key, run_generation, session_entry, _session_env_tokens):
        """Serialize [load history → run → flush] per resolved SESSION_ID so another routing key on
        the same session waits for the prior flush. Fail-closed on timeout (outer dispatch returns
        a resend notice). Released in _handle_message's finally, granted per (routing key, run
        generation) so a stale unwind can't release a newer turn's."""
        from gateway.run import _float_env
        _lease_registry = getattr(self, "_turn_leases", None)
        if _lease_registry is None:
            return
        try:
            _lease_token = await _lease_registry.acquire(
                session_entry.session_id, owner_key=_quick_key, generation=run_generation,
                timeout=_float_env("HERMES_TURN_LEASE_TIMEOUT", DEFAULT_LEASE_WAIT),
            )
        except TurnLeaseTimeoutError:
            # The cleanup finally starts later; restore the tokens here or this exit leaks identity.
            self._clear_session_env(_session_env_tokens)
            raise
        if _lease_token is not None:
            self._session_state(_quick_key).turn.lease_tokens[run_generation] = _lease_token

    async def _hmwa_first_contact_notes(self, source, history, turn_sidecar_notes, internal=False):
        """First-ever-message onboarding note + one-time 'no home channel' prompt (both only when
        the session has no history). Delivered on the user message (sidecar), NOT the ephemeral
        system prompt: present-on-turn-1/absent-on-turn-2 was a guaranteed prompt diff + rebuild."""
        from gateway.run import _gateway_config_home, _home_target_env_var, _load_gateway_config
        if history or internal:  # internal = plugin/system turn: no human made first contact
            return
        # LOCAL sessions (one-shot, chat -q, ACP, TUI attach) are the classic in-process CLI's
        # surfaces: it never appended this note, and mark_seen would rewrite config.yaml under
        # an ordinary launch that promises to leave the profile's files untouched.
        human_platform = bool(source.platform) and source.platform not in (Platform.LOCAL, Platform.WEBHOOK)
        if human_platform and source.chat_type == "dm" and not await self.async_session_store.has_any_sessions():
            # Same branch logic as the TUI (profile-build offer once when "ask", else plain intro);
            # first_contact_turn_note already falls back to the plain intro on error.
            from agent.onboarding import first_contact_turn_note

            def first_contact_note():
                # Load, check and latch as one claim: two first contacts racing in workers would
                # otherwise both read "not offered" and both get the one-time offer.
                with _FIRST_CONTACT_CLAIM:
                    return first_contact_turn_note(
                        _load_gateway_config(), _gateway_config_home() / "config.yaml",
                        session_history_empty=True, install_has_prior_sessions=False,
                    )
            # Loads config.yaml and may latch the offer into it: disk work, so off the loop (#153063);
            # the claim lock is taken in the worker, so a waiting first contact never holds the loop.
            note = await asyncio.to_thread(first_contact_note)
            if note:
                turn_sidecar_notes.append(note)

        # One-time prompt if no home channel is set (webhooks deliver to configured targets instead).
        if not human_platform:
            return
        # Under allow_admin_from gating a non-admin can't run /sethome; on a customer-facing bot
        # the nudge would only leak operator setup to the customer.
        from gateway.slash_access import policy_for_runner_source
        if not policy_for_runner_source(self, source).can_run(source.user_id, "sethome"):
            return
        platform_name = source.platform.value
        env_key = _home_target_env_var(platform_name)
        # Multiplex: the home channel may live only in the profile secret scope, not os.environ.
        home_env = ""
        if env_key:
            # A secondary with no home channel must not borrow the default profile's from
            # os.environ; only an UNSCOPED single-profile read may fall back to the process env.
            from agent.secret_scope import UnscopedSecretError, get_secret
            try:
                home_env = (get_secret(env_key) or "").strip()
            except UnscopedSecretError:
                home_env = (os.getenv(env_key) or "").strip()
            except Exception:
                logger.debug("Home-channel secret %s unreadable; treating it as unset", env_key, exc_info=True)
                home_env = ""
        # Also honor in-memory / yaml home_channel on this platform.
        with suppress(Exception):
            if not home_env and self.config.get_home_channel(source.platform):
                home_env = "set"
        # Secondary-profile platforms may only exist under that profile's config — re-read in scope.
        prof = (getattr(source, "profile", None) or "").strip()
        if not home_env and prof and prof != "default":
            with suppress(Exception):
                from gateway.config import load_gateway_config as _lgc
                if (await asyncio.to_thread(_lgc)).get_home_channel(source.platform):  # a full load: off the loop
                    home_env = "set"
        if not home_env:
            # Slack routes every command through the parent `/hermes`; bare `/sethome` would fail.
            sethome_cmd = "/hermes sethome" if source.platform == Platform.SLACK else "/sethome"
            await self._deliver_platform_notice(
                source, t("gateway.notify.no_home_channel", platform=platform_name.title(), sethome_cmd=sethome_cmd),
            )

    def _hmwa_apply_message_timestamp(self, event, message_text):
        """Capture the platform event time as message metadata and keep the persisted transcript
        clean — strip any leading timestamp prefix and the Discord triggering-message note (a
        model instruction, not authored text) — regardless of the toggle; only the in-context
        RENDER is gated behind gateway.message_timestamps.enabled (default OFF)."""
        from gateway.run import _load_gateway_config, _message_timestamps_enabled
        from gateway.run_inbound_media import durable_user_text
        persist_user_message = None
        persist_user_timestamp = None
        try:
            from hermes_time import get_timezone as _get_evt_tz
            from gateway.message_timestamps import (
                coerce_message_timestamp as _coerce_msg_ts,
                render_user_content_with_timestamp as _render_msg_ts,
                strip_leading_message_timestamps as _strip_msg_ts,
            )
            _evt_tz = _get_evt_tz()
            if message_text and isinstance(message_text, str):
                _clean_message_text, _embedded_ts = _strip_msg_ts(message_text, tz=_evt_tz)
                persist_user_message = durable_user_text(event, _clean_message_text)
                _event_epoch = _coerce_msg_ts(getattr(event, "timestamp", None), tz=_evt_tz)
                persist_user_timestamp = _event_epoch if _event_epoch is not None else _embedded_ts
                if _message_timestamps_enabled(_load_gateway_config()):
                    message_text = _render_msg_ts(_clean_message_text, persist_user_timestamp, tz=_evt_tz)
                else:
                    # Toggle off: the model sees the clean message; timestamp stored for later opt-in.
                    message_text = _clean_message_text
        except Exception as _ts_err:
            logger.debug("Message timestamp injection failed (non-fatal): %s", _ts_err)
        return message_text, persist_user_message, persist_user_timestamp

    @dataclasses.dataclass
    class _PreparedTurn:
        """Inputs to the agent run assembled by ``_hmwa_prepare_turn``."""

        history: Any
        context_prompt: str
        message_text: Any
        persist_user_message: Any
        persist_user_timestamp: Any
        persist_user_display_kind: Optional[str]
        persistence_session_id: Optional[str] = None
        persistence_owner: Optional[str] = None
        title_user_message: Optional[str] = None

    async def _hmwa_prepare_turn(self, event, source, session_entry, session_key, _quick_key, run_generation):
        """Everything between session resolution and the agent run: session open, task-local env,
        context prompt, sidecar notes, turn lease, transcript load + hygiene, inbound text. Returns
        ``(_PreparedTurn, env_tokens)``; a ``str`` first element is a reply to send instead of
        running (history unreadable, a local turn's refused ``@`` references); ``None`` drops the turn
        (inbound text rejected)."""
        from gateway.run import _load_gateway_config
        from approval.yolo import restore_gateway_yolo
        _was_auto_reset, _is_new_session = await self._hmwa_open_session(session_entry, session_key, source)
        restore_gateway_yolo(session_key, session_entry.yolo)  # None: TurnRunner seeds the launch policy
        context = build_session_context(source, self.config, session_entry, event)
        # Session context variables for tools (task-local, concurrency-safe)
        _session_env_tokens = self._set_session_env(context)
        # Self-injected turns (internal=True) persist with a DB-only display_kind: timeline notices, not user bubbles.
        from gateway.response_filters import display_kind_for_event
        persist_user_display_kind = display_kind_for_event(event)
        _redact_pii = False  # privacy.redact_pii, re-read per message
        with suppress(Exception):
            _redact_pii = bool((_load_gateway_config().get("privacy") or {}).get("redact_pii", False))

        # The context prompt render is pinned per session, keyed by a hash of the renderer inputs, so
        # the system prompt cannot drift turn-over-turn; a miss (thread rename, /sethome) re-renders.
        # A LOCAL session (CLI one-shot, ACP, cron run-now, TUI attach) is the operator's own machine:
        # the messaging block ("Source: Local", connected platforms, cron delivery targets) was never
        # part of the classic in-process prompt, and the TUI gateway still builds that prompt in-process.
        # Rendering it here would make every surface hop of one durable session a system-prompt
        # (and prompt-cache) break.
        # Synthetic goal/heartbeat/resume turns carry no prompt inputs of their own, so they reuse the
        # pins exactly like internal events do (and still pass authorization, unlike internal ones).
        _reuse_pins = event.internal or getattr(event, "inherit_channel_pin", False)
        if source.platform != Platform.LOCAL and _reuse_pins and session_key:
            await self._rehydrate_prompt_pins(session_key, session_entry.session_id)
        context_prompt = "" if source.platform == Platform.LOCAL else \
            self._pinned_session_context_prompt(context, _redact_pii, session_key, internal=_reuse_pins)

        # Per-turn notes ride the user message via the api_content sidecar, NOT context_prompt
        # (appending to the ephemeral system prompt forced a full agent rebuild).
        turn_sidecar_notes: list[str] = []
        if _was_auto_reset:
            await self._hmwa_deliver_auto_reset_notice(session_entry, source, turn_sidecar_notes)

        # Keep human text separate from skills, sender metadata, and other model context.
        # With no text (e.g. voice-only), retain the existing enriched-message title fallback.
        title_user_message = event.text or None

        # Auto-load bound skill(s) only on NEW sessions; ongoing ones carry the content in history.
        _auto = getattr(event, "auto_skill", None)
        if _is_new_session and _auto:
            self._hmwa_auto_load_skills(event, _auto, _quick_key, session_key)

        await self._hmwa_acquire_turn_lease(_quick_key, run_generation, session_entry, _session_env_tokens)

        # A turn becomes durable recovery work only after it owns the per-session lease; marking
        # earlier would falsely recover a message that never began processing.
        # A private-reply turn never runs while a marker it cannot clear would resume it in the channel.
        _marked = await self._mark_durable_active_turn(event, session_entry.session_key)
        if not _marked and self._reply_is_private(event) and not await self._private_turn_may_start(session_entry.session_key):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            logger.warning("Not starting a private-reply turn for %s: its session's restart marker stands", session_key)
            self._clear_session_env(_session_env_tokens)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            from gateway.session_results import record_unexecuted_failure
            return record_unexecuted_failure(t("gateway.errors.history_unavailable")), _session_env_tokens

        # An unreadable store is not an empty conversation: stop before the agent invents continuity
        # from []. Restore task-local context here (before the broad cleanup finally).
        try:
            history = await self.async_session_store.load_transcript(session_entry.session_id)
            history = await self._hmwa_run_session_hygiene(
                event, source, session_entry, session_key, history, _quick_key, run_generation,
            )
        except TranscriptReadError:
            self._clear_session_env(_session_env_tokens)
            from gateway.session_results import record_unexecuted_failure
            return record_unexecuted_failure(t("gateway.errors.history_unavailable")), _session_env_tokens

        await self._hmwa_first_contact_notes(source, history, turn_sidecar_notes, internal=event.internal)

        # Voice channel state rides the user message ONLY when changed (in the system prompt it
        # forced a rebuild + prompt-cache re-key per message).
        _vc_note = self._voice_channel_sidecar_note(event, source, session_key)
        if _vc_note:
            turn_sidecar_notes.append(_vc_note)

        # Auto-analyze user images so the model gets a description plus the local path.
        message_text = await self._prepare_profile_scoped_inbound_message_text(
            event=event, source=source, history=history, session_key=session_key,
        )
        if message_text is None:
            # A refused local turn answers with its refusal (session_context_refs.turn_references).
            return getattr(event, "_gateway_turn_refusal", None), _session_env_tokens

        message_text, persist_user_message, persist_user_timestamp = (
            self._hmwa_apply_message_timestamp(event, message_text)
        )

        # Stage the notes (one-shot; consumed in run_sync) AFTER the early-out so an aborted turn
        # cannot leak them into the next turn.
        if turn_sidecar_notes and session_key:
            self._set_pending_turn_sidecar_notes(session_key, turn_sidecar_notes)

        # Bind this run generation to the adapter so deferred post-delivery callbacks are released
        # by the run that registered them. The turn's own event carries it too: a busy follow-up's
        # reply is sent by ``dispatch_shared_busy``'s observer, which holds no session guard and
        # releases the turn's callbacks by this per-turn stamp (``turn_run_generation``).
        event._hermes_run_generation = run_generation
        self._bind_adapter_run_generation(self._delivery_adapter_for(source), session_key, run_generation)
        # Delivery IDs are only unique in their transport namespace. Keyless turns
        # need their own identity, even when another process writes to this session.
        import uuid
        namespace = [source.platform.value, source.profile, source.scope_id,
                     source.chat_id, source.thread_id, str(event.message_id)]
        owner = (str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(namespace)))
                 if event.message_id else str(uuid.uuid4()))
        return self._PreparedTurn(
            history, context_prompt, message_text, persist_user_message, persist_user_timestamp,
            persist_user_display_kind, session_entry.session_id, owner,
            title_user_message=title_user_message,
        ), _session_env_tokens
