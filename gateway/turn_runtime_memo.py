"""One model/credential resolution per gateway turn.

The hygiene pre-check resolves the session's runtime off the event loop and parks it for the turn;
the turn's worker takes it (once) when nothing the resolver reads has changed, else resolves afresh.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
import time
from contextvars import ContextVar
from typing import Any, Optional

logger = logging.getLogger("gateway.run")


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
        if policy is not None and getattr(policy, "source", None) == "bot_room":
            # A room reads its member profile only inside the worker's policy scope; the hygiene
            # check, outside it, resolved the room's frozen route. Never pair the two.
            return None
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
