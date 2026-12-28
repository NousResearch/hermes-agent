"""Which profile a memory-provider call or hook belongs to (#140058).

On a multiplexed gateway every served profile's turns run in one process. Each agent's manager owns
its own provider instance, bound by ``initialize_all`` to one profile home; the provider-side half of
the rule is the multiplexing contract in ``agent/memory_provider.py``. The manager's half lives here:

- a tool call or lifecycle hook runs only when the caller explicitly names the profile the manager was
  initialized for (the context's HERMES_HOME override, or the home its secret scope was built for).
  On a multiplexed process a caller that names no profile is refused, never resolved to the process's
  own profile; a single-profile process falls back to its home as before;
- one provider instance serves one profile: a plugin that hands several agents the same instance is
  refused for every profile after the first, instead of being rebound to it.

Refusals log the check's code and both homes (errors.log on every host, gateway.log on a gateway); the
model/chat only ever sees a generic refusal.
"""

from __future__ import annotations

import logging
import threading
import weakref
from typing import Any, Callable, Optional

from hermes_cli.plugin_host import is_hosted_object

logger = logging.getLogger(__name__)

CALLER_PROFILE_REFUSAL = "memory_caller_profile_unresolved"
SHARED_INSTANCE_REFUSAL = "memory_provider_instance_shared"

# id(provider) -> (weak instance reference, profile home key, weak manager references). Keyed by identity, never
# by the provider's own __hash__/__eq__: an unhashable or value-equal provider is still tracked.
_claims: dict[int, tuple[weakref.ref, str, list[weakref.ref]]] = {}
_claims_lock = threading.RLock()  # reentrant: a weakref callback can fire from GC inside the lock
# A no-weakref provider is kept alive by its managers. Weak manager refs keep its home
# claim until the last live manager is gone, without pinning the provider itself.
_no_weakref_claims: dict[int, tuple[str, list[weakref.ref]]] = {}


def refused_tool_message(tool_name: str) -> str:
    """What the model/chat sees for a refused memory tool call: no check name, no home paths."""
    return f"Memory tool '{tool_name}' refused. Ask the operator to check `hermes logs errors`."


def _home_key(home: Any) -> Optional[str]:
    if not home:
        return None
    from hermes_constants import hermes_home_key
    try:
        return hermes_home_key(home)
    except (OSError, RuntimeError, ValueError):  # unresolvable path: no key, so the call is refused
        return None


def _explicit_caller_home() -> Optional[str]:
    """The profile the caller's context names: its HERMES_HOME override, else the home its secret
    scope was built for. None when the context names no profile (``get_hermes_home()`` would only fall
    back to the process home, which proves nothing on a multiplexed process)."""
    from agent.secret_scope import current_secret_scope_home
    from hermes_constants import get_hermes_home_override
    return get_hermes_home_override() or current_secret_scope_home()


def _refuse(label: str, reason: str, caller_home: Any, bound_home: Any, multiplexed: bool) -> None:
    logger.warning("Memory %s refused (%s): %s; caller profile home %r, provider bound to %r, multiplexed=%s",
                   label, CALLER_PROFILE_REFUSAL, reason, caller_home, bound_home, multiplexed)


def bound_scope(hermes_home: Any, agent_identity: Any = None) -> dict[str, Any]:
    """What ``initialize_all`` records for ``caller_scope``: the bound home's key is resolved once
    here, so each call only resolves the caller's."""
    return {"hermes_home": hermes_home, "agent_identity": agent_identity, "home_key": _home_key(hermes_home)}


def caller_scope(bound: Optional[dict[str, Any]], label: str) -> Optional[dict[str, Any]]:
    """Provider kwargs naming the calling profile, or None when the call/hook must be refused.

    ``bound`` is what ``initialize_all`` recorded (``bound_scope``); ``label`` names the call in the
    log (``tool <name>`` / ``hook <name>``)."""
    from agent.secret_scope import is_multiplex_active
    bound = bound or {}
    bound_home = bound.get("hermes_home")
    multiplexed = is_multiplex_active()
    caller_home = _explicit_caller_home()
    if caller_home is None:
        if multiplexed:
            _refuse(label, "the caller names no profile on a process serving several", None, bound_home, multiplexed)
            return None
        from hermes_constants import get_hermes_home
        caller_home = str(get_hermes_home())  # single-profile process: its own home is the only one
    if not bound_home:
        if multiplexed:
            _refuse(label, "the memory manager recorded no profile", caller_home, None, multiplexed)
            return None
        return {"hermes_home": str(caller_home)}
    caller_key = _home_key(caller_home)
    if caller_key is None or caller_key != (bound.get("home_key") or _home_key(bound_home)):
        _refuse(label, "the caller's profile is not the one its provider was initialized for",
                caller_home, bound_home, multiplexed)
        return None
    scope: dict[str, Any] = {"hermes_home": str(bound_home)}
    if bound.get("agent_identity"):
        scope["agent_identity"] = bound["agent_identity"]
    return scope


class SessionHistory:
    def __init__(self, session_id: str, home: str,
                 scrub: Callable[[list[tuple[str, str]]], list[tuple[str, str]]]) -> None:
        self._scrub = scrub
        self.session_id = session_id
        self._scope = bound_scope(home, None)

    def read(self, limit: int) -> tuple[tuple[str, str], ...]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Memory history limit must be between 1 and 100")
        session_id = self.session_id
        verified = caller_scope(self._scope, "memory history") if session_id else None
        if verified is None:
            return ()
        from pathlib import Path
        from persistence.conversation.messages import TranscriptRead
        from persistence_assembly import open_persistence_reader, profile_scope, store_exists

        scope = profile_scope(home=Path(verified["hermes_home"]))
        if not store_exists(scope):
            return ()
        with open_persistence_reader(scope.profile_dir) as reader:
            rows = reader.messages.read_transcript(session_id, TranscriptRead(limit=limit, latest=True))
            texts = [(row.role, row.content) for row in rows if row.role in ("user", "assistant")
                     and isinstance(row.content, str) and not row.display_kind]
        return tuple(self._scrub(texts))


def _forget(pid: int, ref: weakref.ref) -> None:
    # Only this dead instance's own entry: once it is collected its id() can be reused by a new
    # provider whose claim already replaced the entry, and that claim must survive.
    with _claims_lock:
        if _claims.get(pid, (None,))[0] is ref:
            del _claims[pid]


def _forget_no_weakref(pid: int, dead: weakref.ref) -> None:
    with _claims_lock:
        entry = _no_weakref_claims.get(pid)
        if entry is None or not any(ref is dead for ref in entry[1]):
            return
        live = [ref for ref in entry[1] if ref is not dead and ref() is not None]
        if live:
            _no_weakref_claims[pid] = (entry[0], live)
        else:
            del _no_weakref_claims[pid]


def claim_instance(provider: Any, home: Any, *, manager: Any = None) -> bool:
    """Record that ``provider`` (the instance) is bound to ``home``. False when another profile
    already bound this same live instance — whatever the multiplex flag says (#146293).
    No-weakref instances can be tracked through a live manager that holds them;
    read-only managers require exclusive ownership even within one profile.

    Rebinding was only ever guarded on the multiplex flag, so a multi-profile host with
    multiplexing off (WebUI, desktop, an embedding app) silently re-pointed an instance another
    live agent was still using: cross-profile memory reads/writes with nothing logged. A
    single-profile process is otherwise unaffected."""
    from agent.secret_scope import is_multiplex_active
    if manager is not None and manager.read_only and is_hosted_object(provider):
        # Proxy identity cannot prove exclusive ownership of the underlying hosted instance.
        logger.warning("Read-only memory provider refused (memory_provider_hosted_read_only_unsupported): "
                       "hosted providers cannot guarantee an isolated child instance; child memory is disabled")
        return False
    key = _home_key(home) or str(home)
    multiplexed = is_multiplex_active()
    pid = id(provider)
    with _claims_lock:
        entry = _claims.get(pid)
        owner = entry[1] if entry is not None and entry[0]() is provider else None
        previous = _no_weakref_claims.get(pid)
        manager_refs = entry[2] if owner is not None else previous[1] if previous else []
        owners = [ref() for ref in manager_refs if ref() is not None]
        if manager is not None and (
            (manager.read_only and (any(other is not manager for other in owners)
                                   or (owner is not None and not owners)))
            or any(other is not manager and other.read_only for other in owners)
        ):
            logger.warning("Memory provider '%s' refused (%s): a read-only child requires its own "
                           "provider instance; this instance is already claimed by another manager",
                           getattr(provider, "name", "?"), SHARED_INSTANCE_REFUSAL)
            return False
        if owner is not None and owner != key:
            logger.warning("Memory provider '%s' refused for profile home %r (%s): this same provider instance "
                           "is already bound to %r; a provider must give every agent its own instance",
                           getattr(provider, "name", "?"), str(home), SHARED_INSTANCE_REFUSAL, owner)
            return False
        try:
            ref = weakref.ref(provider, lambda dead, pid=pid: _forget(pid, dead))
        except TypeError:
            if multiplexed:
                logger.warning("Memory provider '%s' refused for profile home %r (%s): the instance can't be "
                               "tracked (no weak reference support), so sharing it can't be ruled out",
                               getattr(provider, "name", "?"), str(home), SHARED_INSTANCE_REFUSAL)
                return False
            # In non-multiplexed hosts, a manager can anchor a claim even when the
            # provider has no weakref slot. This also covers hosts serving multiple homes.
            if manager is not None:
                previous = _no_weakref_claims.get(pid)
                live = [ref for ref in previous[1] if ref() is not None] if previous else []
                if previous is not None and live and previous[0] != key:
                    logger.warning("Memory provider '%s' refused for profile home %r (%s): this same provider "
                                   "instance is already bound to %r; a provider must give every agent its own "
                                   "instance", getattr(provider, "name", "?"), str(home),
                                   SHARED_INSTANCE_REFUSAL, previous[0])
                    return False
                ref = weakref.ref(manager, lambda dead, pid=pid: _forget_no_weakref(pid, dead))
                _no_weakref_claims[pid] = (key, [*live, ref])
            # Preserve the historical direct-call fallback without an owning manager.
            return True
        refs = [ref for ref in manager_refs if ref() is not None]
        if manager is not None and not any(other is manager for other in owners):
            refs.append(weakref.ref(manager))
        _claims[pid] = (ref, key, refs)
    return True


def serves_caller(provider: Any, label: str) -> bool:
    """False when ``provider`` (the instance) is bound to a profile other than the caller's: a
    profile whose manager was refused this instance must get no service from it on any other
    route either (the tools its plugin registered through ``ctx``), never the owner's store (#147659).
    An instance nobody has claimed yet is not refused here; its manager's own checks still run."""
    pid = id(provider)
    with _claims_lock:
        entry = _claims.get(pid)
        owner = entry[1] if entry is not None and entry[0]() is provider else None
    if owner is None:
        return True
    from agent.secret_scope import is_multiplex_active
    from hermes_constants import get_hermes_home
    multiplexed = is_multiplex_active()
    caller_home = _explicit_caller_home()
    if caller_home is None and multiplexed:
        _refuse(label, "the caller names no profile on a process serving several", None, owner, multiplexed)
        return False
    caller_home = caller_home or str(get_hermes_home())
    if _home_key(caller_home) == owner:
        return True
    _refuse(label, "the provider instance is bound to another profile", caller_home, owner, multiplexed)
    return False


def in_owner_home(bound: Optional[dict[str, Any]], fn: Callable[[], Any]) -> Callable[[], Any]:
    """``fn`` run under the owning profile's HERMES_HOME override, set explicitly: a background
    worker must not depend on the submitter's context having carried it."""
    home = (bound or {}).get("hermes_home")
    if not home:
        return fn

    def _run() -> Any:
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        token = set_hermes_home_override(str(home))
        try:
            return fn()
        finally:
            reset_hermes_home_override(token)
    return _run
