"""The observer host's registry: one immutable registration per authorized profile home, and the events
that close or reopen its admission. No I/O, no backend import, no logging.

A registration says whether the host still serves the profile (``host_allowed``), whether its captured
env/policy is stale (``needs_capture``, also while an owner mutation is in flight: ``updating``),
whether a credential/poll event left it waiting for the plane (``awaiting_confirmation``) and whether
the process deployment changed under it (``restart_required``). Its ``context`` is the owner's capture
(None: cold, never captured). Every change swaps the whole registration under ``_REGISTRY_LOCK`` and,
when admission must close, increments the home's admission epoch in ``PublishedLayers`` (the epoch
owner) while still holding it. Lock order (§7.2): ``_REGISTRY_LOCK`` is the penultimate lock of the
observer's total order; only ``PublishedLayers._lock`` may be taken under it, and it is never taken
under that one. Readers look a registration up without any lock.
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from hermes_cli.config_observer.inputs import ObserverContext
from hermes_cli.config_observer.published import _PROCESS_LAYERS, PublishedLayers


class InvalidationCause(str, Enum):
    CREDENTIALS = "credentials"
    ENV = "env"
    POLICY = "policy"
    DEPLOYMENT = "deployment"
    PROFILE_REMOVED = "profile_removed"
    SHUTDOWN = "shutdown"


@dataclass(frozen=True)
class Registration:
    home_key: str
    kind: str                                  # the deployment kind this registration's epochs live under
    pid: int
    host_allowed: bool = True
    context: Optional[ObserverContext] = None  # None: cold (no capture yet, or a remote home not warm here)
    needs_capture: bool = False
    awaiting_confirmation: bool = False
    restart_required: bool = False
    updating: int = 0                          # nesting count of owner mutations in flight
    auth_paths: frozenset = frozenset()


_REGISTRY_LOCK = threading.Lock()
_REGISTRY: dict[str, Registration] = {}
_RECAPTURE: Optional[Callable[[Optional[str]], None]] = None  # the host's recapture, set while it runs
_LOCAL = threading.local()  # .recapturing: an owner hook inside a recapture neither closes nor recaptures


def _reset_registry_in_child() -> None:
    """A forked child neither serves its parent's registrations nor waits on its parent's lock."""
    global _REGISTRY_LOCK, _RECAPTURE
    _REGISTRY_LOCK = threading.Lock()
    _REGISTRY.clear()
    _RECAPTURE = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_registry_in_child)


def lookup(home_key: str) -> Optional[Registration]:
    """The current registration (one dict read, no lock)."""
    return _REGISTRY.get(home_key)


def registrations() -> dict[str, Registration]:
    return dict(_REGISTRY)


_ANY = object()


def register(registration: Registration, *, expected: Any = _ANY) -> bool:
    """Swap in *registration*; with *expected* (a registration, or None for "absent"), only while that is
    still the current one."""
    with _REGISTRY_LOCK:
        if expected is not _ANY and _REGISTRY.get(registration.home_key) is not expected:
            return False
        _REGISTRY[registration.home_key] = registration
        return True


def set_recapture(callback: Optional[Callable[[Optional[str]], None]]) -> None:
    global _RECAPTURE
    _RECAPTURE = callback


def clear() -> None:
    """Drop every registration (shutdown), closing each admission first."""
    revoke_all_observers(cause=InvalidationCause.SHUTDOWN)
    with _REGISTRY_LOCK:
        _REGISTRY.clear()


def _closed(reg: Registration, cause: InvalidationCause) -> Registration:
    if cause is InvalidationCause.CREDENTIALS:
        return dataclasses.replace(reg, awaiting_confirmation=True)
    if cause in (InvalidationCause.ENV, InvalidationCause.POLICY):
        return dataclasses.replace(reg, needs_capture=True)
    if cause is InvalidationCause.DEPLOYMENT:
        return dataclasses.replace(reg, restart_required=True)
    return dataclasses.replace(reg, host_allowed=False, context=None)


def _revoke_locked(home_key: str, cause: InvalidationCause, registry: PublishedLayers,
                   kind: Optional[str] = None) -> None:
    reg = _REGISTRY.get(home_key)
    if reg is not None:
        _REGISTRY[home_key] = _closed(reg, cause)
        kind = kind or reg.kind
    if kind is not None:
        registry.revoke((kind, home_key))


def revoke_observer_home(home_key: str, *, cause: InvalidationCause) -> None:
    """Close *home_key*'s admission now: a new epoch (late publications and confirmations of the old one
    are refused) and the registration flag *cause* implies."""
    with _REGISTRY_LOCK:
        _revoke_locked(home_key, cause, _PROCESS_LAYERS)


def revoke_all_observers(*, cause: InvalidationCause) -> None:
    with _REGISTRY_LOCK:
        for home_key in list(_REGISTRY):
            _revoke_locked(home_key, cause, _PROCESS_LAYERS)


def revoke_auth_path(auth_path: Path) -> None:
    """An auth store is about to be written: revoke exactly the homes whose capture depends on it."""
    if not _REGISTRY:
        return
    target = str(Path(auth_path).resolve(strict=False))
    with _REGISTRY_LOCK:
        for home_key, reg in list(_REGISTRY.items()):
            if target in reg.auth_paths:
                _revoke_locked(home_key, InvalidationCause.CREDENTIALS, _PROCESS_LAYERS)


def revoke_published(registry: PublishedLayers, kind: str, home_key: str) -> None:
    """The writer lost its confirmation (poll error, credential failure, PATCH 401/403): mark the home
    awaiting confirmation and open a new epoch, registry lock first."""
    with _REGISTRY_LOCK:
        _revoke_locked(home_key, InvalidationCause.CREDENTIALS, registry, kind)


def confirm_observer_home(home_key: str, expected_epoch: int) -> bool:
    return confirm_published(_PROCESS_LAYERS, None, home_key, expected_epoch)


def confirm_published(registry: PublishedLayers, kind: Optional[str], home_key: str, expected_epoch: int) -> bool:
    """An authenticated confirmation of a request admitted at *expected_epoch*: re-admit the captured context
    at that epoch when the host still serves the profile, its capture is current, it is this process's and
    the epoch is still the current one. Never reopens a removed, stale or restart-bound registration."""
    with _REGISTRY_LOCK:
        reg = _REGISTRY.get(home_key)
        if (reg is None or not reg.host_allowed or reg.needs_capture or reg.updating or reg.restart_required
                or reg.context is None or reg.pid != os.getpid() or (kind is not None and kind != reg.kind)
                or registry.epoch((reg.kind, home_key)) != expected_epoch):
            return False
        context = (reg.context if reg.context.admission_epoch == expected_epoch
                   else dataclasses.replace(reg.context, admission_epoch=expected_epoch))
        _REGISTRY[home_key] = dataclasses.replace(reg, context=context, awaiting_confirmation=False)
        return True


def _recapture_keys(keys: list[str]) -> None:
    recapture = _RECAPTURE
    if recapture is None or not keys:
        return
    _LOCAL.recapturing = True
    try:
        for key in keys:
            recapture(key)
    finally:
        _LOCAL.recapturing = False


def profile_removed(home: Any) -> None:
    """A profile leaves this host (tombstone, delete, rename's old/new name, unserve): close its admission;
    no later confirmation reopens it, only a new registration by its owner."""
    if not _REGISTRY:
        return
    from hermes_constants import hermes_home_key
    revoke_observer_home(hermes_home_key(home), cause=InvalidationCause.PROFILE_REMOVED)


def profile_ready(home: Any) -> None:
    """The lifecycle writer finished preparing *home* (served, created, imported, renamed, rolled back):
    capture it now when a host runs in this process. Never called from a request."""
    if getattr(_LOCAL, "recapturing", False):
        return
    from hermes_constants import hermes_home_key
    _recapture_keys([hermes_home_key(home)])


def _bracket(home_keys: Optional[list[str]], step: int) -> list[str]:
    with _REGISTRY_LOCK:
        keys = list(_REGISTRY) if home_keys is None else [k for k in home_keys if k in _REGISTRY]
        for key in keys:
            reg = _REGISTRY[key]
            _REGISTRY[key] = dataclasses.replace(reg, updating=max(0, reg.updating + step), needs_capture=True)
            if step > 0:
                _PROCESS_LAYERS.revoke((reg.kind, key))
        return [k for k in keys if _REGISTRY[k].updating == 0]


@contextlib.contextmanager
def owner_mutation(home: Any = None) -> Iterator[None]:
    """Bracket an owner's change of env/policy/secrets for *home* (None: every registration). Admission
    closes before the change; only the outermost bracket that completes asks the host to capture again,
    after the change and outside every lock. A failed change leaves the homes unavailable."""
    if not _REGISTRY or getattr(_LOCAL, "recapturing", False):
        yield
        return
    from hermes_constants import hermes_home_key
    keys = None if home is None else [hermes_home_key(home)]
    _bracket(keys, +1)
    ok = False
    try:
        yield
        ok = True
    finally:
        done = _bracket(keys, -1)
        if ok:
            _recapture_keys(done)
