"""Published observer slots: generations a writer-owned backend completed, and a lock-free peek.

A deployment whose layer is not a local file (``remote``) is observed only through what its writer
published here: the host attaches a :class:`LayerPublisher` to the backend
(``config_backend.PublishesObserverLayers``), the backend invalidates a home's slot before it
installs an incomplete generation, publishes a generation once it is postprocessed and still
installed, renews it on a confirmed poll and revokes it on a failed one. Each slot is ONE immutable
object (document, generation, deadline, pid), replaced whole, so a peek sees a complete old or new
slot, never a document paired with another generation.

:func:`peek_published` reads one dict entry (no lock: a lock inherited held through ``fork`` can
never block it), refuses a slot published by another process id, and evaluates the frozen layer
with the caller's captured env. It never calls the backend: no fetch, credential, auth lock, poller
or read-base change. The registry holds no reference to backend state. The managed overlay never
applies to a published layer (remote config takes config and locks only from its plane, D18).

Admission epochs (D06) fence late publications: :class:`PublishedLayers` owns one counter per
``(kind, home key)``. ``revoke`` increments it; ``publish``/``renew`` carry the epoch their
request was admitted at and swap a slot only while it is still current, under the same lock.
Freshness comes only from the plane: a slot's deadline is ``confirmed_at + ttl`` of the remote
confirmation it descends from, never the publish time, and a renewal only moves it forward.
``PublishedLayers._lock`` is the last lock of the observer's total order: nothing is acquired
while holding it (the lifecycle registry lock, when nested, is taken before it).
"""
from __future__ import annotations

import dataclasses
import os
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Optional

from hermes_cli.config_observer.evaluate import Evaluated, evaluate, measure, refusal
from hermes_cli.config_observer.inputs import ObserverContext
from hermes_cli.config_observer.model import (
    POLICY_VERSION, Budget, Code, ConfigSnapshot, DeploymentDescriptor, Layer, Ready, Reason, SnapshotOutcome,
    SnapshotToken, Unavailable, finite_positive, freeze, new_serial, thaw)


@dataclass(frozen=True)
class _ReadySlot:
    descriptor: DeploymentDescriptor
    profile: str
    document: Any        # deeply frozen raw user layer
    generation: tuple    # the writer's own counters for this generation
    serial: int
    deadline: float      # confirmed_at + ttl of the remote confirmation this generation descends from
    pid: int
    admission_epoch: int


@dataclass(frozen=True)
class _DownSlot:
    reason: Reason
    pid: int


_Slot = _ReadySlot | _DownSlot

# Every registry of this process, so a forked child can replace locks its parent's threads held.
_REGISTRIES: weakref.WeakSet[PublishedLayers] = weakref.WeakSet()


def _reset_registry_locks_in_child() -> None:
    for registry in list(_REGISTRIES):
        registry._reset_lock_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_registry_locks_in_child)


class PublishedLayers:
    """Slots and admission epochs keyed by ``(backend kind, home key)``. Writers swap whole slots
    under a short lock; readers do a single dict lookup. A forked child gets a fresh lock
    (``os.register_at_fork``), so a lock some parent thread held across ``fork`` never blocks the
    child's publisher. Under the lock only values are read and swapped (no callback, no freeze)."""

    def __init__(self) -> None:
        self._slots: dict[tuple[str, str], _Slot] = {}
        self._epochs: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()
        _REGISTRIES.add(self)

    def _reset_lock_after_fork(self) -> None:
        self._lock = threading.Lock()

    def peek(self, key: tuple[str, str]) -> Optional[_Slot]:
        return self._slots.get(key)

    def epoch(self, key: tuple[str, str]) -> int:
        """The current admission epoch (a value read, no lock)."""
        return self._epochs.get(key, 0)

    def put(self, key: tuple[str, str], slot: _Slot) -> None:
        with self._lock:
            self._slots[key] = slot

    def put_at(self, key: tuple[str, str], slot: _Slot, expected_epoch: int) -> bool:
        """Swap in *slot* only while *expected_epoch* is still the key's admission epoch."""
        with self._lock:
            if self._epochs.get(key, 0) != expected_epoch:
                return False
            self._slots[key] = slot
            return True

    def revoke(self, key: tuple[str, str], reason: Reason = Reason.PUBLISHED_REVOKED) -> int:
        """Close admission: a new epoch (every publication admitted before it is refused) and a down slot."""
        with self._lock:
            epoch = self._epochs.get(key, 0) + 1
            self._epochs[key] = epoch
            self._slots[key] = _DownSlot(reason, os.getpid())
            return epoch

    def extend(self, key: tuple[str, str], generation: tuple, deadline: float, expected_epoch: int) -> bool:
        """True when the live ready slot of *generation*, published by this process, is still at
        *expected_epoch*; its deadline then moves to *deadline* when that is later (never earlier)."""
        with self._lock:
            slot = self._slots.get(key)
            if (not isinstance(slot, _ReadySlot) or slot.generation != generation or slot.pid != os.getpid()
                    or slot.admission_epoch != expected_epoch or self._epochs.get(key, 0) != expected_epoch):
                return False
            if deadline > slot.deadline:
                self._slots[key] = dataclasses.replace(slot, deadline=deadline)
            return True


# This process's slots: what a host's publisher writes and observers peek by default.
_PROCESS_LAYERS = PublishedLayers()


class LayerPublisher:
    """The writer-owned handle a backend reports one deployment kind's generations to.

    ``ttl_seconds`` (how long a confirmed generation stays valid without a new confirmation) and
    ``budget`` (what a published document may hold) are the owners' decisions and have no defaults.
    ``clock`` is the one monotonic clock both the confirmation instants (:meth:`now`) and the host's
    peeks use. ``admission`` is the host's lifecycle (``revoke_published``, ``confirm_published``):
    with it a revoke also marks the home awaiting confirmation and a confirmation reopens it; None
    (a publisher without host) keeps only the epochs. ``bound=False`` is a publisher attached while
    the deployment bootstrap is still running: no lease is issued until :meth:`bind_identity`.
    The backend calls these methods while it holds the lock that orders its own state changes.
    None of them raises into that writer: a generation that cannot be published (over the budget,
    nested deeper than the interpreter can freeze, a failing clock) becomes a down slot.
    """

    def __init__(self, *, kind: str, ttl_seconds: float, budget: Budget,
                 clock: Callable[[], float] = time.monotonic, registry: Optional[PublishedLayers] = None,
                 admission: Any = None, bound: bool = True) -> None:
        self._kind = kind
        self._ttl = finite_positive(ttl_seconds, "ttl_seconds")
        self._budget = budget
        self._clock = clock
        self._registry = registry if registry is not None else _PROCESS_LAYERS
        self._admission = admission
        self._bound = bound

    def now(self) -> float:
        """The publisher's clock: the instant a remote confirmation is received."""
        return self._clock()

    def identity_bound(self) -> bool:
        """False while the deployment identity this publisher serves is still being bootstrapped."""
        return self._bound

    def bind_identity(self) -> None:
        """The bootstrap finished: retire every epoch handed out while pending, then issue leases."""
        if self._bound:
            return
        for key in [k for k in list(self._registry._slots) if k[0] == self._kind]:
            self._registry.revoke(key, Reason.PUBLISHED_INVALIDATED)
        self._bound = True

    def active_epoch(self, home_key: str) -> int:
        """The admission epoch a request for *home_key* starts in (a value read, no lock)."""
        return self._registry.epoch((self._kind, home_key))

    def invalidate(self, home_key: str) -> None:
        """An incomplete generation is about to exist: nothing is valid until the next publish.
        The admission epoch stays: an install retires the document, not the admission."""
        self._registry.put((self._kind, home_key), _DownSlot(Reason.PUBLISHED_INVALIDATED, os.getpid()))

    def revoke(self, home_key: str) -> None:
        """The writer could not confirm its generation (poll or credential failure): new epoch, down slot."""
        if self._admission is not None:
            self._admission.revoke_published(self._registry, self._kind, home_key)
        else:
            self._registry.revoke((self._kind, home_key))

    def confirm(self, home_key: str, expected_epoch: int) -> bool:
        """An authenticated confirmation admitted at *expected_epoch* arrived: reopen the host's
        admission for that epoch (never freshness). True without a host lifecycle."""
        if self._admission is None:
            return True
        return self._admission.confirm_published(self._registry, self._kind, home_key, expected_epoch)

    def publish(self, home_key: str, *, profile: str, origin: str, instance: str, document: Any,
                generation: tuple, expected_epoch: int, confirmed_at: float) -> None:
        """Publish a completed generation: a frozen private copy of *document* (the raw user layer
        as the writer serves it), valid until ``confirmed_at + ttl``, swapped in only while
        *expected_epoch* is still the home's admission epoch."""
        key = (self._kind, home_key)
        self._registry.put_at(key, self._slot(profile, origin, instance, document, generation, expected_epoch,
                                              confirmed_at), expected_epoch)

    def _slot(self, profile: str, origin: str, instance: str, document: Any, generation: tuple,
              expected_epoch: int, confirmed_at: float) -> _Slot:
        try:
            deadline = float(confirmed_at) + self._ttl
            if self._clock() > deadline:
                return _DownSlot(Reason.PUBLISHED_EXPIRED, os.getpid())
            refused = measure(document, self._budget, Layer.PUBLISHED)
            if refused is not None or not isinstance(document, dict):
                reason = refused.reason if refused is not None else Reason.UNSUPPORTED_DOCUMENT
                return _DownSlot(reason, os.getpid())
            return _ReadySlot(DeploymentDescriptor(kind=self._kind, origin=origin, instance=instance), profile,
                              freeze(document), tuple(generation), new_serial(), deadline, os.getpid(),
                              expected_epoch)
        except RecursionError:  # an owner max_depth deeper than the interpreter can freeze
            return _DownSlot(Reason.BUDGET_EXCEEDED, os.getpid())
        except Exception:  # health: allow BLE001 -- the writer's read must never see a publisher failure
            return _DownSlot(Reason.PUBLISH_FAILED, os.getpid())

    def renew(self, home_key: str, generation: tuple, *, expected_epoch: int, confirmed_at: float) -> bool:
        """A confirmation of *generation* received at *confirmed_at*: move its live slot's deadline to
        ``confirmed_at + ttl`` (forward only). False when that is already past, when it is not that
        live slot at *expected_epoch*, or the renewal failed (the backend then publishes again)."""
        try:
            deadline = float(confirmed_at) + self._ttl
            if self._clock() > deadline:
                return False
        except Exception:  # health: allow BLE001 -- a failing clock is a failed renewal, never the writer's error
            return False
        return self._registry.extend((self._kind, home_key), tuple(generation), deadline, expected_epoch)


def peek_published(ctx: ObserverContext, *, registry: Optional[PublishedLayers] = None,
                   clock: Callable[[], float] = time.monotonic) -> SnapshotOutcome:
    """The snapshot of the generation published for ``ctx``'s deployment, profile and admission
    epoch, or why not. A file deployment is never served from a slot."""
    if ctx.capability.reads_files:
        return Unavailable(Reason.DEPLOYMENT_MISMATCH)
    layers = registry if registry is not None else _PROCESS_LAYERS
    key = (ctx.deployment.kind, ctx.scope.home_key)
    slot = layers.peek(key)
    if slot is None:
        return Unavailable(Reason.PUBLISHED_COLD)
    if slot.pid != os.getpid():
        return Unavailable(Reason.FOREIGN_PROCESS)
    if isinstance(slot, _DownSlot):
        return Unavailable(slot.reason)
    if slot.descriptor != ctx.deployment or slot.profile != ctx.scope.profile:
        return Unavailable(Reason.DEPLOYMENT_MISMATCH)
    if slot.admission_epoch != ctx.admission_epoch or layers.epoch(key) != ctx.admission_epoch:
        return Unavailable(Reason.PUBLISHED_REVOKED)
    if clock() > slot.deadline:
        return Unavailable(Reason.PUBLISHED_EXPIRED)
    try:
        evaluated = evaluate(thaw(slot.document), {}, ctx.env, ctx.budget)
    except RecursionError:  # the thaw, on a call stack deeper than the publisher's
        return refusal(Code.DEPTH_EXCEEDED, Layer.PUBLISHED)
    if not isinstance(evaluated, Evaluated):
        return evaluated
    token = SnapshotToken(source="published", scope=ctx.scope, deployment=ctx.deployment,
                          layers=(slot.generation, slot.serial, slot.admission_epoch),
                          env_generation=ctx.env.generation, policy_version=POLICY_VERSION, serial=new_serial())
    return Ready(ConfigSnapshot(scope=ctx.scope, deployment=ctx.deployment, token=token, document=evaluated.document,
                                diagnostics=evaluated.diagnostics, env_generation=ctx.env.generation,
                                deadline=slot.deadline))
