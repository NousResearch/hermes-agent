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
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from hermes_cli.config_observer.evaluate import Evaluated, evaluate, measure
from hermes_cli.config_observer.inputs import ObserverContext
from hermes_cli.config_observer.model import (
    POLICY_VERSION, Budget, ConfigSnapshot, DeploymentDescriptor, Layer, Ready, Reason, SnapshotOutcome,
    SnapshotToken, Unavailable, finite_positive, freeze, new_serial, thaw)


@dataclass(frozen=True)
class _ReadySlot:
    descriptor: DeploymentDescriptor
    profile: str
    document: Any        # deeply frozen raw user layer
    generation: tuple    # the writer's own counters for this generation
    serial: int
    deadline: float
    pid: int


@dataclass(frozen=True)
class _DownSlot:
    reason: Reason
    pid: int


_Slot = _ReadySlot | _DownSlot


class PublishedLayers:
    """Slots keyed by ``(backend kind, home key)``. Writers swap whole slots under a short lock;
    readers do a single dict lookup."""

    def __init__(self) -> None:
        self._slots: dict[tuple[str, str], _Slot] = {}
        self._lock = threading.Lock()

    def peek(self, key: tuple[str, str]) -> Optional[_Slot]:
        return self._slots.get(key)

    def put(self, key: tuple[str, str], slot: _Slot) -> None:
        with self._lock:
            self._slots[key] = slot

    def extend(self, key: tuple[str, str], generation: tuple, deadline: float) -> bool:
        """Move a live ready slot of *generation*, published by this process, to *deadline*."""
        with self._lock:
            slot = self._slots.get(key)
            if not isinstance(slot, _ReadySlot) or slot.generation != generation or slot.pid != os.getpid():
                return False
            self._slots[key] = _ReadySlot(slot.descriptor, slot.profile, slot.document, slot.generation,
                                          slot.serial, deadline, slot.pid)
            return True


# This process's slots: what a host's publisher writes and observers peek by default.
_PROCESS_LAYERS = PublishedLayers()


class LayerPublisher:
    """The writer-owned handle a backend reports one deployment kind's generations to.

    ``ttl_seconds`` (how long a published generation stays valid without a renewal) and ``budget``
    (what a published document may hold) are the owners' decisions and have no defaults. The
    backend calls these methods while it holds the lock that orders its own state changes, so a
    revoke and a late publish of the same generation are ordered by the writer, not by the registry.
    """

    def __init__(self, *, kind: str, ttl_seconds: float, budget: Budget,
                 clock: Callable[[], float] = time.monotonic, registry: Optional[PublishedLayers] = None) -> None:
        self._kind = kind
        self._ttl = finite_positive(ttl_seconds, "ttl_seconds")
        self._budget = budget
        self._clock = clock
        self._registry = registry if registry is not None else _PROCESS_LAYERS

    def invalidate(self, home_key: str) -> None:
        """An incomplete generation is about to exist: nothing is valid until the next publish."""
        self._registry.put((self._kind, home_key), _DownSlot(Reason.PUBLISHED_INVALIDATED, os.getpid()))

    def revoke(self, home_key: str) -> None:
        """The writer could not confirm its generation (poll or credential failure)."""
        self._registry.put((self._kind, home_key), _DownSlot(Reason.PUBLISHED_REVOKED, os.getpid()))

    def publish(self, home_key: str, *, profile: str, origin: str, instance: str, document: Any,
                generation: tuple) -> None:
        """Publish a completed generation: a frozen private copy of *document* (the raw user layer
        as the writer serves it), valid for ``ttl_seconds`` from now."""
        refused = measure(document, self._budget, Layer.PUBLISHED)
        if refused is not None or not isinstance(document, dict):
            reason = refused.reason if refused is not None else Reason.UNSUPPORTED_DOCUMENT
            self._registry.put((self._kind, home_key), _DownSlot(reason, os.getpid()))
            return
        slot = _ReadySlot(DeploymentDescriptor(kind=self._kind, origin=origin, instance=instance), profile,
                          freeze(document), tuple(generation), new_serial(), self._clock() + self._ttl, os.getpid())
        self._registry.put((self._kind, home_key), slot)

    def renew(self, home_key: str, generation: tuple) -> bool:
        """Extend the slot of *generation* (a poll confirmed it); False when it is not that live slot."""
        return self._registry.extend((self._kind, home_key), tuple(generation), self._clock() + self._ttl)


def peek_published(ctx: ObserverContext, *, registry: Optional[PublishedLayers] = None,
                   clock: Callable[[], float] = time.monotonic) -> SnapshotOutcome:
    """The snapshot of the generation published for ``ctx``'s deployment and profile, or why not."""
    slot = (registry if registry is not None else _PROCESS_LAYERS).peek((ctx.deployment.kind, ctx.scope.home_key))
    if slot is None:
        return Unavailable(Reason.PUBLISHED_COLD)
    if slot.pid != os.getpid():
        return Unavailable(Reason.FOREIGN_PROCESS)
    if isinstance(slot, _DownSlot):
        return Unavailable(slot.reason)
    if slot.descriptor != ctx.deployment or slot.profile != ctx.scope.profile:
        return Unavailable(Reason.DEPLOYMENT_MISMATCH)
    if clock() > slot.deadline:
        return Unavailable(Reason.PUBLISHED_EXPIRED)
    evaluated = evaluate(thaw(slot.document), {}, ctx.env, ctx.budget)
    if not isinstance(evaluated, Evaluated):
        return evaluated
    token = SnapshotToken(source="published", scope=ctx.scope, deployment=ctx.deployment,
                          layers=(slot.generation, slot.serial), env_generation=ctx.env.generation,
                          policy_version=POLICY_VERSION, serial=new_serial())
    return Ready(ConfigSnapshot(scope=ctx.scope, deployment=ctx.deployment, token=token, document=evaluated.document,
                                diagnostics=evaluated.diagnostics, env_generation=ctx.env.generation,
                                deadline=slot.deadline))
