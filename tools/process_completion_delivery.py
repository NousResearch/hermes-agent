"""Process completion claims shared by tool-boundary and ordinary turn delivery.

Unlike delegation's durable ledger, process notifications are an in-process queue.
Keep the terminal identity after dequeue: observing output is not acknowledgement.
"""
from __future__ import annotations

import asyncio
import threading
import uuid

from agent.completion_notices import awaiting
from agent.completion_notices.rendering import WAKE_NOTICE_KINDS
from gateway import session_finite
from hermes_constants import get_hermes_home
from terminal_backends import hosted_scope

# Also covers lightweight registries constructed with __new__ by embedders/tests.
_LOCK = threading.RLock()


def identity(event: dict) -> tuple:
    home = str(event.get("profile_home") or get_hermes_home())
    process = str(event.get("session_id") or "")
    if event.get("type") == "watch_match":
        # Several matches and the later exit of one process are independent receipts.
        return (home, process, "watch_match", str(event.get("event_id") or ""))
    return (home, process, event.get("started_at", 0))


def _states(registry):
    states = getattr(registry, "_completion_delivery_states", None)
    if states is None:
        states = registry._completion_delivery_states = {}
    return states


def claim(registry, event: dict, consumer: str) -> str | None:
    with _LOCK:
        key = identity(event)
        states = _states(registry)
        consumed = (event.get("type", "completion") == "completion"
                    and registry.is_completion_consumed(event.get("session_id", "")))
        if key in states or consumed:
            return None
        token = f"{consumer}:{uuid.uuid4().hex}"
        states[key] = token
        return token


def acknowledge(registry, event: dict, token: str) -> bool:
    with _LOCK:
        states = _states(registry)
        key = identity(event)
        if states.get(key) != token:
            return False
        states[key] = "delivered"
        return True


def release(registry, event: dict, token: str) -> bool:
    with _LOCK:
        states = _states(registry)
        key = identity(event)
        if states.get(key) != token:
            return False
        del states[key]
        return True


def delivered(registry, event: dict) -> bool:
    with _LOCK:
        return _states(registry).get(identity(event)) == "delivered"


def routing_lock(registry):
    """Use the reservation shared with delegation injection when installed."""
    lock = getattr(registry, "completion_routing_lock", None)
    if lock is not None:
        return lock
    # Compatibility for a registry implementation not yet exposing the shared
    # queue reservation. Install the fallback when possible so later consumers
    # in this process observe the same lock rather than racing its queue.
    try:
        registry.completion_routing_lock = _LOCK
    except (AttributeError, TypeError):
        pass
    return _LOCK


def requeue_front(registry, events) -> None:
    """Restore a failed snapshot ahead of newer events, in original order."""
    events = list(events)
    if not events:
        return
    with routing_lock(registry), registry.completion_queue.not_empty:
        for event in reversed(events):
            registry.completion_queue.queue.appendleft(event)
        registry.completion_queue.not_empty.notify_all()


async def prepare_reservations(registry, prepare):
    """Resolve scope, lineage and config off the gateway loop; cancellation leaves the queue intact."""
    with registry.completion_queue.mutex:
        candidates = list(registry.completion_queue.queue)
    if not candidates:
        return {}
    return await asyncio.to_thread(lambda: {id(event): prepare(event) for event in candidates})


def reserve_watch_events(registry, prepare) -> list[dict]:
    """Prepare eligibility outside the lock, then reserve a bounded queue snapshot.

    Prepared callbacks inspect only in-memory identity/order under the routing lock.
    Newly arrived events keep ordinary fallback; claims still arbitrate any carrier race.
    """
    with registry.completion_queue.mutex:
        candidates = list(registry.completion_queue.queue)
    reservations = {id(event): prepare(event) for event in candidates}
    with routing_lock(registry):
        snapshot = awaiting.take_ready(registry.completion_queue, 0)
        kept, ready = [], []
        try:
            for index, event in enumerate(snapshot):
                kind = event.get("type", "completion")
                reserve = reservations.get(id(event))
                if (not hosted_scope.event_visible(event) or kind == "async_delegation"
                        or session_finite.held_for_finite_turn(str(event.get("session_id") or ""))
                        or (reserve is not None and reserve(snapshot[:index]))):
                    kept.append(event)
                elif kind in {"watch_match", "watch_disabled", "watch_overflow_tripped",
                              "watch_overflow_released", "heartbeat", *WAKE_NOTICE_KINDS}:
                    ready.append(event)
            requeue_front(registry, kept)
            return ready
        except Exception:
            requeue_front(registry, snapshot)
            raise
        finally:
            awaiting.release(snapshot)


async def deliver_watch_match(registry, event, deliver):
    """Arbitrate a stable match with the carrier; only accepted delivery acknowledges it."""
    if event.get("type") != "watch_match" or not event.get("event_id"):
        return await deliver()  # Legacy/non-match notices keep their previous semantics.
    token = claim(registry, event, "gateway-watch")
    if token is None:
        return None if delivered(registry, event) else False
    accepted = False
    try:
        result = await deliver()
        accepted = result is True
        if accepted:
            acknowledge(registry, event, token)
        return result
    finally:
        if not accepted:
            release(registry, event, token)
