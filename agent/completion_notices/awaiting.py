"""Whether a background process will still report back to the agent that spawned it.

The session reapers keep an owner alive while this is true: the notice reaches the model only through that owner's
notification poller, and closing the owner kills the process (``agent_close``).

Pending is read from live state, never estimated with a timer. A notice is pending from the moment its process can
produce it until a consumer has finished routing it:

1. a notifying process is still running;
2. its exit is recorded but the completion is not yet published (``_completion_event`` unset; the registry keeps
   such entries out of pruning);
3. the event sits in ``completion_queue``;
4. a consumer has taken it off the queue and is still routing it (an in-flight hold, taken atomically with the
   dequeue under the queue's own lock and released only after routing returns).

Routing ends by admitting a turn (``running`` then protects the session), requeueing (state 3 again) or dropping the
notice, so every state hands over to the next without a gap and none outlives delivery.
"""

from __future__ import annotations

import collections
import contextlib
import threading

# Owner task id → number of dequeued-but-unrouted events. take_ready increments it under the queue's mutex in the same
# critical section as the dequeue, and awaits_notification reads queue and counter under that mutex too, so a reader
# sees each event either queued or held, never neither. Decrements (release) happen only after any requeue.
_in_flight: collections.Counter = collections.Counter()
_in_flight_lock = threading.Lock()  # always taken after the queue mutex, never before


def _owner(evt) -> str:
    return str(evt.get("owner_task_id") or "") if isinstance(evt, dict) else ""


def _adjust(owners, delta: int) -> None:
    with _in_flight_lock:
        for owner in owners:
            if not owner:
                continue
            _in_flight[owner] += delta
            if _in_flight[owner] <= 0:
                del _in_flight[owner]


def take_ready(queue, timeout: float, *, skip=None, select=None) -> list:
    """Dequeue everything queued (waiting up to ``timeout`` for the first event) and hold each event's owner in the
    same critical section, so no reaper check can observe an event as neither queued nor held. Delegation result
    copies are marked held there too (``agent.subagents.background.mark_copy_held``), so another session's orphan sweep never
    re-offers a copy this poller is still routing. The caller MUST pass the result to ``release`` once routing
    returns.

    A consumer that shares the queue passes both filters, and what they reject keeps its place in the queue:
    ``skip`` (cheap, runs under the mutex) names events that do not end the wait on their own; ``select`` returns
    the events to take from a snapshot, and runs outside the mutex because it may read a store."""
    from agent.subagents.background import completion_copy_id, mark_copy_held

    def ready():
        return any(skip is None or not skip(evt) for evt in queue.queue)

    with queue.not_empty:
        if not (queue.not_empty.wait_for(ready, timeout) if timeout > 0 else ready()):
            return []
        seen = list(queue.queue)
    wanted = {id(evt) for evt in (seen if select is None else select(seen))}
    with queue.not_empty:
        if len(wanted) < len(seen):
            queue.not_empty.notify()  # ``put`` woke only this consumer: pass the wake on towards the owner
        events = [evt for evt in queue.queue if id(evt) in wanted]  # another consumer may have taken some meanwhile
        if events:
            rest = [evt for evt in queue.queue if id(evt) not in wanted]
            queue.queue.clear()
            queue.queue.extend(rest)
            queue.not_full.notify_all()
            _adjust((_owner(e) for e in events), +1)
            for evt in events:
                mark_copy_held(completion_copy_id(evt))
    return events


def release(events) -> None:
    """End the in-flight hold ``take_ready`` took for ``events`` (after any requeue, so coverage is continuous)."""
    if events:
        from agent.subagents.background import completion_copy_id, unmark_copy_held
        _adjust((_owner(e) for e in events), -1)
        for evt in events:
            unmark_copy_held(completion_copy_id(evt))


@contextlib.contextmanager
def drained_for(registry, owns, *, restore=True):
    """Dequeue everything queued for a caller that consumes only the events ``owns`` accepts (the TUI's post-turn
    safety net). Every dequeued event's owner is held — foreign ones too — until the rejected events are back on
    the queue and the accepted ones (yielded) have been routed, so no owner is ever between queue and hold."""
    from tools.process_completion_delivery import requeue_front, routing_lock  # health: allow PLC0415 -- delivery uses take_ready and release from this module
    if restore:
        registry.restore_completions()
    ready = []
    try:
        # A current-turn carrier looks for its copy under the same reservation. A
        # reaper hold alone would still let it see a false empty queue here.
        with routing_lock(registry):
            ready = take_ready(registry.completion_queue, 0)
            mine, foreign = [], []
            try:
                for event in ready:
                    (mine if owns(event) else foreign).append(event)
            except Exception:
                requeue_front(registry, ready)
                raise
            requeue_front(registry, foreign)
        yield mine
    finally:
        release(ready)


def retained_for_delivery(s) -> bool:
    """A finished entry whose completion is not yet published: pruning it would erase the only record that a notice
    is coming, so the registry keeps it until publication."""
    return bool(getattr(s, "_finish_claimed", False)) and not s._completion_event.is_set()


def _notifies(s) -> bool:
    return bool(s.notify_on_complete or (s.watch_patterns and not s._watch_disabled))


def awaits_notification(registry, owner_task_ids) -> bool:
    """Whether a process spawned by one of ``owner_task_ids`` still has a notice on its way. Keyed on the RAW
    spawning owner, the same field agent close kills by, so it survives compression rotating the session key."""
    owners = {o for o in owner_task_ids if o}
    if not owners:
        return False
    # (1) Running. _any_running refreshes checkpoint-recovered entries (outside the registry lock) first, so a
    # recovered PID that died unobserved reads as gone instead of pinning its owner.
    if registry._any_running(lambda s: s.owner_task_id in owners and _notifies(s)):
        return True
    with registry._lock:
        # (2) Exit recorded, completion not yet published. Entries closed without a collected exit (recovered PID
        # gone or reused) set _completion_event too, so they never count.
        if any(s.owner_task_id in owners and s.notify_on_complete and s.exited and not s._completion_event.is_set()
               for store in (registry._running, registry._finished) for s in store.values()):
            return True
    queue = registry.completion_queue
    with queue.mutex:  # (3) queued and (4) in flight, read together: take_ready moves events between them here
        with _in_flight_lock:
            if any(_in_flight.get(o) for o in owners):
                return True
        return any(_owner(evt) in owners for evt in queue.queue)
