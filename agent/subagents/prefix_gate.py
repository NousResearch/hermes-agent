"""Prompt-cache warm-up gate for batch subagents (``delegation.prefix_stagger_seconds``).

Siblings in one batch send the same tools[] and system prompt; only their first user turn (context, then
goal) differs. Launched together,
every child's first request misses the provider cache and pays the full prefix. A provider cache entry is
readable once the writing response starts streaming, so the gate splits the batch into cohorts (children
expected to share one cache entry, see ``_cohort_key``) and lets each cohort's first child (its leader) run at
once. It holds the rest of that cohort until the leader's first response has started, it has finished, or the
cap elapses, whichever comes first. The wait is gone the moment the cache can be read, so the cost of opting in
is one time-to-first-token, not a fixed per-child sleep. An uncached or differently routed task 0 no longer
leaves later cache-sharing siblings ungated, and one cohort's leader never holds another cohort's members. A child
whose credential is only picked when it starts (a pool with several entries) joins no cohort: its pre-lease key says
nothing about the account its request will use.

Children that start with shared skills or files (``shared_start``) are gated whatever that setting says: the call asked
for one shared block, and launched together each would pay for all of it. Their cohort also keys on that material and on
the tasks they wait for (``after``), and covers every route, since automatic provider caches serve it too.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any, Callable, Optional

from agent.model_metadata_memo_keys import endpoint_memo_key
from agent.subagents import after, shared_start

# Set by the streaming paths on the first chunk of a response (chat completions and Responses).
_FIRST_CHUNK_ACTIVITY = "receiving stream response"
_POLL_S = 0.05
_SHARED_START_WAIT_S = 30.0  # the cap for children sharing material when ``prefix_stagger_seconds`` is off


def _route_key(child: Any) -> tuple:
    return tuple(getattr(child, attr, None) for attr in ("provider", "base_url", "model", "api_mode"))


def _digest(value: Any) -> Optional[str]:
    return None if value is None else hashlib.sha256(repr(value).encode("utf-8")).hexdigest()


def _cohort_key(child: Any) -> tuple:
    """Children with equal keys are expected to share one provider cache entry: same route, same account scope
    (profile home and credential) and same frozen prefix (system prompt and tool names). The credential is keyed by
    ``endpoint_memo_key``, which never calls a token source: a string key by its fingerprint, a token source by
    its stable ``cache_identity`` (key_cmd, MiniMax OAuth), any other callable by object identity, so only children
    holding that one object share it. A scheduling heuristic, not proof of identical request bytes: a false match
    costs at most one wait, and request bytes are never touched."""
    tools = getattr(child, "tools", None) or ()
    tool_names = tuple(sorted(str((t.get("function") or {}).get("name")) for t in tools if isinstance(t, dict)))
    shared = shared_start.of(child)
    return (_route_key(child), str(getattr(child, "_delegate_profile_home", None)),
            endpoint_memo_key("", getattr(child, "api_key", None))[1],
            _digest(getattr(child, "ephemeral_system_prompt", None)), tool_names,
            (shared.key, after.sources_key(child)) if shared else None)


def _joins_a_cohort(child: Any) -> bool:
    """Only routes Hermes marks for prompt caching benefit, or any route once there is a shared block to read; for the
    rest the wait would be pure latency. A child
    that leases from a pool with several entries binds its credential only once it runs, after the gate, so it
    neither leads nor follows."""
    if getattr(child, "_use_prompt_caching", False) is not True and shared_start.of(child) is None:
        return False
    pool = getattr(child, "_credential_pool", None)
    return pool is None or len(pool.entries()) <= 1


def _first_response_started(child: Any) -> bool:
    return (getattr(child, "session_api_calls", 0) or 0) >= 1 or (
        getattr(child, "_last_activity_desc", None) == _FIRST_CHUNK_ACTIVITY)


def _stop_requested(child: Any) -> bool:
    return getattr(child, "_interrupt_requested", False) is True


class PrefixCacheGate:
    """Holds each cohort's cache-sharing members until that cohort's leader's first response has started."""

    def __init__(self, leaders: list, max_wait_s: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        """``leaders``: one child per cohort (``for_children`` picks them)."""
        self.max_wait_s, self._clock = max_wait_s, clock
        self._leaders = {_cohort_key(c): c for c in leaders}
        self._done = {id(c): threading.Event() for c in leaders}

    @classmethod
    def for_children(cls, children: list, max_wait_s: float, *,
                     clock: Callable[[], float] = time.monotonic) -> Optional[PrefixCacheGate]:
        """A gate for ``children`` (``(index, task, child)`` tuples), or None when no cohort has a follower."""
        if max_wait_s <= 0 or len(children) < 2:
            return None
        leaders: dict = {}
        has_follower = False
        for _, _, child in children:
            if not _joins_a_cohort(child):
                continue
            key = _cohort_key(child)
            if key in leaders:
                has_follower = True
            else:
                leaders[key] = child
        return cls(list(leaders.values()), max_wait_s, clock=clock) if has_follower else None

    @classmethod
    def for_shared_start(cls, children: list, stagger_s: float) -> Optional[PrefixCacheGate]:
        """The call-wide gate of the children that start with shared material, however their results are grouped."""
        return cls.for_children([c for c in children if shared_start.of(c[2])], stagger_s or _SHARED_START_WAIT_S)

    def release(self, child: Any) -> None:
        """``child`` will not run: nobody waits for it."""
        if self._is_leader(child):
            self._done[id(child)].set()

    def _is_leader(self, child: Any) -> bool:
        return id(child) in self._done

    def leader_of(self, child: Any) -> Optional[Any]:
        if not _joins_a_cohort(child) or self._is_leader(child):
            return None
        return self._leaders.get(_cohort_key(child))

    def run(self, child: Any, run: Callable[[], Any], *, parent: Any = None) -> Optional[Any]:
        """Run ``run`` for ``child`` after its cohort's gate opens. Returns None, without running, when the child
        or ``parent`` was stopped during the wait (the caller reports it interrupted)."""
        if self._is_leader(child):
            try:
                return run()
            finally:
                self._done[id(child)].set()
        leader = self.leader_of(child)
        if leader is not None and not self._wait(child, leader, parent):
            return None
        return run()

    def _wait(self, child: Any, leader: Any, parent: Any) -> bool:
        done = self._done[id(leader)]
        deadline = self._clock() + self.max_wait_s
        while not (done.is_set() or _first_response_started(leader)):
            if _stop_requested(child) or (parent is not None and _stop_requested(parent)):
                return False
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            done.wait(min(_POLL_S, remaining))
        return True
