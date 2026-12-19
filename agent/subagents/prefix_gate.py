"""Prompt-cache warm-up gate for batch subagents (``delegation.prefix_stagger_seconds``).

Siblings in one batch send the same tools[] and system prompt; only their first user turn (context, then
goal) differs. Launched together,
every child's first request misses the provider cache and pays the full prefix. A provider cache entry is
readable once the writing response starts streaming, so the gate lets the batch's first child (the leader)
run at once and holds the siblings that share its route until the leader's first response has started, it
has finished, or the cap elapses, whichever comes first. The wait is gone the moment the cache can be read,
so the cost of opting in is one time-to-first-token, not a fixed per-child sleep.

Gating is per cohort: children that would write and read the SAME cache entry (same route, same account scope,
same frozen prefix). Each cohort's first child leads it, so an uncached or differently routed task 0 no longer
leaves later cache-sharing siblings ungated, and one cohort's leader never holds another cohort's members.
Leaders are submitted before followers so a follower can never occupy the worker its own leader needs.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any, Callable, Optional

# Set by the streaming paths on the first chunk of a response (chat completions and Responses).
_FIRST_CHUNK_ACTIVITY = "receiving stream response"
_POLL_S = 0.05


def _route_key(child: Any) -> tuple:
    return tuple(getattr(child, attr, None) for attr in ("provider", "base_url", "model", "api_mode"))


def _digest(value: Any) -> Optional[str]:
    return None if value is None else hashlib.sha256(repr(value).encode("utf-8")).hexdigest()


def _cohort_key(child: Any) -> tuple:
    """Children with equal keys write and read the same provider cache entry: same route, same account scope
    (profile home and credential; only a digest of the key is held) and same frozen prefix (system prompt and
    tool names). Anything that differs starts its own cohort; request bytes are never touched."""
    tools = getattr(child, "tools", None) or ()
    tool_names = tuple(sorted(str((t.get("function") or {}).get("name")) for t in tools if isinstance(t, dict)))
    return (_route_key(child), str(getattr(child, "_delegate_profile_home", None)), _digest(getattr(child, "api_key", None)),
            _digest(getattr(child, "ephemeral_system_prompt", None)), tool_names)


def _caches_prompts(child: Any) -> bool:
    """Only routes Hermes marks for prompt caching benefit; for the rest the wait would be pure latency."""
    return getattr(child, "_use_prompt_caching", False) is True


def _first_response_started(child: Any) -> bool:
    return (getattr(child, "session_api_calls", 0) or 0) >= 1 or (
        getattr(child, "_last_activity_desc", None) == _FIRST_CHUNK_ACTIVITY)


def _stop_requested(child: Any) -> bool:
    return getattr(child, "_interrupt_requested", False) is True


class PrefixCacheGate:
    """Holds each cohort's cache-sharing members until that cohort's leader's first response has started."""

    def __init__(self, leaders: Any, max_wait_s: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        leaders = list(leaders) if isinstance(leaders, (list, tuple)) else [leaders]
        self.max_wait_s, self._clock = max_wait_s, clock
        self._leaders = {_cohort_key(c): c for c in reversed(leaders)}  # first leader of a key wins
        self._done = {id(c): threading.Event() for c in leaders}
        self.leader = leaders[0]  # the first cohort's leader (kept for callers that name one)

    @classmethod
    def for_children(cls, children: list, max_wait_s: float, **kw: Any) -> Optional[PrefixCacheGate]:
        """A gate for ``children`` (``(index, task, child)`` tuples), or None when no cohort has a follower."""
        if max_wait_s <= 0 or len(children) < 2:
            return None
        leaders: dict = {}
        has_follower = False
        for _, _, child in children:
            if not _caches_prompts(child):
                continue
            key = _cohort_key(child)
            if key in leaders:
                has_follower = True
            else:
                leaders[key] = child
        return cls(list(leaders.values()), max_wait_s, **kw) if has_follower else None

    def is_leader(self, child: Any) -> bool:
        return id(child) in self._done and self._leaders.get(_cohort_key(child)) is child

    def submission_order(self, children: list) -> list:
        """``children`` with every cohort leader first (input order kept within each half): a pool smaller than
        the batch then always starts the leaders before any follower can take a worker and wait on one."""
        return [c for c in children if self.is_leader(c[2])] + [c for c in children if not self.is_leader(c[2])]

    def leader_of(self, child: Any) -> Optional[Any]:
        if not _caches_prompts(child) or self.is_leader(child):
            return None
        return self._leaders.get(_cohort_key(child))

    def follows(self, child: Any) -> bool:
        return self.leader_of(child) is not None

    def run(self, child: Any, run: Callable[[], Any], *, parent: Any = None) -> Optional[Any]:
        """Run ``run`` for ``child`` after its cohort's gate opens. Returns None, without running, when the child
        or ``parent`` was stopped during the wait (the caller reports it interrupted)."""
        if self.is_leader(child):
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
