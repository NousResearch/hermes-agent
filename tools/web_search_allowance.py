"""Optional paid-search allowance shared by one root run and every subagent it spawns.

``web.search_allowance`` (default 0 = off) caps how many paid ``web_search`` vendor requests one
user turn of the root agent may send, counted across the parent and all of its delegated workers.
The root agent opens a fresh allowance at each turn start (:func:`begin_root_run`); the allowance
lives in a ContextVar, so ``delegate_task`` children, which run in a copied context, share the
same counter object rather than each getting their own.

A slot is reserved at the paid dispatch point only (``tools.web_tools._memoized_search``, inside the
memo's single-flight lock), so memo hits and coalesced identical requests never spend it; they are
counted separately as cache hits. Reservation is atomic: when two workers race for the last slot,
exactly one dispatches. A refused search says the allowance is exhausted, which the caller can tell
apart from a search that ran and found nothing.
"""

from __future__ import annotations

import threading
from contextvars import ContextVar
from typing import Optional


class SearchAllowance:
    """Thread-safe counter of paid searches for one root run."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.paid = 0
        self.cache_hits = 0
        self.refused = 0
        self._lock = threading.Lock()

    def try_reserve(self) -> bool:
        """Take one paid-search slot; False (and count a refusal) when none is left."""
        with self._lock:
            if self.paid >= self.limit:
                self.refused += 1
                return False
            self.paid += 1
            return True

    def note_cache_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {"paid_used": self.paid, "limit": self.limit, "remaining": max(self.limit - self.paid, 0),
                    "cache_hits": self.cache_hits}


_CURRENT: ContextVar[Optional[SearchAllowance]] = ContextVar("hermes_web_search_allowance", default=None)


def configured_limit() -> int:
    """``web.search_allowance`` as a non-negative int; anything unparsable counts as off (0)."""
    try:
        from tools.web_tools import _load_web_config

        return max(int(_load_web_config().get("search_allowance") or 0), 0)
    except (TypeError, ValueError):
        return 0


def begin_root_run(limit: Optional[int] = None) -> Optional[SearchAllowance]:
    """Open this root turn's allowance (None when the setting is off) in the current context."""
    limit = configured_limit() if limit is None else limit
    allowance = SearchAllowance(limit) if limit > 0 else None
    _CURRENT.set(allowance)
    return allowance


def current() -> Optional[SearchAllowance]:
    return _CURRENT.get()


def exhausted_response(allowance: SearchAllowance) -> dict:
    """The refusal a worker sees: distinct from zero results, and it says what to do next."""
    snap = allowance.snapshot()
    return {
        "success": False,
        "allowance_exhausted": True,
        "search_allowance": snap,
        "error": (
            f"Search allowance used up: this run (including its subagents) has sent "
            f"{snap['paid_used']} of {snap['limit']} paid web searches (web.search_allowance). "
            "This search was NOT sent, so this is not an empty result. Finish with what you have and "
            "list the open questions as gaps, or ask the user whether to continue: their next message "
            "starts a fresh allowance."
        ),
    }
