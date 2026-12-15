"""Optional paid-search allowance shared by one user message and every run that message causes.

``web.search_allowance`` (default 0 = off) caps how many paid ``web_search`` vendor requests one
user message may send, counted across the root agent and all of its delegated workers. Only a
message the user sent opens a fresh allowance (:func:`open_turn`); everything that message set in
motion spends from the same counter:

* delegated children run in a copied context, so they read the same ContextVar object;
* automatic turns of the root agent (a background delegation result, a finished process: the
  "machinery" display kinds) keep the allowance the session's last user message opened;
* a stopped child that ``delegation.auto_resume`` continues later has no copied context; its turn
  binds the allowance registered for its parent session. When that allowance is gone (the process
  restarted, the session aged out of the registry) it gets an empty one, so it never runs uncapped.

A slot is reserved at the paid dispatch point only (``tools.web_tools._memoized_search``, inside the
memo's single-flight lock), so memo hits and coalesced identical requests never spend it; they are
counted separately as cache hits. Reservation is atomic: when two workers race for the last slot,
exactly one dispatches. A refused search says the allowance is exhausted, which the caller can tell
apart from a search that ran and found nothing.

Server-side native search (xAI or OpenAI Responses built-ins) cannot be metered here: the provider
decides how many searches to run inside one model call. :func:`allowance_configured` lets the
transport keep the client-side tool instead, and :func:`unmeterable_response` refuses a backend
that only exists as a server-side built-in.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from contextvars import ContextVar
from typing import Optional

from hermes_cli.config import load_config

# Display kinds of turns no user message started (agent/turn_empty_response.py keeps the same set).
AUTOMATIC_TURN_KINDS = frozenset({"internal_notification", "process_complete", "async_delegation_complete"})
# Backends that are only a server-side built-in: no client request exists to meter.
SERVER_SIDE_ONLY_BACKENDS = frozenset({"openai-native"})


class SearchAllowance:
    """Thread-safe counter of paid searches for one user message."""

    def __init__(self, limit: int, *, lost: bool = False) -> None:
        self.limit = limit
        self.paid = 0
        self.cache_hits = 0
        self.refused = 0
        # True when the originating message's allowance could not be found (see module docstring).
        self.lost = lost
        self._lock = threading.Lock()

    def try_reserve(self) -> bool:
        """Take one paid-search slot; False (and count a refusal) when none is left."""
        with self._lock:
            if self.lost or self.paid >= self.limit:
                self.refused += 1
                return False
            self.paid += 1
            return True

    def note_cache_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1

    def snapshot(self) -> dict:
        with self._lock:
            remaining = 0 if self.lost else max(self.limit - self.paid, 0)
            return {"paid_used": self.paid, "limit": self.limit, "remaining": remaining, "cache_hits": self.cache_hits}


# Bound by a run whose profile has the setting off, so its children can tell "parent ran uncapped"
# apart from "nothing bound" (an auto-resumed child whose parent's allowance is gone).
_UNCAPPED = object()
_CURRENT: ContextVar[object] = ContextVar("hermes_web_search_allowance", default=None)
# Session id -> the allowance its latest user message opened (or _UNCAPPED), newest last; the oldest
# sessions drop out past the cap (their late automatic turns then get an empty allowance, never a fresh one).
_BY_SESSION: OrderedDict[str, object] = OrderedDict()
_BY_SESSION_CAP = 512
_BY_SESSION_LOCK = threading.Lock()


def configured_limit() -> int:
    """``web.search_allowance`` as a non-negative int; anything unparsable counts as off (0).

    Reads config directly: importing ``tools.web_tools`` here would load the web provider plugins
    at every turn start, including in a safe-mode worker that must load no plugin.
    """
    web = load_config().get("web")
    raw = web.get("search_allowance") if isinstance(web, dict) else None
    try:
        return max(int(raw or 0), 0)
    except (TypeError, ValueError):
        return 0


def allowance_configured() -> bool:
    return configured_limit() > 0


def begin_root_run(limit: Optional[int] = None) -> Optional[SearchAllowance]:
    """Open a fresh allowance (None when the setting is off) in the current context."""
    limit = configured_limit() if limit is None else limit
    allowance = SearchAllowance(limit) if limit > 0 else None
    _CURRENT.set(allowance)
    return allowance


def _register(session_id: Optional[str], allowance: object) -> None:
    if session_id:
        with _BY_SESSION_LOCK:
            _BY_SESSION[session_id] = allowance
            _BY_SESSION.move_to_end(session_id)
            while len(_BY_SESSION) > _BY_SESSION_CAP:
                _BY_SESSION.popitem(last=False)


def _for_session(session_id: Optional[str]) -> object:
    with _BY_SESSION_LOCK:
        return _BY_SESSION.get(session_id) if session_id else None


def _child_allowance(limit: int, parent_session_id: Optional[str]) -> Optional[SearchAllowance]:
    """A child spends what its parent run bound, whatever its own profile sets: a delegated profile
    with the setting off must not run the parent's research uncapped. Only the counter object is
    shared (no config or credentials), and it is found by this child's own context or parent session,
    never another run's. When the parent ran uncapped, the child's own profile setting applies."""
    inherited = _CURRENT.get()
    if inherited is None:  # no copied context (auto-resume): the parent session's registry entry
        inherited = _for_session(parent_session_id)
    if isinstance(inherited, SearchAllowance):
        return inherited
    if limit <= 0:
        return None
    return SearchAllowance(limit, lost=inherited is not _UNCAPPED)


def open_turn(*, depth: int, display_kind: Optional[str], session_id: Optional[str],
              parent_session_id: Optional[str]) -> Optional[SearchAllowance]:
    """Bind the allowance one turn spends from (None when uncapped) and return it.

    Root agent: a user message opens a fresh allowance; an automatic turn keeps its session's.
    Child: the allowance its parent run bound (see :func:`_child_allowance`).
    """
    limit = configured_limit()
    if depth:
        allowance = _child_allowance(limit, parent_session_id)
    elif limit <= 0:
        allowance = None
    elif display_kind in AUTOMATIC_TURN_KINDS:
        allowance = _for_session(session_id)
        if not isinstance(allowance, SearchAllowance):
            allowance = SearchAllowance(limit, lost=True)
    else:
        allowance = SearchAllowance(limit)
    bound = _UNCAPPED if allowance is None else allowance
    _CURRENT.set(bound)
    if not depth:
        _register(session_id, bound)
    return allowance


def current() -> Optional[SearchAllowance]:
    allowance = _CURRENT.get()
    return allowance if isinstance(allowance, SearchAllowance) else None


def exhausted_response(allowance: SearchAllowance) -> dict:
    """The refusal a worker sees: distinct from zero results, and it says what to do next."""
    snap = allowance.snapshot()
    if allowance.lost:
        spent = ("the allowance of the message that started this work is no longer available "
                 "(Hermes restarted or the parent session ended)")
    else:
        spent = (f"this run (including its subagents) has sent {snap['paid_used']} of {snap['limit']} "
                 "paid web searches")
    return {
        "success": False,
        "allowance_exhausted": True,
        "search_allowance": snap,
        "error": (
            f"Search allowance used up: {spent} (web.search_allowance). This search was NOT sent, "
            "so this is not an empty result. Finish with what you have and list the open questions "
            "as gaps, or ask the user whether to continue: their next message starts a fresh allowance."
        ),
    }


def unmeterable_response(backend: str) -> dict:
    """Refusal for a server-side-only backend while an allowance is set: the cap cannot be enforced."""
    return {
        "success": False,
        "allowance_unsupported": True,
        "error": (
            f"web.search_allowance is set, but the '{backend}' search backend runs inside the model "
            "provider, where Hermes cannot count or stop its searches. No search was sent. Use a "
            "client-side web search backend, or set web.search_allowance to 0 to use this backend uncapped."
        ),
    }
