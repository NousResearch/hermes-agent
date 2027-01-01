"""Why the last prompt-cache miss happened, kept locally per agent and never sent anywhere.

Each primary request is reduced to content-free facts when it goes out (:func:`observe_request`): the
piece digests of :mod:`agent.prompt_cache_lifecycle.divergence`, the reasoning effort and thinking mode
it asked for, its cache scope (main chat or subagent, plus a digest of the cache key and the tier it
asks for) and what the shared clock said about the entry it is about to reach. When its reply comes
back (:func:`observe_response`) the upstream that served it is noted, the cache read is compared with
the previous answered request and the result is folded into a :class:`MissLedger` on the agent:

- ``observed``: what the provider reported for the latest reply. ``hit``, ``miss`` (it read less than
  half of what the previous request had cached, or of its own prompt when the provider proved that prompt
  is smaller, e.g. after compaction), ``first`` (nothing to compare with yet) or
  ``unreported`` (the reply named no cache counter at all, so a hit cannot be told from a miss; an
  explicit zero is a reported cold read).
- For a miss, the cause and how sure Hermes is, in this order: ``expected`` when Hermes rewrote the
  prefix itself (compaction, a model or route switch, a new session: the clock already says so);
  ``likely`` when this request differs from the previous one (another upstream served it, a changed
  cache scope, tool list, system prompt, earlier message, reasoning effort or thinking mode);
  ``possible`` when nothing changed but the clock had already passed the entry's end; ``unknown``
  otherwise: nothing on Hermes' side changed, which says nothing about why the provider missed.

Expiry is never blamed without the clock's own proof, and an unreported cache is never counted as a
miss. A subagent keeps its own ledger and also folds its misses into its root chat's ``children``
tally. An agent rebuilt for the same session id (compaction, model switch) picks up its predecessor's
ledger; a detached fork sharing that id (background review, ``/btw``) keeps a private one, so its requests
never replace the chat's in-flight facts or move the chat's baseline. Keep-alive replies do not come through here: they move the clock's deadline, not this ledger.
Nothing here reads or stores prompt text, and it runs whether or not telemetry is enabled.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _suppress_debug(message: str):
    try:
        yield
    except Exception:
        logger.debug(message, exc_info=True)

#: A reply that reads less than this share of what the previous request had cached is a miss.
MISS_READ_SHARE = 0.5
#: The clock reasons that mean Hermes itself made the next request write the prefix afresh.
_EXPECTED_REASONS = {"compacted": "compaction", "route_changed": "route_change", "session_rotated": "new_session"}
#: The first piece of the previous request the new one lost -> the cause it names.
_DIVERGED_CAUSES = {
    "tools": "tools_changed", "system": "system_changed", "user": "history_changed",
    "assistant": "history_changed", "tool": "history_changed", "other": "history_changed",
    "truncated": "history_changed",
}
#: The cause a surprise miss gets once nothing on Hermes' side changed.
UNEXPLAINED = "unexplained"


@dataclass(frozen=True)
class RequestFacts:
    """What one request asked of the cache, without its content."""

    pieces: tuple
    effort: Optional[str]
    thinking: Optional[str]
    sent_at: float
    clock_reason: Optional[str]  # an invalidated clock's reason when the request went out
    clock_expired: bool  # the clock (proven or declared) said the entry had ended before the send
    session_id: str = ""
    rewrites: int = 0  # the clock's witness of context rewrites (compactions, in-place archives)
    scope: str = "main"  # main | child: whose cache this request reads
    cache_key: str = ""  # digest of the cache key and the tier/retention the request asks for
    upstream: Optional[str] = None  # who served the reply, when the wire names it (set on the reply)
    route: str = ""  # digest of the provider, base URL and model it was sent to: Hermes' own route-change witness


@dataclass(frozen=True)
class MissReport:
    at: float
    kind: str  # expected | surprise
    cause: str
    confidence: str  # expected | likely | possible | unknown
    read_tokens: int
    write_tokens: Optional[int]  # None: the reply named no write counter
    prompt_tokens: int
    diverged_at: str


@dataclass
class ChildTally:
    """Subagents' misses as their root chat sees them; each child's own ledger keeps the detail."""

    expected: int = 0
    surprises: int = 0
    written_tokens: int = 0
    last: Optional[MissReport] = None

    def payload(self) -> dict[str, Any]:
        return {"expected": self.expected, "surprises": self.surprises, "written_tokens": self.written_tokens,
                "last": asdict(self.last) if self.last is not None else None}


@dataclass
class MissLedger:
    scope: str = "main"
    observed: Optional[str] = None
    requests: int = 0
    expected: int = 0
    surprises: int = 0
    recached_tokens: int = 0  # estimate: prompt tokens surprise misses did not read
    written_tokens: int = 0  # what the provider reported writing on surprise misses
    writes_unknown: int = 0  # surprise misses whose reply named no write counter
    last: Optional[MissReport] = None
    children: Optional[ChildTally] = None
    answered: Optional[RequestFacts] = field(default=None, repr=False)
    answered_cached: int = 0  # read + write of the previous answered request: what the next one can read
    # Compactions the gateway owner published outside any request since the last reported reply
    # (:func:`follow_published_compaction`): the next miss is the rebuild Hermes caused.
    rewrites_pending: int = 0
    in_flight: Optional[RequestFacts] = field(default=None, repr=False)
    # Restored from another worker: ``answered.rewrites`` waits for this worker's starting count (never carried).
    rebase: bool = field(default=False, repr=False)

    def payload(self) -> Optional[dict[str, Any]]:
        if self.observed is None:
            return None
        return {"scope": self.scope, "observed": self.observed, "requests": self.requests,
                "expected": self.expected, "surprises": self.surprises, "recached_tokens": self.recached_tokens,
                "written_tokens": self.written_tokens, "writes_unknown": self.writes_unknown,
                "last": asdict(self.last) if self.last is not None else None,
                "children": self.children.payload() if self.children is not None else None}


_ATTR = "_prompt_cache_miss_ledger"
_STAGED = "_prompt_cache_miss_staged"
#: Ledgers by (profile home, session id), so an agent rebuilt for the same conversation (a compaction or
#: model switch evicts the old one) keeps the history and can still see the miss its rewrite causes, while
#: another profile's chat with the same session id never reads it.
_BY_SESSION: OrderedDict[tuple[str, str], MissLedger] = OrderedDict()
_BY_SESSION_CAP = 512
_BY_SESSION_LOCK = threading.Lock()


def _session_key(agent: Any) -> Optional[tuple[str, str]]:
    session_id = str(getattr(agent, "session_id", "") or "")
    return (str(get_hermes_home()), session_id) if session_id else None


def _detached_fork(agent: Any) -> bool:
    """A Hermes-owned fork that borrows the chat's session id but persists nothing (background review,
    ``/btw``, plugin side runs): its requests are not the chat's."""
    return bool(getattr(agent, "_persist_disabled", False))


def _follow_rotation(agent: Any, ledger: MissLedger) -> None:
    """Rotating compaction moves the same agent to a continuation id without a session reset: register the
    pinned ledger under the new id too, so an agent rebuilt for the continuation keeps the history. Never
    replaces a ledger the new id already has."""
    key = None if _detached_fork(agent) else _session_key(agent)
    if key is None:
        return
    with _BY_SESSION_LOCK:
        if key not in _BY_SESSION:
            _BY_SESSION[key] = ledger
            while len(_BY_SESSION) > _BY_SESSION_CAP:
                _BY_SESSION.popitem(last=False)


def follow_session_rotation(agent: Any, old_session_id: str) -> None:
    """Rotating compaction just moved the agent to a continuation id: register its chat's ledger under the new
    id at once, so an agent rebuilt for the continuation before this one touches the ledger again keeps the
    history (adopting a continuation another process published still follows on the next touch). Never raises."""
    with _suppress_debug("prompt-cache miss: rotation not followed"):
        ledger = getattr(agent, _ATTR, None)
        if not isinstance(ledger, MissLedger) and not _detached_fork(agent) and old_session_id:
            with _BY_SESSION_LOCK:
                ledger = _BY_SESSION.get((str(get_hermes_home()), str(old_session_id)))
        if isinstance(ledger, MissLedger):
            _follow_rotation(agent, ledger)


def _ledger(agent: Any) -> MissLedger:
    ledger = getattr(agent, _ATTR, None)
    if isinstance(ledger, MissLedger):
        _follow_rotation(agent, ledger)
        return ledger
    key = None if _detached_fork(agent) else _session_key(agent)
    with _BY_SESSION_LOCK:
        ledger = _BY_SESSION.get(key) if key else None
        if ledger is None:
            ledger = MissLedger(scope=_scope(agent))
            if key:
                _BY_SESSION[key] = ledger
                while len(_BY_SESSION) > _BY_SESSION_CAP:
                    _BY_SESSION.popitem(last=False)
        elif key:
            _BY_SESSION.move_to_end(key)
    setattr(agent, _ATTR, ledger)
    return ledger


def reset_miss_ledger(agent: Any) -> None:
    """A session switch on a reused agent (``/new``, ``/resume``, ``/branch``): unpin the old chat's ledger.
    The new id's ledger is picked up (or allocated) on its first request; a resumed chat finds its own again.
    Rotating compaction does not come through here: it keeps the pinned ledger (:func:`_follow_rotation`)."""
    with _BY_SESSION_LOCK:
        if hasattr(agent, _ATTR):
            delattr(agent, _ATTR)


def bind_child_root(child: Any, parent: Any) -> None:
    """At spawn, bind a subagent to the root chat ledger it works for, so a late reply from a background child
    folds into that chat even after the parent agent switched sessions. Never raises."""
    try:
        root = getattr(parent, "_prompt_cache_miss_root", None)
        if not isinstance(root, MissLedger):
            root = _ledger(parent)
        child._prompt_cache_miss_root = root
    except Exception:
        logger.debug("prompt-cache miss: child not bound to its root chat", exc_info=True)


def _scope(agent: Any) -> str:
    return "child" if int(getattr(agent, "_delegate_depth", 0) or 0) > 0 else "main"


def _root_parent(agent: Any) -> Any:
    """The chat a subagent ultimately works for (``_delegate_parent_ref`` up the chain), or None."""
    parent, seen = None, 0
    while seen < 16 and callable(ref := getattr(agent, "_delegate_parent_ref", None)) and (up := ref()) is not None:
        parent, agent, seen = up, up, seen + 1
    return parent


def request_cache_key(api_kwargs: dict[str, Any]) -> str:
    """A digest of what selects the cache entry beyond the prompt: the cache key and the tier or retention
    the request asks for. Content-free; empty when the request names none of them."""
    from agent.prompt_cache_clock import _marker_ttl, _wire_field

    options = _wire_field(api_kwargs, "prompt_cache_options")
    parts = (_wire_field(api_kwargs, "prompt_cache_key"), _marker_ttl(api_kwargs),
             options.get("ttl") if isinstance(options, dict) else None, _wire_field(api_kwargs, "prompt_cache_retention"))
    if not any(parts):
        return ""
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:16]


def _text(value: Any) -> Optional[str]:
    return value.strip().lower() or None if isinstance(value, str) else None


def _extra_body(api_kwargs: dict[str, Any]) -> dict[str, Any]:
    extra = api_kwargs.get("extra_body")
    return extra if isinstance(extra, dict) else {}


def sent_body(api_kwargs: dict[str, Any]) -> dict[str, Any]:
    """The body the provider receives: the SDKs merge ``extra_body`` (where ``request_overrides`` land) over the
    request, so its keys replace same-named top-level ones (``messages``, ``tools``, reasoning, output cap).
    A new mapping; the request is never changed."""
    return {**api_kwargs, **_extra_body(api_kwargs)}


def request_effort(api_kwargs: dict[str, Any]) -> Optional[str]:
    """The reasoning effort a request asks for, in any shape the transports emit."""
    extra = _extra_body(api_kwargs)
    candidates = (api_kwargs.get("reasoning_effort"), extra.get("reasoning_effort"))
    for holder in (api_kwargs.get("reasoning"), extra.get("reasoning"), api_kwargs.get("output_config")):
        if isinstance(holder, dict):
            candidates += (holder.get("effort"),)
    return next((effort for effort in map(_text, candidates) if effort), None)


def request_thinking(api_kwargs: dict[str, Any]) -> Optional[str]:
    """The thinking mode a request asks for: its type, plus the budget a budget-based one is keyed on.
    ``extra_body`` replaces the same top-level key on the wire, and providers toggle thinking there (Kimi, Z.AI)."""
    extra_thinking = _extra_body(api_kwargs).get("thinking")
    thinking = extra_thinking if isinstance(extra_thinking, dict) else api_kwargs.get("thinking")
    if isinstance(thinking, dict):
        kind = _text(thinking.get("type")) or "set"
        budget = thinking.get("budget_tokens")
        return f"{kind}:{budget}" if isinstance(budget, int) else kind
    reasoning = _extra_body(api_kwargs).get("reasoning")
    if isinstance(reasoning, dict) and "enabled" in reasoning:
        return "enabled" if reasoning.get("enabled") else "disabled"
    return None


def _route_digest(agent: Any) -> str:
    """A content-free digest of the route a request goes to (provider, normalized base URL, model)."""
    from agent.prompt_cache_clock import _route_key

    key = _route_key(getattr(agent, "provider", None), getattr(agent, "base_url", None), getattr(agent, "model", None))
    return hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:16] if any(key) else ""


def _clock_facts(agent: Any, now: float) -> tuple[Optional[str], bool]:
    from agent.prompt_cache_clock import DECLARED, PROVEN, UNKNOWN, cache_certainly_cold, cache_window

    window = cache_window(agent)
    if window is None:
        return None, False
    if window.confidence == UNKNOWN:
        return window.reason, False
    return None, window.confidence in (PROVEN, DECLARED) and cache_certainly_cold(window, now=now)


def stage_request(agent: Any, api_kwargs: Any, pieces: Any = None) -> None:
    """Before each attempt: drop the facts still in flight (a middleware short-circuit must not consume them)
    and keep the piece digests another observer already took of the built request, so :func:`observe_request`
    reuses them when that exact request goes out untouched. Never raises."""
    abandon_request(agent)
    with _suppress_debug("prompt-cache miss: request not staged"):
        setattr(agent, _STAGED, (api_kwargs, pieces) if isinstance(pieces, tuple) else None)


def observe_request(agent: Any, api_kwargs: Any, *, untouched: bool = False) -> Optional[tuple]:
    """Remember one primary request's cache facts until its reply comes back; returns the request's
    content-free piece digests. ``untouched``: nothing between the builder and the wire could have changed the
    request, so the digests :func:`stage_request` kept for this same object are reused instead of hashing the
    prompt again. Never raises (None when the request could not be observed)."""
    try:
        if not isinstance(api_kwargs, dict):
            return None
        from agent.prompt_cache_clock import _compression_count
        from agent.prompt_cache_lifecycle.divergence import PIECE_KEYS, request_pieces

        now = time.time()
        abandon_request(agent)
        staged = getattr(agent, _STAGED, None)
        setattr(agent, _STAGED, None)
        clock_reason, expired = _clock_facts(agent, now)
        body = sent_body(api_kwargs)
        # The staged digests are telemetry's view of the top-level request: only the sent prompt when no override replaces it.
        reuse = untouched and isinstance(staged, tuple) and staged[0] is api_kwargs and PIECE_KEYS.isdisjoint(_extra_body(api_kwargs))
        pieces = staged[1] if reuse else request_pieces(body)
        _ledger(agent).in_flight = RequestFacts(
            pieces=pieces, effort=request_effort(body),
            thinking=request_thinking(body), sent_at=now, clock_reason=clock_reason, clock_expired=expired,
            session_id=str(getattr(agent, "session_id", "") or ""), rewrites=_compression_count(agent),
            scope=_scope(agent), cache_key=request_cache_key(body), route=_route_digest(agent))
        return pieces
    except Exception:
        logger.debug("prompt-cache miss: request not observed", exc_info=True)
        return None


def _cause(previous: RequestFacts, current: RequestFacts) -> tuple[str, str, str]:
    """(kind, cause, confidence) of a miss, and the first piece that changed."""
    from agent.prompt_cache_clock import upstream_switched
    from agent.prompt_cache_lifecycle.divergence import diverged_at

    point = diverged_at(previous.pieces, current.pieces)
    # The clock keeps an invalidated reason until a reply touches the cache: only the first request sent
    # under it is the rebuild Hermes caused; later cold replies under the same reason are judged on their own.
    if current.clock_reason in _EXPECTED_REASONS and current.clock_reason != previous.clock_reason:
        return "expected", _EXPECTED_REASONS[current.clock_reason], point
    # The clock may hold no proof on this route; Hermes' own witnesses of a rewrite still count.
    if current.session_id != previous.session_id:
        return "expected", "new_session", point
    if current.rewrites != previous.rewrites:
        return "expected", "compaction", point
    # A second route change while the clock still says route_changed has no new reason to show.
    if current.route and previous.route and current.route != previous.route:
        return "expected", "route_change", point
    if point == "model":
        return "expected", "route_change", point
    if upstream_switched(previous.upstream, current.upstream):
        return "surprise", "upstream_changed", point
    if (current.scope, current.cache_key) != (previous.scope, previous.cache_key):
        return "surprise", "scope_changed", point
    if point in _DIVERGED_CAUSES:
        return "surprise", _DIVERGED_CAUSES[point], point
    # Thinking first: switching it off also drops the effort it was asked with (Anthropic's output_config).
    if current.thinking != previous.thinking:
        return "surprise", "thinking_changed", point
    if current.effort != previous.effort:
        return "surprise", "effort_changed", point
    if current.clock_expired:
        return "surprise", "expired", point
    return "surprise", UNEXPLAINED, point


_CONFIDENCE = {"expected": "expected", "expired": "possible", UNEXPLAINED: "unknown"}


def classify(ledger: MissLedger, current: RequestFacts, *, read: int, write: Optional[int], prompt: int,
             reported: bool = True, prompt_reported: bool = False) -> Optional[MissReport]:
    """Fold one answered request into ``ledger`` (pure: no agent, no clock); the new miss, if any.
    ``reported`` is False when the reply named no cache READ counter (a zero read then means nothing, even
    beside a write); ``write`` is None when it named no write counter (unknown, never a reported zero).
    ``prompt_reported`` is True only when ``prompt`` is the provider's whole prompt size (never an absent
    total read as zero): a request cannot read more than its own prompt, so a shrunken one is judged on it."""
    previous, cached = ledger.answered, ledger.answered_cached
    ledger.in_flight, ledger.requests, ledger.scope = None, ledger.requests + 1, current.scope
    if not reported:
        ledger.observed = "unreported"
        return None  # the baseline stays the last reply that reported its cache
    rewritten, ledger.rewrites_pending = ledger.rewrites_pending > 0, 0  # only this reply is the rebuild
    if prompt_reported and prompt > 0:
        cached = min(cached, prompt)
    # What the next request can read: with no write counter only the read is known, so an earlier, larger
    # baseline stands (a cold reply after a warm one must not reset it, or the next cold one reads "first"),
    # bounded by this request's own prompt when the provider proved its size.
    # A cold reply reporting a zero write (or a zero total) proves nothing smaller: the baseline stands.
    next_cached = read + write if write is not None else max(read, cached)
    ledger.answered, ledger.answered_cached = current, next_cached or cached
    if previous is None or cached <= 0:
        ledger.observed = "first"
        return None
    if read >= cached * MISS_READ_SHARE:
        ledger.observed = "hit"
        return None
    ledger.observed = "miss"
    kind, cause, point = _cause(previous, current)
    if kind == "surprise" and rewritten:  # the owner rewrote the prefix; this request's agent never saw it
        kind, cause = "expected", _EXPECTED_REASONS["compacted"]
    if kind == "expected":
        ledger.expected += 1
    else:
        ledger.surprises += 1
        ledger.recached_tokens += max(0, prompt - read)
        ledger.written_tokens += write or 0
        ledger.writes_unknown += write is None
    confidence = "expected" if kind == "expected" else _CONFIDENCE.get(cause, "likely")
    ledger.last = MissReport(at=current.sent_at, kind=kind, cause=cause, confidence=confidence, read_tokens=read,
                             write_tokens=write, prompt_tokens=prompt, diverged_at=point)
    return ledger.last


def _fold_child(agent: Any, report: MissReport) -> None:
    parent = getattr(agent, "_prompt_cache_miss_root", None)  # bound at spawn (:func:`bind_child_root`)
    if not isinstance(parent, MissLedger):
        root = _root_parent(agent)
        if root is None:
            return
        parent = _ledger(root)
    # Sibling subagents reply on their own threads: update a copy and publish it whole under the lock.
    with _BY_SESSION_LOCK:
        tally = replace(parent.children) if parent.children is not None else ChildTally()
        if report.kind == "expected":
            tally.expected += 1
        else:
            tally.surprises += 1
            tally.written_tokens += report.write_tokens or 0
        tally.last = report
        parent.children = tally


def abandon_request(agent: Any) -> None:
    """Drop the facts of a request that never reached the wire (a new attempt starts, or execution middleware
    answered without sending), so a later reply is never judged on them. Never raises."""
    ledger = getattr(agent, _ATTR, None)
    if isinstance(ledger, MissLedger):
        ledger.in_flight = None


def observe_response(agent: Any, usage: Any, *, upstream: Optional[str] = None) -> None:
    """Fold the reply of the request :func:`observe_request` saw; ``upstream`` is who served it. Never raises."""
    try:
        ledger = _ledger(agent)
        current = ledger.in_flight
        if current is None:
            return
        read = int(getattr(usage, "cache_read_tokens", 0) or 0)
        write: Optional[int] = int(getattr(usage, "cache_write_tokens", 0) or 0)
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        reported = bool(getattr(usage, "cache_reported", read > 0))
        if not getattr(usage, "cache_write_reported", bool(write)):
            write = None
        report = classify(ledger, replace(current, upstream=upstream), read=read, write=write, prompt=prompt,
                          reported=reported, prompt_reported=bool(getattr(usage, "prompt_reported", False)))
        if report is not None and current.scope == "child":
            _fold_child(agent, report)
    except Exception:
        logger.debug("prompt-cache miss: response not observed", exc_info=True)


def miss_payload(agent: Any) -> Optional[dict[str, Any]]:
    """The ``prompt_cache_miss`` shape surfaces carry; None before any reply was observed."""
    if agent is None:
        return None
    ledger = getattr(agent, _ATTR, None)
    if isinstance(ledger, MissLedger):
        _follow_rotation(agent, ledger)
    else:
        key = None if _detached_fork(agent) else _session_key(agent)
        with _BY_SESSION_LOCK:
            ledger = _BY_SESSION.get(key) if key else None
    return ledger.payload() if isinstance(ledger, MissLedger) else None


def render_miss_line(payload: Any) -> Optional[str]:
    """``/context``'s line about the last miss, or None while nothing was observed."""
    from agent.i18n import t

    if not isinstance(payload, dict):
        return None
    lines = [_render_own(payload, t)]
    children = payload.get("children")
    if isinstance(children, dict):
        lines.append(t("gateway.context.cache_miss_children", expected=int(children.get("expected") or 0),
                       surprises=int(children.get("surprises") or 0)))
    return " ".join(lines)


def _counts_key(surprises: int, unknown: int) -> str:
    if unknown and unknown >= surprises:  # no surprise reported its write: there is no reported total
        return "gateway.context.cache_miss_counts_writes_not_reported"
    return "gateway.context.cache_miss_counts_writes_unknown" if unknown else "gateway.context.cache_miss_counts"


def _render_own(payload: dict, t: Any) -> str:
    expected, surprises = int(payload.get("expected") or 0), int(payload.get("surprises") or 0)
    last = payload.get("last")
    unreported = payload.get("observed") == "unreported"
    if unreported and not expected + surprises and not isinstance(last, dict):
        return t("gateway.context.cache_miss_unreported")
    unknown = int(payload.get("writes_unknown") or 0)
    counts = t(_counts_key(surprises, unknown), expected=expected, surprises=surprises,
               written=f"{int(payload.get('written_tokens') or 0):,}", unknown=unknown,
               recached=f"{int(payload.get('recached_tokens') or 0):,}")
    if unreported:  # this reply named no cache counter; the history it cannot add to stands
        counts = f"{counts} {t('gateway.context.cache_miss_reply_unreported')}"
    if not isinstance(last, dict):
        return f"{t('gateway.context.cache_miss_none')} {counts}"
    cause = t(f"gateway.context.cache_miss_cause.{last.get('cause')}")
    confidence = t(f"gateway.context.cache_miss_confidence.{last.get('confidence')}")
    return t("gateway.context.cache_miss_last", cause=cause, confidence=confidence,
             at=time.strftime("%H:%M", time.localtime(float(last.get("at") or 0)))) + f" {counts}"


# ── Managed workers ────────────────────────────────────────────────────────────
# A managed session runs each turn in a fresh worker process. The owner holds the chat's ledger here (by
# profile home and session id) and hands its content-free state to the next worker in the per-turn request;
# the worker returns its updated state in its result frame. Nothing is persisted.
#: The request and result field. The owner asks by sending it (an empty dict before the chat's first reply);
#: a worker answers only when asked, so an owner that does not know the field never receives it.
CARRY_FIELD = "prompt_cache_miss_v1"
#: Piece digests carried for the comparison point; a longer request carries none (its next miss names no piece).
CARRY_PIECES = 4096
_KIND_CODES = {"model": "m", "tools": "t", "system": "s", "user": "u", "assistant": "a", "tool": "T", "other": "o"}
_CODE_KINDS = {code: kind for kind, code in _KIND_CODES.items()}
_NAME = r"[a-z0-9_:.-]{1,64}"
_COUNTS = ("requests", "expected", "surprises", "recached_tokens", "written_tokens", "writes_unknown", "answered_cached",
           "rewrites_pending")


def _nat(value: Any) -> bool:
    return type(value) is int and 0 <= value < 2 ** 53


def _when(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value < 1e11


def _name(value: Any, *, optional: bool = True, size: int = 64) -> bool:
    """A closed lowercase name (cause, reason, effort), or a printable ASCII id up to ``size`` (session id, upstream)."""
    pattern = _NAME if size <= 64 else rf"[ -~]{{0,{size}}}"
    return (optional and value is None) or (isinstance(value, str) and re.fullmatch(pattern, value) is not None)


def _export_facts(facts: RequestFacts) -> dict[str, Any]:
    pieces = facts.pieces if len(facts.pieces) <= CARRY_PIECES else ()
    kinds = "".join(_KIND_CODES.get(kind, "o") for kind, _digest in pieces)
    digests = base64.b64encode(b"".join(digest for _kind, digest in pieces)).decode("ascii")
    out = {k: v for k, v in asdict(facts).items() if k != "pieces"}
    return {**out, "kinds": kinds, "digests": digests}


def _parse_facts(raw: Any) -> Optional[RequestFacts]:
    keys = {f for f in RequestFacts.__dataclass_fields__ if f != "pieces"} | {"kinds", "digests"}
    if not isinstance(raw, dict) or set(raw) != keys:
        return None
    kinds, digests = raw["kinds"], raw["digests"]
    if not (isinstance(kinds, str) and isinstance(digests, str) and len(kinds) <= CARRY_PIECES
            and set(kinds) <= set(_CODE_KINDS)):
        return None
    try:
        blob = base64.b64decode(digests.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        return None
    if len(blob) != 16 * len(kinds):
        return None
    if not (_name(raw["effort"]) and _name(raw["thinking"]) and _name(raw["clock_reason"]) and _when(raw["sent_at"])
            and type(raw["clock_expired"]) is bool and _nat(raw["rewrites"]) and raw["scope"] in ("main", "child")
            and _name(raw["session_id"], optional=False, size=256) and _name(raw["upstream"], size=128)
            and all(isinstance(raw[k], str) and re.fullmatch(r"[0-9a-f]{0,64}", raw[k]) for k in ("cache_key", "route"))):
        return None
    pieces = tuple((_CODE_KINDS[code], blob[16 * i:16 * i + 16]) for i, code in enumerate(kinds))
    fields = {k: v for k, v in raw.items() if k not in ("kinds", "digests")}
    return RequestFacts(pieces=pieces, **fields)


def _parse_report(raw: Any) -> Optional[MissReport]:
    if raw is None or not isinstance(raw, dict) or set(raw) != set(MissReport.__dataclass_fields__):
        return None
    if not (_when(raw["at"]) and raw["kind"] in ("expected", "surprise") and _name(raw["cause"], optional=False)
            and raw["confidence"] in ("expected", "likely", "possible", "unknown") and _nat(raw["read_tokens"])
            and (raw["write_tokens"] is None or _nat(raw["write_tokens"])) and _nat(raw["prompt_tokens"])
            and _name(raw["diverged_at"], optional=False)):
        return None
    return MissReport(**raw)


def _ledger_state(ledger: MissLedger) -> dict[str, Any]:
    return {"scope": ledger.scope, "observed": ledger.observed, **{k: getattr(ledger, k) for k in _COUNTS},
            "last": asdict(ledger.last) if ledger.last is not None else None,
            "children": ledger.children.payload() if ledger.children is not None else None,
            "answered": _export_facts(ledger.answered) if ledger.answered is not None else None}


def parse_state(raw: Any) -> Optional[MissLedger]:
    """A carried ledger state back into a :class:`MissLedger`, or None when it is not exactly that shape."""
    keys = {"scope", "observed", "last", "children", "answered", *_COUNTS}
    if not isinstance(raw, dict) or set(raw) != keys or raw["scope"] not in ("main", "child") \
            or raw["observed"] not in (None, "hit", "miss", "first", "unreported") or not all(_nat(raw[k]) for k in _COUNTS):
        return None
    last = _parse_report(raw["last"])
    answered = _parse_facts(raw["answered"]) if raw["answered"] is not None else None
    if (raw["last"] is not None and last is None) or (raw["answered"] is not None and answered is None):
        return None
    children = None
    if (tally := raw["children"]) is not None:
        if not (isinstance(tally, dict) and set(tally) == {"expected", "surprises", "written_tokens", "last"}
                and all(_nat(tally[k]) for k in ("expected", "surprises", "written_tokens"))):
            return None
        child_last = _parse_report(tally["last"])
        if tally["last"] is not None and child_last is None:
            return None
        children = ChildTally(expected=tally["expected"], surprises=tally["surprises"],
                              written_tokens=tally["written_tokens"], last=child_last)
    return MissLedger(scope=raw["scope"], observed=raw["observed"], **{k: raw[k] for k in _COUNTS}, last=last,
                      children=children, answered=answered)


def export_state(agent: Any) -> Optional[dict[str, Any]]:
    """Worker side: the chat ledger's content-free state for the result frame; None before any request."""
    with _suppress_debug("prompt-cache miss: state not exported"):
        ledger = getattr(agent, _ATTR, None)
        if not isinstance(ledger, MissLedger):
            key = None if _detached_fork(agent) else _session_key(agent)
            with _BY_SESSION_LOCK:
                ledger = _BY_SESSION.get(key) if key else None
        if not isinstance(ledger, MissLedger) or not ledger.requests:
            return None
        state = _ledger_state(ledger)
        if ledger.answered is not None:
            # Rewrite witnesses count this process's own rewrites; the next worker counts its own from zero. A
            # rewrite no reported reply consumed yet stays the one pending rebuild, never a second one.
            from agent.prompt_cache_clock import _compression_count
            if _compression_count(agent) != ledger.answered.rewrites:
                state["rewrites_pending"] = max(state["rewrites_pending"], 1)
            state["answered"]["rewrites"] = 0
        return state
    return None


def _register(home: str, session_ids: Any, ledger: MissLedger, *, aliases: bool = False) -> None:
    """Keep ``ledger`` under ``session_ids``; with ``aliases``, also under every other id of this profile that
    named the chat ledger one of those ids held (its logical id and compression tips), so no id keeps a stale copy."""
    with _BY_SESSION_LOCK:
        keys = [(home, session_id) for session_id in dict.fromkeys(str(s) for s in session_ids if s)]
        replaced = [old for key in keys if (old := _BY_SESSION.get(key)) is not None] if aliases else []
        if replaced:
            keys += [key for key, old in _BY_SESSION.items()
                     if key[0] == home and key not in keys and any(old is r for r in replaced)]
        for key in keys:
            _BY_SESSION[key] = ledger
            _BY_SESSION.move_to_end(key)
        while len(_BY_SESSION) > _BY_SESSION_CAP:
            _BY_SESSION.popitem(last=False)


def restore_state(session_id: str, raw: Any) -> bool:
    """Worker side, before the turn builds its agent: the chat's ledger as the owner handed it. Never raises."""
    with _suppress_debug("prompt-cache miss: state not restored"):
        ledger = parse_state(raw) if raw else None
        if ledger is not None and session_id:
            ledger.rebase = ledger.answered is not None  # its rewrite witness counts from this worker's start
            _register(str(get_hermes_home()), (session_id,), ledger)
            return True
    return False


def adopt_worker_baseline(agent: Any) -> None:
    """Worker side, once the agent is built (its context engine restored, e.g. a count loaded in
    ``on_session_start``) and before the turn can rewrite anything: the restored ledger compares later rewrites with
    this worker's starting count, so only rewrites made here count. Never raises."""
    with _suppress_debug("prompt-cache miss: worker baseline not adopted"):
        key = None if _detached_fork(agent) else _session_key(agent)
        with _BY_SESSION_LOCK:
            ledger = _BY_SESSION.get(key) if key else None
        if isinstance(ledger, MissLedger) and ledger.rebase and ledger.answered is not None:
            from agent.prompt_cache_clock import _compression_count
            ledger.answered = replace(ledger.answered, rewrites=_compression_count(agent))
            ledger.rebase = False


def hold_state(home: str, session_ids: Any, raw: Any) -> bool:
    """Owner side: keep a worker's returned state as the chat's ledger, under the turn's session id and the
    continuation it ended on. Never raises; a malformed state is dropped."""
    with _suppress_debug("prompt-cache miss: worker state not held"):
        ledger = parse_state(raw)
        if ledger is not None:
            _register(str(home), session_ids, ledger, aliases=True)
            return True
    return False


def follow_published_compaction(home: str, session_ids: Any, target: str) -> None:
    """Owner side: a compaction this owner published outside any agent turn (canonical ``/compress``, in place
    or rotating). The chat's ledger (held under the first of ``session_ids`` that has one) stays the chat's under
    ``target``, the transcript it now lives in, and it records the rewrite: the next reported reply's miss is the
    one rebuild Hermes caused, whether an in-process agent or a managed worker (which never sees this owner's
    compaction count) sends it. Never replaces a ledger ``target`` already has. Never raises."""
    with _suppress_debug("prompt-cache miss: published compaction not followed"), _BY_SESSION_LOCK:
        found = (_BY_SESSION.get((str(home), str(s))) for s in session_ids if s)
        ledger = next((held for held in found if isinstance(held, MissLedger)), None)
        if ledger is None or not target:
            return
        ledger.rewrites_pending += 1
        key = (str(home), str(target))
        _BY_SESSION.setdefault(key, ledger)
        _BY_SESSION.move_to_end(key)
        while len(_BY_SESSION) > _BY_SESSION_CAP:
            _BY_SESSION.popitem(last=False)


def _held(home: str, session_id: str) -> Optional[MissLedger]:
    with _BY_SESSION_LOCK:
        ledger = _BY_SESSION.get((str(home), str(session_id))) if session_id else None
    return ledger if isinstance(ledger, MissLedger) else None


def held_state(home: str, session_id: str) -> dict[str, Any]:
    """Owner side: what the next worker restores (``{}`` asks for the state without handing any). Never raises."""
    with _suppress_debug("prompt-cache miss: held state not read"):
        if (ledger := _held(home, session_id)) is not None and ledger.requests:
            return _ledger_state(ledger)
    return {}


def held_payload(home: str, session_id: str) -> Optional[dict[str, Any]]:
    """Owner side: the ``prompt_cache_miss`` shape for a session no live agent holds (a managed session)."""
    with _suppress_debug("prompt-cache miss: held payload not read"):
        if (ledger := _held(home, session_id)) is not None:
            return ledger.payload()
    return None


__all__ = [
    "CARRY_FIELD",
    "UNEXPLAINED",
    "ChildTally",
    "MissLedger",
    "MissReport",
    "RequestFacts",
    "abandon_request",
    "adopt_worker_baseline",
    "bind_child_root",
    "classify",
    "export_state",
    "follow_published_compaction",
    "follow_session_rotation",
    "held_payload",
    "held_state",
    "hold_state",
    "miss_payload",
    "observe_request",
    "observe_response",
    "parse_state",
    "render_miss_line",
    "request_cache_key",
    "request_effort",
    "request_thinking",
    "reset_miss_ledger",
    "restore_state",
    "sent_body",
    "stage_request",
]
