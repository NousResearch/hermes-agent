"""Why the last prompt-cache miss happened, kept locally per agent and never sent anywhere.

Each primary request is reduced to content-free facts when it goes out (:func:`observe_request`): the
piece digests of :mod:`agent.prompt_cache_lifecycle.divergence`, the reasoning effort and thinking mode
it asked for, and what the shared clock said about the entry it is about to reach. When its reply
comes back (:func:`observe_response`) the cache read is compared with the previous answered request
and the result is folded into a :class:`MissLedger` on the agent:

- ``observed``: what the provider reported for the latest reply. ``hit``, ``miss`` (it read less than
  half of what the previous request had cached), ``first`` (nothing to compare with yet) or
  ``unreported`` (the reply named no cache read or write, so a hit cannot be told from a miss).
- For a miss, the cause and how sure Hermes is, in this order: ``expected`` when Hermes rewrote the
  prefix itself (compaction, a model or route switch, a new session: the clock already says so);
  ``likely`` when this request differs from the previous one (a changed tool list, system prompt,
  earlier message, reasoning effort or thinking mode); ``possible`` when nothing changed but the
  clock had already passed the entry's end; ``unknown`` otherwise (the provider dropped it).

Expiry is never blamed without the clock's own proof, and an unreported cache is never counted as a
miss. Keep-alive replies do not come through here: they move the clock's deadline, not this ledger.
Nothing here reads or stores prompt text, and it runs whether or not telemetry is enabled.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class MissReport:
    at: float
    kind: str  # expected | surprise
    cause: str
    confidence: str  # expected | likely | possible | unknown
    read_tokens: int
    write_tokens: int
    prompt_tokens: int
    diverged_at: str


@dataclass
class MissLedger:
    scope: str = "main"
    observed: Optional[str] = None
    requests: int = 0
    expected: int = 0
    surprises: int = 0
    recached_tokens: int = 0  # prompt tokens written again by surprise misses
    last: Optional[MissReport] = None
    answered: Optional[RequestFacts] = field(default=None, repr=False)
    answered_cached: int = 0  # read + write of the previous answered request: what the next one can read
    in_flight: Optional[RequestFacts] = field(default=None, repr=False)

    def payload(self) -> Optional[dict[str, Any]]:
        if self.observed is None:
            return None
        return {"scope": self.scope, "observed": self.observed, "requests": self.requests,
                "expected": self.expected, "surprises": self.surprises, "recached_tokens": self.recached_tokens,
                "last": asdict(self.last) if self.last is not None else None}


_ATTR = "_prompt_cache_miss_ledger"


def _ledger(agent: Any) -> MissLedger:
    ledger = getattr(agent, _ATTR, None)
    if not isinstance(ledger, MissLedger):
        ledger = MissLedger(scope="child" if int(getattr(agent, "_delegate_depth", 0) or 0) > 0 else "main")
        setattr(agent, _ATTR, ledger)
    return ledger


def _text(value: Any) -> Optional[str]:
    return value.strip().lower() or None if isinstance(value, str) else None


def _extra_body(api_kwargs: dict[str, Any]) -> dict[str, Any]:
    extra = api_kwargs.get("extra_body")
    return extra if isinstance(extra, dict) else {}


def request_effort(api_kwargs: dict[str, Any]) -> Optional[str]:
    """The reasoning effort a request asks for, in any shape the transports emit."""
    extra = _extra_body(api_kwargs)
    candidates = (api_kwargs.get("reasoning_effort"), extra.get("reasoning_effort"))
    for holder in (api_kwargs.get("reasoning"), extra.get("reasoning"), api_kwargs.get("output_config")):
        if isinstance(holder, dict):
            candidates += (holder.get("effort"),)
    return next((effort for effort in map(_text, candidates) if effort), None)


def request_thinking(api_kwargs: dict[str, Any]) -> Optional[str]:
    """The thinking mode a request asks for: its type, plus the budget a budget-based one is keyed on."""
    thinking = api_kwargs.get("thinking")
    if isinstance(thinking, dict):
        kind = _text(thinking.get("type")) or "set"
        budget = thinking.get("budget_tokens")
        return f"{kind}:{budget}" if isinstance(budget, int) else kind
    reasoning = _extra_body(api_kwargs).get("reasoning")
    if isinstance(reasoning, dict) and "enabled" in reasoning:
        return "enabled" if reasoning.get("enabled") else "disabled"
    return None


def _clock_facts(agent: Any, now: float) -> tuple[Optional[str], bool]:
    from agent.prompt_cache_clock import DECLARED, PROVEN, UNKNOWN, cache_certainly_cold, cache_window

    window = cache_window(agent)
    if window is None:
        return None, False
    if window.confidence == UNKNOWN:
        return window.reason, False
    return None, window.confidence in (PROVEN, DECLARED) and cache_certainly_cold(window, now=now)


def observe_request(agent: Any, api_kwargs: Any) -> None:
    """Remember one primary request's cache facts until its reply comes back. Never raises."""
    try:
        if not isinstance(api_kwargs, dict):
            return
        from agent.prompt_cache_clock import _compression_count
        from agent.prompt_cache_lifecycle.divergence import request_pieces

        now = time.time()
        clock_reason, expired = _clock_facts(agent, now)
        _ledger(agent).in_flight = RequestFacts(
            pieces=request_pieces(api_kwargs), effort=request_effort(api_kwargs),
            thinking=request_thinking(api_kwargs), sent_at=now, clock_reason=clock_reason, clock_expired=expired,
            session_id=str(getattr(agent, "session_id", "") or ""), rewrites=_compression_count(agent))
    except Exception:
        logger.debug("prompt-cache miss: request not observed", exc_info=True)


def _cause(previous: RequestFacts, current: RequestFacts) -> tuple[str, str, str]:
    """(kind, cause, confidence) of a miss, and the first piece that changed."""
    from agent.prompt_cache_lifecycle.divergence import diverged_at

    point = diverged_at(previous.pieces, current.pieces)
    if current.clock_reason in _EXPECTED_REASONS:
        return "expected", _EXPECTED_REASONS[current.clock_reason], point
    # The clock may hold no proof on this route; Hermes' own witnesses of a rewrite still count.
    if current.session_id != previous.session_id:
        return "expected", "new_session", point
    if current.rewrites != previous.rewrites:
        return "expected", "compaction", point
    if point == "model":
        return "expected", "route_change", point
    if point in _DIVERGED_CAUSES:
        return "surprise", _DIVERGED_CAUSES[point], point
    if current.effort != previous.effort:
        return "surprise", "effort_changed", point
    if current.thinking != previous.thinking:
        return "surprise", "thinking_changed", point
    if current.clock_expired:
        return "surprise", "expired", point
    return "surprise", "provider", point


_CONFIDENCE = {"expected": "expected", "expired": "possible", "provider": "unknown"}


def classify(ledger: MissLedger, current: RequestFacts, *, read: int, write: int, prompt: int) -> None:
    """Fold one answered request into ``ledger`` (pure: no agent, no clock)."""
    previous, cached = ledger.answered, ledger.answered_cached
    ledger.in_flight, ledger.requests = None, ledger.requests + 1
    if read + write <= 0:
        ledger.observed = "unreported"
        return  # the baseline stays the last reply that reported its cache
    ledger.answered, ledger.answered_cached = current, read + write
    if previous is None or cached <= 0:
        ledger.observed = "first"
        return
    if read >= cached * MISS_READ_SHARE:
        ledger.observed = "hit"
        return
    ledger.observed = "miss"
    kind, cause, point = _cause(previous, current)
    if kind == "expected":
        ledger.expected += 1
    else:
        ledger.surprises += 1
        ledger.recached_tokens += max(0, prompt - read)
    confidence = "expected" if kind == "expected" else _CONFIDENCE.get(cause, "likely")
    ledger.last = MissReport(at=current.sent_at, kind=kind, cause=cause, confidence=confidence, read_tokens=read,
                             write_tokens=write, prompt_tokens=prompt, diverged_at=point)


def observe_response(agent: Any, usage: Any) -> None:
    """Fold the reply of the request :func:`observe_request` saw. Never raises."""
    try:
        ledger = _ledger(agent)
        current = ledger.in_flight
        if current is None:
            return
        read = int(getattr(usage, "cache_read_tokens", 0) or 0)
        write = int(getattr(usage, "cache_write_tokens", 0) or 0)
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        classify(ledger, current, read=read, write=write, prompt=prompt)
    except Exception:
        logger.debug("prompt-cache miss: response not observed", exc_info=True)


def miss_payload(agent: Any) -> Optional[dict[str, Any]]:
    """The ``prompt_cache_miss`` shape surfaces carry; None before any reply was observed."""
    ledger = getattr(agent, _ATTR, None) if agent is not None else None
    return ledger.payload() if isinstance(ledger, MissLedger) else None


def render_miss_line(payload: Any) -> Optional[str]:
    """``/context``'s line about the last miss, or None while nothing was observed."""
    from agent.i18n import t

    if not isinstance(payload, dict):
        return None
    counts = t("gateway.context.cache_miss_counts", expected=int(payload.get("expected") or 0),
               surprises=int(payload.get("surprises") or 0), recached=f"{int(payload.get('recached_tokens') or 0):,}")
    if payload.get("observed") == "unreported":
        return t("gateway.context.cache_miss_unreported")
    last = payload.get("last")
    if not isinstance(last, dict):
        return f"{t('gateway.context.cache_miss_none')} {counts}"
    cause = t(f"gateway.context.cache_miss_cause.{last.get('cause')}")
    confidence = t(f"gateway.context.cache_miss_confidence.{last.get('confidence')}")
    return t("gateway.context.cache_miss_last", cause=cause, confidence=confidence,
             at=time.strftime("%H:%M", time.localtime(float(last.get("at") or 0)))) + f" {counts}"


__all__ = ["MissLedger", "MissReport", "RequestFacts", "classify", "miss_payload", "observe_request",
           "observe_response", "render_miss_line", "request_effort", "request_thinking"]
