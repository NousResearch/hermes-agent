"""Prompt-cache clock: until when this session's cached prompt prefix stays warm, per route.

One record per successful attempt that read or wrote the cache: the tier the request actually
asked for (read from the payload sent, not from config), its send time, the tier(s) the response
proved (Anthropic ``ephemeral_5m/1h_input_tokens``, OpenAI Responses ``ttl_30m/12h_tokens``), and
the resulting COVERAGE: one deadline per tier the cached prefix holds. Every consumer (``/context``
today; keep-alive, cold-cache pruning and idle compaction later) reads :func:`cache_window` (or
:func:`stored_cache_window` with no live agent) instead of re-deriving a TTL.
On Hermes' own managed llama-server every reply is recorded, cached tokens or none: its prompt
stays in the slot that answered until the idle model is unloaded.

The cache spec follows the request's caching semantics (three route classes):

- Anthropic spec: the request carries ``cache_control`` markers (Claude on any wire or gateway,
  MiniMax / Kimi / z.ai Anthropic endpoints, Qwen's explicit cache). The 5m or 1h it asked for is
  declared, clamped by the route's ceiling (``prompt_caching.route_ttl_ceilings``, else the provider's
  ``prompt_cache_max_ttl``); a read restarts the tier, so ``deadline = read + tier``. A provider whose
  own runtime places the markers (Claude Code behind DirectSDK) declares this spec instead
  (``prompt_cache_spec``): Hermes asked for no tier there, so only a reply's split proves one.
- Google implicit: unmarked requests on native Google Gemini routes (AI Studio, Google AI Ultra,
  and Gemini models on global or regional Vertex AI, unless overridden by ``prompt_cache_spec``) use
  opportunistic implicit caching with no guaranteed TTL (RAM best-effort up to 24h; Gemini 4 SSD
  retention is creation-based up to 12h). Recorded as ``assumed`` with no guarantee and no estimated
  end by default (so neither keep-alives nor 30m cold prunes fire); an explicit ``route_ttl_ceilings``
  entry (``5m``/``30m``/``1h``/``12h``/``24h``) sets an assumed display estimate refreshed on reads
  without adding a guarantee or cold-prune authority.
- OpenAI spec: every other request with no marker on a cached route (OpenAI of any generation,
  DeepSeek, Qwen's implicit cache, GLM, xAI, non-Gemini Vertex partner models, any OpenAI-compatible
  endpoint) is one automatic prefix cache treated as 30 minutes (clamped by the route's ceiling),
  renewed by a read: ``deadline = max(existing, read + min(tier, 30m))``. A proven 12h write
  (Responses ``ttl_12h_tokens``) is fixed at ``write + 12h`` (unless clamped by a ceiling): a read
  only extends the 30-minute floor. On non-OpenAI vendors the 30 minutes is an assumption; the
  warmer stops for the session after repeated missed keep-alives.

Two ends per window, because a documented minimum is not an expiry:

- ``guaranteed_until``: the EARLIEST coverage deadline, so the whole cached prefix is warm before
  it (a response that wrote two tiers is only as warm as its shorter one). ``None`` = no guarantee.
- ``estimated_until``: after it the entry is treated as gone (cold offload and expiry act on it when
  confidence is ``proven`` or ``declared``): the latest coverage deadline, except where the request
  or the host says the entry outlives the warming deadline. A request that asks ``prompt_cache_retention: 24h`` keeps 30m as
  its guarantee (warming still refreshes at 25 minutes) but is estimated to live ``read + 24h``; a
  local or private-network endpoint (loopback, RFC-1918, ``*.local``: a llama.cpp / vLLM / Ollama
  box) evicts on memory pressure, not on a clock, so it has no estimated end (``None`` with a known
  confidence) and is never cold on the clock, unless its provider declares a cache spec (an external
  process's ``process://<name>`` reads as a local host). A route switch or compaction still invalidates both.

Consumers ask :func:`cache_certainly_warm` (before ``guaranteed_until``) or
:func:`cache_certainly_cold` (past ``estimated_until``; never past only a minimum). Between the two
the cache MAY still be warm. An unknown window is neither.

Storage is advisory here: a failed read (SQLite, a worker's owner RPC) makes the window
``unknown`` (``storage_unavailable``) and never raises into the turn that produced a reply.

Validity: an event is bound to the session id, the full route (provider, normalized base URL with
scheme, host, port and path, model) and the session's durable context generation (how many rows a
compaction or prune archived: it survives restarts and only grows). Any difference makes the window
``unknown``. A resumed agent restores and validates the saved event BEFORE folding its first
response, so a first pure read keeps the saved proof.

Confidence: ``proven`` (the response named the tier), ``declared`` (what we sent, on a route known
to honour it), ``assumed`` (no guarantee), ``unknown`` (no published retention, or the cache moved:
route switch, fallback, compaction, or a runtime whose requests Hermes does not build, including a
runtime that places its own markers and whose reply named no tier).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Optional

from agent.prompt_caching import TTL_SECONDS, declared_cache_spec, route_ttl_ceiling
from agent.reasoning_effort import bare_gemini_model_id
from utils.urls import base_url_host_matches, base_url_hostname

logger = logging.getLogger(__name__)

PROVEN, DECLARED, ASSUMED, UNKNOWN = "proven", "declared", "assumed", "unknown"
STORAGE_UNAVAILABLE = -1  # a generation read that failed: never equal to a real (>= 0) generation
_CONFIDENCE_RANK = {UNKNOWN: 0, ASSUMED: 1, DECLARED: 2, PROVEN: 3}
_OPENAI_READ_FLOOR = "30m"
#: ``prompt_cache_retention`` values a request can ask for, as the entry's estimated lifetime.
_RETENTION_SECONDS = {"24h": TTL_SECONDS["24h"]}
#: Native Google Gemini providers whose unmarked hits are opportunistic implicit caches.
_GOOGLE_IMPLICIT_PROVIDERS = frozenset({
    "gemini", "google", "google-gemini", "google-ai-studio",
    "google-ai-ultra", "google-account", "solstice", "solstice-oauth",
})
#: Vertex AI hosts both Gemini and partner models; only Gemini model ids use Google implicit caching.
_VERTEX_PROVIDERS = frozenset({"vertex", "vertex-ai", "google-vertex", "gcp-vertex", "vertexai"})
#: Route classes saved by earlier builds, read as the API spec they were sent on.
_LEGACY_CLASSES = {"openai_ttl": "openai_spec", "openai_retention": "openai_spec", "implicit": "openai_spec",
                   "route_ceiling": "anthropic_spec", "anthropic_native": "anthropic_spec",
                   "openrouter_claude": "anthropic_spec", "anthropic_gateway": "anthropic_spec"}


@dataclass(frozen=True)
class CacheEvent:
    """The cache state after the latest successful attempt that touched it."""

    route: tuple[str, str, str]  # (provider, normalized base_url, model) the agent displayed when sent
    destination: tuple[str, str, str]  # where the request went (the MoA aggregator slot for MoA)
    route_class: str
    requested_ttl: Optional[str]
    sent_at: float
    read_tokens: int
    write_tokens: int
    tier: Optional[str]  # tier of the earliest deadline (or the assumed figure when nothing is guaranteed)
    confidence: str
    reason: str
    coverage: dict[str, float] = field(default_factory=dict)  # tier -> deadline, every tier still covered
    guaranteed_until: Optional[float] = None
    estimated_until: Optional[float] = None
    session_id: str = ""
    generation: Optional[int] = None  # SessionDB.prompt_cache_generation when recorded
    upstream: Optional[str] = None  # :func:`response_upstream` of the reply, when the wire names it


@dataclass(frozen=True)
class CacheWindow:
    guaranteed_until: Optional[float]  # the whole prefix is warm before this; None = no guarantee
    estimated_until: Optional[float]  # certainly gone after this; None = unknown
    tier: Optional[str]
    confidence: str
    reason: str
    refreshed_at: Optional[float] = None
    coverage: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Ctx:
    route_class: str
    requested_ttl: Optional[str]
    retention: Optional[str]
    write_tiers: dict[str, int]
    write_tokens: int
    ceiling: Optional[str]


@dataclass(frozen=True)
class _Verdict:
    tiers: tuple[str, ...]  # tiers this response guarantees for what it wrote (or read, with no prior state)
    confidence: str
    reason: str


# ── Request side ────────────────────────────────────────────────────────────


def _block_marker_ttls(block: Any, out: set[str]) -> None:
    if not isinstance(block, dict):
        return
    content = block.get("content")
    for part in (block, *(content if isinstance(content, list) else ())):
        marker = part.get("cache_control") if isinstance(part, dict) else None
        if isinstance(marker, dict):
            out.add(marker.get("ttl") or "5m")


def _list_field(api_kwargs: dict, key: str) -> list:
    value = api_kwargs.get(key)
    return value if isinstance(value, list) else []


def _marker_ttl(api_kwargs: dict) -> Optional[str]:
    """Shortest ``cache_control`` TTL on the wire (the planner puts breakpoints on the system
    prompt, the tools tail and the last few messages), or None when the request has no marker."""
    found: set[str] = set()
    messages, tools = _list_field(api_kwargs, "messages"), _list_field(api_kwargs, "tools")
    for block in (*_list_field(api_kwargs, "system"), *messages[:2], *messages[-4:], *tools[-1:]):
        _block_marker_ttls(block, found)
    return min(found, key=lambda ttl: TTL_SECONDS.get(ttl, 0)) if found else None


def _wire_field(api_kwargs: dict, key: str) -> Any:
    extra = api_kwargs.get("extra_body")
    return api_kwargs.get(key) if key in api_kwargs else (extra.get(key) if isinstance(extra, dict) else None)


def attempt_facts(api_kwargs: Any) -> Optional[dict[str, Any]]:
    """What one request payload asks of the cache, stamped with its send time."""
    if not isinstance(api_kwargs, dict):
        return None
    options = _wire_field(api_kwargs, "prompt_cache_options")
    return {
        "sent_at": time.time(),
        "marker_ttl": _marker_ttl(api_kwargs),
        "openai_ttl": options.get("ttl") if isinstance(options, dict) else None,
        "retention": _wire_field(api_kwargs, "prompt_cache_retention"),
    }


def record_attempt_sent(agent: Any, api_kwargs: Any) -> None:
    """Stamp THIS attempt's send time and the tier it asks for (retries never shorten the window)."""
    facts = attempt_facts(api_kwargs)
    if facts is not None:
        agent._prompt_cache_attempt = facts


# ── Route classes and rules ─────────────────────────────────────────────────


def _is_vertex_base_url(base_url: str) -> bool:
    """True for Vertex AI endpoints: global ``aiplatform.googleapis.com``, subdomains, or
    regional ``<region>-aiplatform.googleapis.com`` hosts."""
    host = base_url_hostname(base_url)
    return bool(host) and (
        host == "aiplatform.googleapis.com"
        or host.endswith(".aiplatform.googleapis.com")
        or (host.endswith("-aiplatform.googleapis.com") and not host.startswith("-"))
    )


def _is_google_implicit_route(provider: str, base_url: str, model: str) -> bool:
    """True when an unmarked cache hit comes from Google's opportunistic implicit cache
    (AI Studio / Google AI Ultra ``generativelanguage.googleapis.com``, or a Gemini model on
    Vertex AI ``aiplatform.googleapis.com`` / ``<region>-aiplatform.googleapis.com``).
    Partner models on Vertex stay on their own spec."""
    provider_lower = (provider or "").strip().lower()
    if provider_lower in _GOOGLE_IMPLICIT_PROVIDERS or base_url_host_matches(
        base_url, "generativelanguage.googleapis.com"
    ):
        return True
    if provider_lower in _VERTEX_PROVIDERS or _is_vertex_base_url(base_url):
        return bare_gemini_model_id(model).split("/")[-1].lower().startswith("gemini")
    return False


def classify_route(*, provider: str, base_url: str, api_mode: str, model: str,
                   has_markers: bool, retention: Optional[str]) -> str:
    """Which cache spec governs the request: ``anthropic_spec`` whenever ``cache_control`` markers
    are present (Claude anywhere, MiniMax / Kimi / z.ai Anthropic endpoints, Qwen's explicit cache),
    else the spec its provider profile declares for the markers its own runtime places
    (``prompt_cache_spec``: Claude Code behind DirectSDK), ``google_implicit`` on unmarked native
    Google Gemini routes whose implicit cache has no guaranteed TTL, and ``openai_spec`` for every
    other unmarked cached request."""
    if has_markers:
        return "anthropic_spec"
    if spec := declared_cache_spec(provider, base_url):
        return spec
    if _is_google_implicit_route(provider, base_url, model):
        return "google_implicit"
    return "openai_spec"


def _openai_options(attempt: dict, route_class: str) -> tuple[Optional[str], Any]:
    """``(ttl, retention)`` of the request's OpenAI cache options, counted on OpenAI-spec routes (and, as
    before, on a request carrying markers). A marker-less route declared Anthropic spec or classified as
    Google implicit ignores OpenAI options so they prove no tier and stretch no expiry."""
    if route_class == "openai_spec" or attempt.get("marker_ttl") is not None:
        return attempt.get("openai_ttl"), attempt.get("retention")
    return None, None


def _written_tiers(tiers: dict[str, int]) -> tuple[str, ...]:
    return tuple(sorted((t for t, n in tiers.items() if n > 0 and t in TTL_SECONDS), key=TTL_SECONDS.__getitem__))


def _clamp_tiers(tiers: tuple[str, ...], confidence: str, reason: str, ceiling: Optional[str],
                 *, annotate_unclamped: bool = False) -> _Verdict:
    if ceiling is None or all(TTL_SECONDS.get(t, 0) <= TTL_SECONDS[ceiling] for t in tiers):
        if annotate_unclamped and ceiling is not None and confidence != PROVEN:
            return _Verdict(tiers, confidence, f"route_ceiling_{ceiling}")
        return _Verdict(tiers, confidence, reason)
    clamped = tuple(sorted({min((t, ceiling), key=lambda ttl: TTL_SECONDS.get(ttl, 0)) for t in tiers},
                           key=TTL_SECONDS.__getitem__))
    return _Verdict(clamped, DECLARED, f"route_ceiling_{ceiling}")


def _rule_anthropic_spec(ctx: _Ctx) -> _Verdict:
    """Claude rules: the tier the request asked for is declared (a response that names its tiers proves
    them), clamped by the route's ceiling when one is declared or configured: a route that keeps less
    than it reports is believed at its ceiling. A request without markers (its runtime placed them and
    picked 5m or 1h) declares no tier: only the response's split names it, else nothing is guaranteed."""
    proven, requested = _written_tiers(ctx.write_tiers), ctx.requested_ttl
    if proven:
        tiers, confidence, reason = proven, PROVEN, "anthropic_usage_split"
    elif requested is not None and requested in TTL_SECONDS:
        tiers, confidence, reason = (requested,), DECLARED, "anthropic_requested"
    else:
        return _Verdict((), UNKNOWN, "runtime_tier_unreported")
    return _clamp_tiers(tiers, confidence, reason, ctx.ceiling, annotate_unclamped=True)


def _rule_openai_spec(ctx: _Ctx) -> _Verdict:
    """One automatic prefix cache, 30 minutes renewed by a read (OpenAI's documented GPT-5.6 minimum,
    https://developers.openai.com/api/docs/guides/prompt-caching , applied to every OpenAI-spec route),
    clamped by the route's ceiling when one is declared or configured. An assumption on non-OpenAI
    vendors: the first keep-alive that misses stops warming for the session."""
    proven = _written_tiers(ctx.write_tiers)
    tiers, confidence, reason = (proven, PROVEN, "openai_write_tier") if proven else (
        (_OPENAI_READ_FLOOR,), DECLARED, "openai_spec_30m")
    return _clamp_tiers(tiers, confidence, reason, ctx.ceiling)


def _rule_google_implicit(ctx: _Ctx) -> _Verdict:
    """Native Google Gemini implicit caching is opportunistic with no guaranteed TTL (RAM best-effort
    up to 24h; Gemini 4 SSD retention is creation-based up to 12h; keep-alives do not guarantee
    retention). Recorded as ASSUMED with no guarantee so keep-alives never fire and a 30m idle gap
    never triggers a cold prune. An explicit ``route_ttl_ceiling`` sets an assumed display estimate
    (refreshed on reads via ``_REFRESH["google_implicit"]``) with no guarantee and no cold-prune
    authority."""
    if ctx.ceiling is not None:
        return _Verdict((ctx.ceiling,), ASSUMED, f"route_ceiling_{ctx.ceiling}")
    return _Verdict((), ASSUMED, "google_implicit")


_RULES: dict[str, Callable[[_Ctx], _Verdict]] = {
    "anthropic_spec": _rule_anthropic_spec,
    "openai_spec": _rule_openai_spec,
    "google_implicit": _rule_google_implicit,
}


def _refresh_restart(deadline: float, tier: str, at: float) -> float:
    return at + TTL_SECONDS[tier]


def _refresh_openai(deadline: float, tier: str, at: float) -> float:
    return max(deadline, at + min(TTL_SECONDS[tier], TTL_SECONDS[_OPENAI_READ_FLOOR]))


# How a read moves a covered tier's deadline; route classes absent here never hold coverage.
_REFRESH: dict[str, Callable[[float, str, float], float]] = {
    "anthropic_spec": _refresh_restart,
    "openai_spec": _refresh_openai,
    "google_implicit": _refresh_restart,
}


def _carry_entry(tier: str, deadline: float, sent_at: float, ceiling: Optional[str]) -> tuple[str, float, bool]:
    """Clamp a carried ``(tier, deadline)`` recorded at ``sent_at`` against the active ``ceiling``."""
    if ceiling is None or ceiling not in TTL_SECONDS:
        return tier, deadline, False
    ceil_s = TTL_SECONDS[ceiling]
    eff_tier = min((tier, ceiling), key=TTL_SECONDS.__getitem__)
    eff_deadline = min(deadline, sent_at + ceil_s)
    return eff_tier, eff_deadline, (eff_tier != tier or eff_deadline < deadline)


def _fold_coverage(previous: Optional[CacheEvent], verdict: _Verdict, route_class: str, at: float,
                   read: int, write: int, ceiling: Optional[str] = None) -> tuple[dict[str, float], bool, bool]:
    """``(coverage after this response, whether any earlier coverage carried over, whether a ceiling
    clamped carried state)``. A read refreshes every still-live tier (bounded by the active ceiling) by
    the route's rule; a write (or a read with nothing carried) adds the tiers it guarantees. A tier
    present twice keeps the EARLIER deadline."""
    refresh = _REFRESH.get(route_class)
    if refresh is None or (route_class == "google_implicit" and ceiling is None):
        return {}, False, False
    coverage: dict[str, float] = {}
    carried_clamped = False
    if read > 0 and previous is not None:
        for tier, deadline in previous.coverage.items():
            if tier not in TTL_SECONDS:
                continue
            eff_tier, eff_deadline, was_clamped = _carry_entry(tier, deadline, previous.sent_at, ceiling)
            if eff_deadline > at:
                refreshed = refresh(eff_deadline, eff_tier, at)
                coverage[eff_tier] = min(coverage.get(eff_tier, refreshed), refreshed)
                carried_clamped = carried_clamped or was_clamped
    carried = bool(coverage)
    if write > 0 or not carried:
        for tier in verdict.tiers:
            deadline = at + TTL_SECONDS[tier]
            coverage[tier] = min(coverage.get(tier, deadline), deadline)
    return coverage, carried, carried_clamped


def _ends(coverage: dict[str, float]) -> tuple[Optional[float], Optional[float]]:
    return (min(coverage.values()), max(coverage.values())) if coverage else (None, None)


def _estimated_end(coverage: dict[str, float], *, provider: str, base_url: str, retention: Any, at: float,
                   previous: Optional[CacheEvent], carried: bool, idle_from: float,
                   ceiling: Optional[str] = None) -> tuple[Optional[float], bool]:
    """When the entry is treated as gone (and whether ``ceiling`` clamped a carried estimate): for a local
    endpoint, the managed server's unload counted from ``idle_from`` (the response's completion: the model
    idles from there, not from the send) or None; else the latest coverage deadline, stretched to
    ``at + min(retention, ceiling)`` when the request asked for a longer retention (and never shortened
    below what a carried event already estimated, bounded by the active ceiling). A route whose provider
    declares its cache spec is on that spec's clock wherever its URL points: an external process's
    ``process://<name>`` reads as a local host, but the cache behind it is the hosted API's. Undeclared, it
    stays local: the OpenAI-spec renewal is only a guess there, and pruning on it broke warm 1h entries."""
    from agent.model_metadata import is_local_endpoint

    if not coverage:
        return None, False
    if is_local_endpoint(base_url) and declared_cache_spec(provider, base_url) is None:
        return _managed_unload_end(base_url, max(at, idle_from)), False
    estimated = max(coverage.values())
    ceil_s = TTL_SECONDS[ceiling] if ceiling and ceiling in TTL_SECONDS else None
    if isinstance(retention, str) and retention in _RETENTION_SECONDS:
        retention_s = _RETENTION_SECONDS[retention]
        if ceil_s is not None:
            retention_s = min(retention_s, ceil_s)
        estimated = max(estimated, at + retention_s)
    est_clamped = False
    if carried and previous is not None and previous.estimated_until is not None:
        prev_est = previous.estimated_until
        if ceil_s is not None and prev_est > previous.sent_at + ceil_s:
            prev_est = previous.sent_at + ceil_s
            est_clamped = True
        if prev_est > at:
            estimated = max(estimated, prev_est)
    return estimated, est_clamped


def _managed_unload_end(base_url: str, idle_from: float) -> Optional[float]:
    """When Hermes' own managed llama-server has certainly unloaded an idle model (and its prompt cache):
    the idle-unload limit plus two sweeps after the model went idle (the last request finished). A
    user's own local server has no time-based expiry (None)."""
    from hermes_cli.local_runtime.growth import is_managed_endpoint

    if not is_managed_endpoint(base_url):
        return None
    from hermes_cli.local_runtime.bootstrap import _SWEEP_EVERY_S
    from hermes_cli.local_runtime.supervisor import LlamaServerSupervisor

    return idle_from + LlamaServerSupervisor.IDLE_UNLOAD_S + 2 * _SWEEP_EVERY_S


def _managed_idle_end(provider: str, base_url: str, idle_from: float) -> Optional[float]:
    """:func:`_managed_unload_end` for a route on that clock: None for a hosted route (answered without
    reading the local runtime's state), a provider that declares its cache spec, and a user's own local
    server."""
    from agent.model_metadata import is_local_endpoint

    if not is_local_endpoint(base_url) or declared_cache_spec(provider, base_url) is not None:
        return None
    return _managed_unload_end(base_url, idle_from)


def request_out_end(agent: Any) -> Optional[float]:
    """The managed server's unload counted from the turn's latest request, while its reply is not on the
    clock yet: the model is busy from that send, so its idle wait starts no earlier. None on every other
    route, before the session's first reply, and once the reply is folded (its event counts from the
    reply's completion)."""
    attempt, event = getattr(agent, "_prompt_cache_attempt", None), getattr(agent, "_prompt_cache_clock", None)
    sent_at = attempt.get("sent_at") if isinstance(attempt, dict) else None
    if not isinstance(event, CacheEvent) or not isinstance(sent_at, (int, float)) or sent_at <= event.sent_at:
        return None
    return _managed_idle_end(str(getattr(agent, "provider", "") or ""), str(getattr(agent, "base_url", "") or ""),
                             float(sent_at))


def _confidence(verdict: _Verdict, previous: Optional[CacheEvent], carried: bool, write: int,
                *, ceiling: Optional[str] = None, carried_clamped: bool = False) -> tuple[str, str]:
    """A pure read keeps the carried proof (the entry it hit was written at that tier), clamped to
    ``DECLARED`` when an active route ceiling shortened the carried window; a write on top of carried
    coverage is only as sure as the weaker of the two."""
    if not carried or previous is None:
        return verdict.confidence, verdict.reason
    prev_conf, prev_reason = previous.confidence, previous.reason
    if carried_clamped and ceiling is not None:
        prev_conf = min(prev_conf, DECLARED, key=_CONFIDENCE_RANK.__getitem__)
        prev_reason = f"route_ceiling_{ceiling}"
    if write == 0:
        return prev_conf, prev_reason
    return min(verdict.confidence, prev_conf, key=_CONFIDENCE_RANK.__getitem__), verdict.reason


# ── Identity ────────────────────────────────────────────────────────────────


def _route_key(provider: Any, base_url: Any, model: Any) -> tuple[str, str, str]:
    from hermes_cli.route_identity import normalize_route_base_url
    return (str(provider or ""), normalize_route_base_url(str(base_url or "")), str(model or ""))


#: Reply fields that name the upstream a gateway routed the request to (OpenRouter's ``provider``).
_UPSTREAM_FIELDS = ("provider",)
_ID_FAMILY = re.compile(r"^([A-Za-z]+)[-_]")


def response_upstream(response: Any) -> Optional[str]:
    """Which upstream served ``response``, as far as the wire tells: a field the gateway names it in,
    else the family of the response id (Nous serves one Claude model from two upstreams, ``chatcmpl-*``
    and ``gen-*`` ids, and each keeps its own cache). None when the reply carries neither."""
    for name in _UPSTREAM_FIELDS:
        value = getattr(response, name, None)
        if isinstance(value, str) and value:
            return value
    rid = getattr(response, "id", None)
    match = _ID_FAMILY.match(rid) if isinstance(rid, str) else None
    return match.group(1) if match else None


def upstream_switched(before: Optional[str], after: Optional[str]) -> bool:
    """Both replies name their upstream and the names differ: a miss there is routing, not lifetime."""
    return bool(before and after and before != after)


def _display_route(agent: Any) -> tuple[str, str, str]:
    return _route_key(getattr(agent, "provider", ""), getattr(agent, "base_url", ""), getattr(agent, "model", ""))


def _compression_count(agent: Any) -> int:
    """This process's witness of context rewrites: compressions, plus the in-place archives
    (prune) a worker store counts, which leave ``compression_count`` alone."""
    rewrites = getattr(getattr(agent, "_session_db", None), "context_rewrites", 0)
    return (int(getattr(getattr(agent, "context_compressor", None), "compression_count", 0) or 0)
            + (rewrites if isinstance(rewrites, int) else 0))


def _storage_errors() -> tuple[type[BaseException], ...]:
    """What a store read can raise: SQLite and the filesystem on the owner, the storage interface's
    errors through a handle, the owner RPC in a worker."""
    from agent.runtime_session_store import WorkerPersistenceError
    from persistence.core.errors import PersistenceError
    return sqlite3.Error, OSError, PersistenceError, WorkerPersistenceError


def _clock_store(agent: Any) -> Any:
    """Where the agent's clock reads go: its storage interface handle's usage repository, else its own
    store (a worker's ``RuntimeSessionStore``, which serves neither read)."""
    from agent.agent_init_session import agent_interface
    handle = agent_interface(agent)
    return handle.usage if handle is not None else getattr(agent, "_session_db", None)


def _stored_clock(store: Any) -> Optional[Callable[[str], Any]]:
    """The store's clock read as a ``{"clock", "last_assistant_at", "generation"}`` mapping, or None."""
    reader: Any = getattr(store, "prompt_cache_clock", None)
    if callable(reader):
        clock_reader = reader
        def read(session_id: str) -> dict[str, Any]:
            record = clock_reader(session_id)
            if record is None:
                return {}
            return {"clock": record.clock, "last_assistant_at": record.last_assistant_at,
                    "generation": record.generation}
        return read
    reader = getattr(store, "get_prompt_cache_clock", None)
    return reader if callable(reader) else None


def current_generation(db: Any, session_id: Any) -> Optional[int]:
    """The session's durable context generation; None when the store has none (no session db),
    :data:`STORAGE_UNAVAILABLE` when the read failed."""
    reader = getattr(db, "prompt_cache_generation", None)
    if not session_id or not callable(reader):
        return None
    try:
        value = reader(str(session_id))
    except _storage_errors() as exc:
        logger.debug("prompt-cache clock: generation read failed for %s (%s); window unknown", session_id, exc)
        return STORAGE_UNAVAILABLE
    return value if isinstance(value, int) else None


def _invalid_reason(event: CacheEvent, *, session_id: str, generation: Optional[int],
                    route: Optional[tuple[str, str, str]]) -> Optional[str]:
    """Why *event* no longer describes the cache the next request reaches, or None."""
    if event.session_id and event.session_id != session_id:
        return "session_rotated"
    if STORAGE_UNAVAILABLE in (generation, event.generation):
        return "storage_unavailable"
    if generation is not None and event.generation != generation:
        return "compacted"
    if route is not None and event.route != route:
        return "route_changed"
    return None


def _agent_generation(agent: Any) -> Optional[int]:
    return current_generation(_clock_store(agent), getattr(agent, "session_id", None))


def _agent_invalid_reason(agent: Any, event: CacheEvent, generation: Optional[int]) -> Optional[str]:
    # No durable generation (a worker store): this process's compressor count is the only witness.
    if generation is None and getattr(agent, "_prompt_cache_compression_mark", 0) != _compression_count(agent):
        return "compacted"
    return _invalid_reason(event, session_id=str(getattr(agent, "session_id", "") or ""), generation=generation,
                           route=_display_route(agent))


def context_witness(agent: Any) -> tuple[str, Optional[int], int, tuple[str, str, str]]:
    """What identifies the prompt and route the session's next request uses: session id, durable
    generation, this process's rewrite count and the display route. A request sent outside the loop
    (a keep-alive) captures it when armed and folds its reply only while it still matches."""
    return (str(getattr(agent, "session_id", "") or ""), _agent_generation(agent), _compression_count(agent),
            _display_route(agent))


def _set_event(agent: Any, event: Optional[CacheEvent], *, mark: Optional[int] = None) -> None:
    agent._prompt_cache_clock = event
    agent._prompt_cache_compression_mark = _compression_count(agent) if mark is None else mark


# ── Response side ───────────────────────────────────────────────────────────


def _valid_previous(agent: Any, generation: Optional[int]) -> Optional[CacheEvent]:
    """The event this response folds onto: the saved one on a resumed agent (restored first), and
    only while it still describes the same cache."""
    if not getattr(agent, "_prompt_cache_clock_restored", False):
        restore_cache_clock(agent)
    previous = getattr(agent, "_prompt_cache_clock", None)
    if not isinstance(previous, CacheEvent) or previous.confidence == UNKNOWN:
        return None
    return None if _agent_invalid_reason(agent, previous, generation) else previous


def _moa_destination(agent: Any) -> tuple[Optional[dict], Optional[dict]]:
    """``(route, attempt)`` of the MoA aggregator request the client really sent, or ``(None, None)``."""
    client = getattr(agent, "client", None)
    route = getattr(client, "last_aggregator_route", None)
    if not isinstance(route, dict):
        return None, None
    attempt = getattr(client, "last_aggregator_attempt", None)
    return route, attempt if isinstance(attempt, dict) else None


def _learn(previous: Optional[CacheEvent], provider: str, base_url: str, model: str, attempt: dict[str, Any],
           read: int, write: int, at: float, *, upstream: Optional[str] = None, session_id: str = "") -> None:
    """Feed the cross-session route store (``agent.prompt_cache_routes``) with this response: its gap
    since the same prefix was last touched, against the tier the clock held for it. A reply from another
    upstream than the one that cached the prefix teaches nothing about how long that cache lives, and
    an ``assumed`` window (e.g. opportunistic ``google_implicit`` or a transcript fallback) has no
    guaranteed tier to count misses against."""
    from agent.prompt_cache_routes import observe

    if previous is not None and upstream_switched(previous.upstream, upstream):
        return
    tier_s = (
        TTL_SECONDS.get(previous.tier or "")
        if previous is not None and previous.confidence in (PROVEN, DECLARED)
        else None
    )
    observe(provider=provider, base_url=base_url, model=model, explicit=attempt.get("marker_ttl") is not None,
            read=read, write=write, gap_s=(at - previous.sent_at) if previous is not None else None, tier_s=tier_s,
            replay=bool(attempt.get("replay")), session_id=session_id)


def _learn_silent_miss(agent: Any, usage: Any, *, model: str, provider: str, base_url: str,
                       attempt: Optional[dict[str, Any]], upstream: Optional[str] = None) -> None:
    """An automatic cache that reports nothing at all on a miss (no read, no write) still taught us
    something when the same prefix, big enough to cache, was cached moments ago on this route."""
    from agent.prompt_cache_lifecycle import MIN_CACHEABLE_PREFIX_TOKENS

    previous = getattr(agent, "_prompt_cache_clock", None)
    if (not isinstance(previous, CacheEvent) or previous.confidence == UNKNOWN or _moa_destination(agent)[0]
            or int(getattr(usage, "prompt_tokens", 0) or 0) < max(MIN_CACHEABLE_PREFIX_TOKENS, previous.read_tokens)
            or previous.destination != _route_key(provider, base_url, model)
            or _agent_invalid_reason(agent, previous, _agent_generation(agent))):
        return
    attempt = attempt or getattr(agent, "_prompt_cache_attempt", None) or {}
    _learn(previous, provider, base_url, model, attempt, 0, 0, float(attempt.get("sent_at") or time.time()),
           upstream=upstream, session_id=str(getattr(agent, "session_id", "") or ""))


def record_cache_response(agent: Any, usage: Any, *, model: str, provider: str, base_url: str,
                          api_mode: str, attempt: Optional[dict[str, Any]] = None,
                          witness: Optional[tuple[str, Optional[int], int, tuple[str, str, str]]] = None,
                          upstream: Optional[str] = None) -> Optional[CacheEvent]:
    """Fold one response into the clock. ``model``/``provider``/``base_url``/``api_mode`` are the
    request's destination; a MoA client's resolved aggregator route and payload win over them.
    ``attempt`` (:func:`attempt_facts`) and ``witness`` (:func:`context_witness` when it was armed)
    are for a request sent outside the loop (a keep-alive): the event is stamped with the context
    that request was built from, so a rewrite committed meanwhile leaves the window unknown.
    ``upstream`` is :func:`response_upstream` of the reply. Called as the response completes.
    Returns the new event, or None when the response touched no cache (the previous window stands).
    A reply from Hermes' managed server always counts, cached tokens or none: it leaves its prompt in
    the slot that answered and restarts the model's idle wait."""
    read, write = int(getattr(usage, "cache_read_tokens", 0) or 0), int(getattr(usage, "cache_write_tokens", 0) or 0)
    touched = read + write > 0
    if not touched:
        _learn_silent_miss(agent, usage, model=model, provider=provider, base_url=base_url, attempt=attempt,
                           upstream=upstream)
        if _managed_idle_end(provider, base_url, 0.0) is None:
            return None
    moa_route, moa_attempt = _moa_destination(agent)
    if moa_route is not None:
        model, provider = moa_route.get("model") or model, moa_route.get("provider") or provider
        base_url, api_mode = moa_route.get("base_url") or "", moa_route.get("api_mode") or ""
    session_id, generation, mark, route = witness or (
        str(getattr(agent, "session_id", "") or ""), _agent_generation(agent), None, _display_route(agent))
    previous = _valid_previous(agent, generation)
    attempt = moa_attempt or attempt or getattr(agent, "_prompt_cache_attempt", None) or {}
    route_class = classify_route(provider=provider, base_url=base_url, api_mode=api_mode or "", model=model or "",
                                 has_markers=attempt.get("marker_ttl") is not None, retention=attempt.get("retention"))
    openai_ttl, retention = _openai_options(attempt, route_class)
    ctx = _Ctx(
        route_class=route_class, requested_ttl=attempt.get("marker_ttl") or openai_ttl, retention=retention,
        write_tiers=dict(getattr(usage, "cache_write_by_ttl", ()) or ()), write_tokens=write,
        ceiling=route_ttl_ceiling(provider, base_url),
    )
    verdict = _RULES[ctx.route_class](ctx)
    destination = _route_key(provider, base_url, model)
    if previous is not None and (previous.destination != destination or previous.route_class != ctx.route_class):
        previous = None
    at = float(attempt.get("sent_at") or time.time())
    if touched:  # a reply that reported nothing was weighed above (:func:`_learn_silent_miss`)
        _learn(previous, provider, base_url, model, attempt, read, write, at, upstream=upstream, session_id=session_id)
    coverage, carried, cov_clamped = _fold_coverage(
        previous, verdict, ctx.route_class, at, read, write, ceiling=ctx.ceiling
    )
    estimated, est_clamped = _estimated_end(
        coverage, provider=provider, base_url=base_url, retention=ctx.retention, at=at,
        previous=previous, carried=carried, idle_from=time.time(), ceiling=ctx.ceiling,
    )
    confidence, reason = _confidence(
        verdict, previous, carried, write, ceiling=ctx.ceiling, carried_clamped=cov_clamped or est_clamped
    )
    guaranteed = _ends(coverage)[0] if confidence in (PROVEN, DECLARED) else None
    if guaranteed is not None and estimated is not None:
        guaranteed = min(guaranteed, estimated)  # never warm past the moment the entry is certainly gone
    event = CacheEvent(
        route=route, destination=destination, route_class=ctx.route_class,
        requested_ttl=ctx.requested_ttl, sent_at=at, read_tokens=read, write_tokens=write,
        tier=min(coverage, key=coverage.__getitem__) if coverage else None,
        confidence=confidence if (coverage or confidence == ASSUMED) else UNKNOWN, reason=reason, coverage=coverage,
        guaranteed_until=guaranteed, estimated_until=estimated, session_id=session_id, generation=generation,
        upstream=upstream,
    )
    agent._prompt_cache_clock_restored = True  # a live event supersedes a store that could not be read
    _set_event(agent, event, mark=mark)
    return event


def declared_write_tier(event: CacheEvent) -> Optional[str]:
    """The tier THIS request's writes went to when the route declares it (no usage split): the
    request's TTL under the route rule. ``event.tier`` is the earliest deadline over the whole
    prefix, so a 1h write on top of an older 5m prefix would read as 5m."""
    provider, base_url = event.destination[0], event.destination[1]
    return _declared_tier(event.route_class, event.requested_ttl, event.write_tokens, provider, base_url)


def request_write_tier(api_kwargs: Any, usage: Any, *, provider: str, base_url: str, api_mode: str,
                       model: str) -> Optional[str]:
    """:func:`declared_write_tier` for a request sent outside the loop (a keep-alive or priming write),
    read from its own payload: its reply may not be folded into the clock (the context moved on), but
    its writes still went to the tier it asked for."""
    return _payload_tier(api_kwargs, int(getattr(usage, "cache_write_tokens", 0) or 0), provider=provider,
                         base_url=base_url, api_mode=api_mode, model=model)


def requested_cache_tier(api_kwargs: Any, *, provider: str, base_url: str, api_mode: str,
                         model: str) -> Optional[str]:
    """The tier a request's writes go to once it is sent, before its reply says anything: what its payload
    asks, under the route's rule and ceiling (the request in flight, kept warm while its reply generates)."""
    return _payload_tier(api_kwargs, 1, provider=provider, base_url=base_url, api_mode=api_mode, model=model)


def _payload_tier(api_kwargs: Any, write_tokens: int, *, provider: str, base_url: str, api_mode: str,
                  model: str) -> Optional[str]:
    attempt = attempt_facts(api_kwargs) or {}
    route_class = classify_route(provider=provider, base_url=base_url, api_mode=api_mode, model=model,
                                 has_markers=attempt.get("marker_ttl") is not None, retention=attempt.get("retention"))
    requested = attempt.get("marker_ttl") or _openai_options(attempt, route_class)[0]
    return _declared_tier(route_class, requested, write_tokens, provider, base_url)


def _declared_tier(route_class: str, requested_ttl: Optional[str], write_tokens: int, provider: str,
                   base_url: str) -> Optional[str]:
    verdict = _RULES[route_class](_Ctx(route_class, requested_ttl, None, {}, write_tokens,
                                       route_ttl_ceiling(provider, base_url)))
    return verdict.tiers[-1] if verdict.confidence == DECLARED and verdict.tiers else None


def record_unobserved_cache_response(agent: Any, usage: Any, *, reason: str) -> Optional[CacheEvent]:
    """A runtime whose requests Hermes does not build (the Codex app-server sets its own cache
    options): the cache moved but its window cannot be known, so it is recorded ``unknown`` and no
    older window outlives it."""
    read, write = int(getattr(usage, "cache_read_tokens", 0) or 0), int(getattr(usage, "cache_write_tokens", 0) or 0)
    if read + write <= 0:
        return None
    route = _display_route(agent)
    event = CacheEvent(
        route=route, destination=route, route_class="unobserved", requested_ttl=None, sent_at=time.time(),
        read_tokens=read, write_tokens=write, tier=None, confidence=UNKNOWN, reason=reason,
        session_id=str(getattr(agent, "session_id", "") or ""), generation=_agent_generation(agent),
    )
    agent._prompt_cache_clock_restored = True
    _set_event(agent, event)
    return event


# ── Persistence ─────────────────────────────────────────────────────────────


def event_to_json(event: CacheEvent) -> str:
    return json.dumps(asdict(event), separators=(",", ":"))


def _normalize_legacy_google_event(data: dict[str, Any], route: tuple[str, str, str],
                                   destination: tuple[str, str, str]) -> dict[str, Any]:
    """Migrate pre-#168473 native Gemini events saved as 30m ``openai_spec`` so resumed sessions and
    stored-only viewers do not cold-prune or display a fake 30m expiry before the next reply."""
    if data.get("route_class") != "openai_spec" or data.get("confidence") == PROVEN:
        return data
    dest = destination if any(destination) else route
    if len(dest) != 3 or declared_cache_spec(dest[0], dest[1]) not in (None, "google_implicit"):
        return data
    if not _is_google_implicit_route(dest[0], dest[1], dest[2]):
        return data
    return {
        **data,
        "route_class": "google_implicit",
        "tier": None,
        "confidence": ASSUMED,
        "reason": "google_implicit",
        "coverage": {},
        "guaranteed_until": None,
        "estimated_until": None,
    }


def event_from_json(raw: Any) -> Optional[CacheEvent]:
    try:
        data: Any = json.loads(raw) if isinstance(raw, str) else None
        if not isinstance(data, dict):
            return None
        # Saved by an earlier build: its per-vendor classes are the API spec they were sent on.
        data["route_class"] = _LEGACY_CLASSES.get(data.get("route_class"), data.get("route_class"))
        route, destination = tuple(data["route"]), tuple(data["destination"])
        data = _normalize_legacy_google_event(data, route, destination)
        return CacheEvent(**{**data, "route": route, "destination": destination})
    except (TypeError, ValueError, KeyError):  # a column written by a different build: no clock
        return None


def _fallback_event(agent: Any, last_assistant_at: float, generation: Optional[int]) -> CacheEvent:
    """No stored clock (a session from before this column): anchor on the newest assistant row and
    apply the current route's rule with no response evidence. Never a guarantee, at most an end."""
    from agent.prompt_caching import effective_cache_ttl
    provider, base_url = str(getattr(agent, "provider", "") or ""), str(getattr(agent, "base_url", "") or "")
    model = str(getattr(agent, "model", "") or "")
    caching = bool(getattr(agent, "_use_prompt_caching", False))
    requested = effective_cache_ttl(getattr(agent, "_cache_ttl", None), provider=provider, model=model,
                                    base_url=base_url, auto=getattr(agent, "_cache_ttl_auto", False)) if caching else None
    route_class = classify_route(provider=provider, base_url=base_url, api_mode=str(getattr(agent, "api_mode", "") or ""),
                                 model=model, has_markers=caching, retention=None)
    verdict = _RULES[route_class](_Ctx(route_class, requested, None, {}, 0, route_ttl_ceiling(provider, base_url)))
    seconds = max((TTL_SECONDS[t] for t in verdict.tiers), default=0)
    route = _display_route(agent)
    return CacheEvent(
        route=route, destination=route, route_class=route_class, requested_ttl=requested, sent_at=last_assistant_at,
        read_tokens=0, write_tokens=0, tier=verdict.tiers[-1] if verdict.tiers else None,
        confidence=ASSUMED if (seconds or verdict.confidence == ASSUMED) else UNKNOWN,
        reason=f"restored_from_transcript:{verdict.reason}",
        estimated_until=last_assistant_at + seconds if seconds else None,
        session_id=str(getattr(agent, "session_id", "") or ""), generation=generation,
    )


def restore_cache_clock(agent: Any) -> Optional[CacheEvent]:
    """Load the session's stored clock once per agent (resume, gateway re-creation). The saved
    generation is kept as saved: a compaction committed since then invalidates it. A failed read
    restores nothing and is retried on the next consumer."""
    session_id = getattr(agent, "session_id", None)
    reader = _stored_clock(_clock_store(agent))
    if not session_id or reader is None:
        agent._prompt_cache_clock_restored = True
        return None
    try:
        stored: Any = reader(session_id) or {}
    except _storage_errors() as exc:
        logger.debug("prompt-cache clock: restore failed for %s (%s); window unknown", session_id, exc)
        return None
    agent._prompt_cache_clock_restored = True
    event = event_from_json(stored.get("clock"))
    if event is not None:
        event = replace(event, session_id=event.session_id or str(session_id))
    elif isinstance(stored.get("last_assistant_at"), (int, float)):
        event = _fallback_event(agent, float(stored["last_assistant_at"]), stored.get("generation"))
    _set_event(agent, event)
    return event


# ── The answer every consumer reads ─────────────────────────────────────────


def _unknown(reason: str, event: Optional[CacheEvent] = None) -> CacheWindow:
    return CacheWindow(None, None, None, UNKNOWN, reason, event.sent_at if event else None)


def _window(event: CacheEvent) -> CacheWindow:
    # No estimated end with a guarantee: a local endpoint, warm until evicted, never cold on the clock.
    # An ASSUMED event with neither end is an opportunistic implicit cache (native Gemini): never warm
    # for keep-alives and never cold on a 30m clock, while compaction or a route switch invalidates it.
    if event.confidence == UNKNOWN or (
        event.confidence != ASSUMED and event.estimated_until is None and event.guaranteed_until is None
    ):
        return _unknown(event.reason, event)
    return CacheWindow(event.guaranteed_until, event.estimated_until, event.tier, event.confidence, event.reason,
                       event.sent_at, dict(event.coverage))


def cache_window(agent: Any) -> Optional[CacheWindow]:
    """The live route's cache window, or None when this session never touched a cache."""
    event = getattr(agent, "_prompt_cache_clock", None)
    if event is None and not getattr(agent, "_prompt_cache_clock_restored", False):
        event = restore_cache_clock(agent)
    if not isinstance(event, CacheEvent):
        # A restore that could not read the store: the session may have a window nobody can see.
        return None if getattr(agent, "_prompt_cache_clock_restored", False) else _unknown("storage_unavailable")
    reason = _agent_invalid_reason(agent, event, _agent_generation(agent))
    return _unknown(reason, event) if reason else _window(event)


def _saved_route_changed(event: CacheEvent, saved: tuple[Any, Any, Any]) -> bool:
    """Whether the session's persisted route (what ``session.mutate`` / ``/model`` wrote, and what
    a resume starts on) differs from the route the event was recorded on. Only persisted parts
    count: a row without a provider or base_url says nothing about them. A ``custom`` agent
    names the transport class while the row names the entry, so its endpoint is the base_url."""
    provider, base_url, model = _route_key(*saved)
    ev_provider, ev_url, ev_model = event.route
    return bool((model and model != ev_model) or (base_url and base_url != ev_url)
                or (provider and ev_provider != "custom" and provider != ev_provider))


def _stored_window(raw_clock: Any, *, session_id: str, generation: Optional[int],
                   saved_route: tuple[Any, Any, Any]) -> Optional[CacheWindow]:
    event = event_from_json(raw_clock)
    if event is None:
        return None
    reason = _invalid_reason(event, session_id=session_id, generation=generation, route=None)
    if reason is None and _saved_route_changed(event, saved_route):
        reason = "route_changed"
    return _unknown(reason, event) if reason else _window(event)


def stored_cache_window(raw_clock: Any, *, session_id: str, generation: Optional[int],
                        saved_route: tuple[Any, Any, Any] = (None, None, None)) -> Optional[dict[str, Any]]:
    """:func:`cache_window_payload` for a session with no live agent, from its saved column, checked
    against the session's persisted ``(provider, base_url, model)``."""
    window = _stored_window(raw_clock, session_id=session_id, generation=generation, saved_route=saved_route)
    return asdict(window) if window is not None else None


def cache_window_payload(agent: Any) -> Optional[dict[str, Any]]:
    """``cache_window`` as the JSON shape surfaces carry (``PromptCacheWindow`` contract)."""
    from agent.prompt_cache_lifecycle import prompt_cache_warming_disabled
    from agent.prompt_cache_routes import display_rule, rule_for

    window = cache_window(agent)
    if window is None:
        return None
    tier_s = TTL_SECONDS.get(window.tier or "") if window.confidence in (PROVEN, DECLARED) else None
    learned = display_rule(rule_for(getattr(agent, "provider", ""), getattr(agent, "base_url", ""),
                                    getattr(agent, "model", ""), bool(getattr(agent, "_use_prompt_caching", False)),
                                    tier_s=tier_s))
    from agent.prompt_cache_lifecycle.tier import tier_pending

    return {**asdict(window), "warming_off": prompt_cache_warming_disabled(agent), "learned": learned,
            "tier_pending": tier_pending(agent)}


def _field(window: Any, name: str) -> Any:
    return window.get(name) if isinstance(window, dict) else getattr(window, name, None)


def cache_certainly_warm(window: Any, *, now: Optional[float] = None) -> bool:
    """True only before the guaranteed end (a documented minimum or a proven tier)."""
    guaranteed = _field(window, "guaranteed_until") if window is not None else None
    return guaranteed is not None and (time.time() if now is None else now) < float(guaranteed)


def cache_certainly_cold(window: Any, *, now: Optional[float] = None) -> bool:
    """True only past the estimated end (Anthropic's exact tier, OpenAI's retention ceiling), never
    past only a minimum. An unknown window, or one with no estimated end (a local endpoint), is never
    certainly cold."""
    if window is None or _field(window, "confidence") == UNKNOWN:
        return False
    estimated = _field(window, "estimated_until")
    return estimated is not None and (time.time() if now is None else now) >= float(estimated)


# ── /context line (surface absorbed from #142387) ──────────────────────────

_UNKNOWN_LINES = {"session_rotated": "cache_unknown_moved", "compacted": "cache_unknown_moved",
                  "route_changed": "cache_unknown_moved", "codex_app_server": "cache_unknown_runtime",
                  "runtime_tier_unreported": "cache_unknown_runtime", "storage_unavailable": "cache_unknown_storage"}


def _duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {secs}s" if secs else f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m" if minutes else f"{hours}h"


def _clock(ts: Any) -> str:
    return time.strftime("%H:%M", time.localtime(float(ts)))


def render_prompt_cache_line(window: Optional[dict[str, Any]], *, now: Optional[float] = None) -> Optional[str]:
    """One ``/context`` line: warm until the guaranteed end, may still be warm until the estimated
    end, expired (only past the estimated end) and how long ago, or unknown."""
    from agent.i18n import t

    if not isinstance(window, dict):
        return None
    estimated = window.get("estimated_until")
    line = _cache_line(window, estimated, now)
    if window.get("tier_pending"):
        line = f"{line} {t('gateway.context.cache_tier_pending')}"
    if window.get("learned"):
        line = f"{line} {t('gateway.context.cache_learned', rule=window['learned'])}"
    return f"{line} {t('gateway.context.cache_warming_off')}" if window.get("warming_off") else line


def _cache_line(window: dict[str, Any], estimated: Any, now: Optional[float]) -> str:
    from agent.i18n import t

    if window.get("confidence") == UNKNOWN or (estimated is None and not cache_certainly_warm(window, now=now)):
        line = _UNKNOWN_LINES.get(str(window.get("reason") or ""), "cache_unknown_route")
        return t(f"gateway.context.{line}")
    now = time.time() if now is None else now
    facts = {"ttl": window.get("tier") or "", "confidence": t(f"gateway.context.cache_confidence.{window.get('confidence')}")}
    if cache_certainly_warm(window, now=now):
        guaranteed = float(window["guaranteed_until"])
        return t("gateway.context.cache_warm", until=_clock(guaranteed), remaining=_duration(guaranteed - now), **facts)
    if not cache_certainly_cold(window, now=now):  # estimated is set: a warm window returned above
        return t("gateway.context.cache_maybe_warm", until=_clock(estimated), remaining=_duration(float(estimated) - now),
                 **facts)
    return t("gateway.context.cache_expired", ago=_duration(now - float(estimated)), **facts)


def prompt_cache_is_cold(agent: Any, *, now: float | None = None) -> bool:
    """Whether the provider prompt cache has certainly expired, so a history rewrite breaks nothing.

    The prune's ONLY cold-cache reading (both call sites), from the shared cache clock: past the
    window's estimated end only. An unknown window (no cache touched yet, an unreadable store, a
    route switch, or a compaction or prune since the last response) or one that may still be warm
    answers False. The clock restores a resumed session's window from the store itself.

    Only a proven or declared window prunes. An assumed one includes the window the clock rebuilds for a
    pre-clock session from TODAY's TTL and route: a session cached for 1h (or on another route) then
    reads cold while still warm. The /context line keeps showing that estimate. A keep-alive still
    waiting for its reply has renewed the same prefix, so it answers False too.

    A route switch (``/model``, a fallback, any change of provider, endpoint or model since the last
    response) is cold too: the new route has never seen this prefix, so the first request there writes
    it whole and an offload before it breaks nothing."""
    from agent.prompt_cache_lifecycle.warmer import cache_touch_snapshot

    window, in_flight = cache_touch_snapshot(agent)  # a keep-alive awaiting its reply renewed the entry
    if window is not None and window.reason == "route_changed":
        return True
    return (in_flight is None and window is not None and window.confidence in (PROVEN, DECLARED)
            and cache_certainly_cold(window, now=now))


# The next request writes the whole prefix afresh: nothing it sends was cached on its route.
_REWRITTEN_REASONS = frozenset({"compacted", "route_changed", "session_rotated"})


def prompt_cache_warm_until(agent: Any) -> Optional[float]:
    """When the session's prompt cache goes cold (epoch seconds), for the live/cold indicator the status
    bars and ``/usage`` show: the window's estimated end, where ``/context`` says expired, pushed on by a
    keep-alive still awaiting its reply, or by a request out on Hermes' managed server
    (:func:`request_out_end`). ``0.0`` when the next request certainly rewrites the prefix
    (compaction, route switch, new session); None when no cache was touched or its lifetime is unknown
    (an unknown route, a local server with no expiry), so surfaces show nothing rather than guess."""
    from agent.prompt_cache_lifecycle.warmer import cache_touch_snapshot

    end = _warm_until(*cache_touch_snapshot(agent))
    return max(end, request_out_end(agent) or 0.0) if end else end


def stored_prompt_cache_warm_until(raw_clock: Any, *, session_id: str, generation: Optional[int],
                                   saved_route: tuple[Any, Any, Any] = (None, None, None)) -> Optional[float]:
    """:func:`prompt_cache_warm_until` for a session no agent holds yet (a resume after a restart), from
    its saved clock: a viewer reopening an old session sees live or cold before it sends anything."""
    return _warm_until(_stored_window(raw_clock, session_id=session_id, generation=generation,
                                      saved_route=saved_route), None)


def _warm_until(window: Optional[CacheWindow], in_flight: Optional[float]) -> Optional[float]:
    if window is None:
        return None
    if window.confidence == UNKNOWN:
        return 0.0 if window.reason in _REWRITTEN_REASONS else None
    if window.estimated_until is None:
        return None
    end = float(window.estimated_until)
    if in_flight is not None:
        end = max(end, in_flight + TTL_SECONDS.get(window.tier or "", 0))
    return end


def render_prompt_cache_state(warm_until: Any, *, now: Optional[float] = None) -> Optional[str]:
    """``/usage``'s one line: the cache is live (and for how long) or cold; None when unknown."""
    from agent.i18n import t

    if not isinstance(warm_until, (int, float)) or isinstance(warm_until, bool):
        return None
    remaining = float(warm_until) - (time.time() if now is None else now)
    if remaining <= 0:
        return t("gateway.usage.cache_cold")
    return t("gateway.usage.cache_live", remaining=_duration(remaining), until=_clock(warm_until))


def prompt_cache_time_left(warm_until: float, *, now: Optional[float] = None) -> str:
    """The status bars' remaining time beside ``● live``: whole minutes (``4m``, ``1h 5m``), ``<1m`` in the
    last minute, so a bar repaints once a minute. Same rule as ``promptCacheTimeLeft`` in ``apps/shared``."""
    remaining = int(float(warm_until) - (time.time() if now is None else now))
    if remaining < 60:
        return "<1m"
    hours, minutes = divmod(remaining // 60, 60)
    return f"{hours}h {minutes}m" if hours and minutes else f"{hours}h" if hours else f"{minutes}m"
