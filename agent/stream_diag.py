"""Stream diagnostics — per-attempt counters, exception chains, retry logging.

When a streaming request dies mid-response these helpers record WHY (which CF
edge / OpenRouter downstream served it, bytes+chunks before the drop, HTTP
status, underlying httpx error class) to ``agent.log`` in full and to the
user-facing status line compactly. ``run_agent`` keeps thin forwarders so
existing call sites and tests patching ``run_agent.<helper>`` keep working.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
import time
import weakref
from collections import OrderedDict
from contextvars import ContextVar
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Lowercased upstream headers captured per attempt for post-hoc analysis.
STREAM_DIAG_HEADERS = (
    "cf-ray", "cf-cache-status", "x-openrouter-provider", "x-openrouter-model", "x-openrouter-id",
    "x-request-id", "x-vercel-id", "via", "server", "x-forwarded-for",
)


def stream_diag_init() -> dict[str, Any]:
    """Fresh per-attempt diagnostic dict; mutated in place by the streaming functions and read by the retry block."""
    return {
        "started_at": time.time(), "first_chunk_at": None, "chunks": 0, "bytes": 0,
        "headers": {}, "http_status": None, "serving_provider": None,
        # True once a terminal finish_reason is seen on this attempt: tells a mid-flight
        # transport failure (False) from an error raised after completion (#102766).
        "finish_reason_seen": False,
    }


def stream_diag_capture_response(agent: Any, diag: dict[str, Any], http_response: Any) -> None:
    """Snapshot headers + HTTP status at stream open (so they survive a drop before the first chunk). Best-effort."""
    if http_response is None or not isinstance(diag, dict):
        return
    try:
        diag["http_status"] = getattr(http_response, "status_code", None)
    except Exception:
        pass
    try:
        headers = getattr(http_response, "headers", None) or {}
        captured: dict[str, str] = {}
        for name in STREAM_DIAG_HEADERS:
            try:
                if val := headers.get(name):
                    captured[name] = str(val)[:120]  # keep log lines bounded
            except Exception:
                continue
        diag["headers"] = captured
    except Exception:
        pass


# ── Request timing: one monotonic clock per attempt, shared by every streaming wire ─────────────
# chat_completions, anthropic_messages and codex_responses stamp the same hops; the ``API call #N``
# line and the per-turn trace read them back. A dict per attempt, no I/O, no lock. The send and
# headers hops are stamped on the attempt's own dict (``api_timed_open``), so a retired attempt's late
# return cannot write a newer one's; chunk/output stamps read ``agent._api_timing`` only from paths
# the wires already fence to the live attempt (accept_chunk / writer-current checks).
_API_HOPS = (("hdr", "headers"), ("ttfb", "first_chunk"), ("ttft", "first_delta"))


def _best_effort(default: Any = None):
    """Timing is diagnostics: a fault in it is logged at DEBUG and returns ``default``, never
    propagating into a stream, the usage accounting or the turn pipeline."""
    def wrap(fn):
        @functools.wraps(fn)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            except Exception:
                logger.debug("timing diagnostic %s failed", fn.__name__, exc_info=True)
                return default
        return guarded
    return wrap


@_best_effort()
def api_timing_start(agent: Any) -> dict:
    """The request is about to be sent: open a fresh attempt clock (returned, and current on the agent)."""
    timing = agent._api_timing = {"send": time.monotonic()}
    return timing


# The attempt clock each thread opened, per agent: a worker keeps reading after its attempt was retired
# (stale kill, then a retry opens a new clock), and its late output must not stamp the retry.
_attempt_owner = threading.local()


def _current_timing(agent: Any) -> Optional[dict]:
    """The agent's current attempt clock, or None when the calling thread opened an attempt for this
    agent that has since been replaced (a retired worker). Threads that opened none use the current."""
    timing = getattr(agent, "_api_timing", None)
    by_agent = getattr(_attempt_owner, "by_agent", None)
    try:
        owned = by_agent.get(agent) if by_agent is not None else None
    except TypeError:  # an agent that cannot be weakly referenced is never tracked
        owned = None
    if owned is not None and owned is not timing:
        return None
    return timing if isinstance(timing, dict) else {}


def api_timed_open(agent: Any, open_fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Send through ``open_fn`` on a fresh attempt clock owned by the calling thread. The SDK openers
    return once the headers arrived, so ``headers`` is stamped on THIS attempt's dict."""
    timing = api_timing_start(agent)
    if isinstance(timing, dict):
        # Weak keys: a finished agent's entry goes with it (pool workers live for the process).
        by_agent = _attempt_owner.__dict__.setdefault("by_agent", weakref.WeakKeyDictionary())
        with contextlib.suppress(TypeError):
            by_agent[agent] = timing
    opened = open_fn(*args, **kwargs)
    api_timing_mark(timing, "headers")
    return opened


@_best_effort()
def api_timing_mark(owner: Any, hop: str) -> None:
    """Stamp ``headers`` / ``first_chunk`` once per attempt (first stamp wins). ``owner`` is the
    attempt's own dict, or the agent (its current attempt)."""
    timing = owner if isinstance(owner, dict) else _current_timing(owner)
    if isinstance(timing, dict) and hop not in timing:
        timing[hop] = time.monotonic()


@_best_effort("")
def api_timing_field(agent: Any) -> str:
    """`` hdr=<s> ttfb=<s> ttft=<s> first=<kind>`` (seconds since the send) for the hops this attempt
    reached; ``first`` names what the first output was (text / reasoning / tool / delta)."""
    timing = getattr(agent, "_api_timing", None)
    if not isinstance(timing, dict) or "send" not in timing:
        return ""
    send = timing["send"]
    field = "".join(f" {name}={max(0.0, timing[hop] - send):.2f}s" for name, hop in _API_HOPS if hop in timing)
    return field + (f" first={timing['first_kind']}" if "first_kind" in timing else "")


# ── Per-turn hop trace: received → … → first delta, one INFO line per turn ──────────────────────
# Pipeline order of the hops a gateway turn can stamp; the line prints the ones it reached.
_TURN_HOPS = ("received", "admitted", "claimed", "inbound", "resolved", "session_loaded", "prepared", "worker_start",
              "agent_ready", "prompt_start", "prompt_built", "http_send", "headers", "first_chunk", "first_delta")
# The turn's trace rides the turn's context (copied into its executor thread); None outside a turn.
TURN_TRACE: ContextVar[Optional[TurnTrace]] = ContextVar("turn_trace", default=None)
_parked: OrderedDict[str, TurnTrace] = OrderedDict()  # admission id -> trace, until its turn claims it
_PARKED_MAX = 512


class TurnTrace:
    """Monotonic stamps for one turn's hops plus span notes (``*_ms``, ``rows``, ``agent``)."""

    __slots__ = ("logged", "marks", "notes", "owner", "session_id", "stages", "t0")

    def __init__(self, *, session_id: str = "", t0: Optional[float] = None) -> None:
        self.t0 = time.monotonic() if t0 is None else t0
        self.session_id, self.marks, self.notes, self.logged = session_id, {"received": self.t0}, {}, False
        self.owner: Any = None  # weakref to the agent whose conversation this turn is (bind_turn_trace)
        self.stages: Optional[TurnStages] = None  # the owning agent's stage tally (logging.turn_stages)

    def mark(self, hop: str, **notes: Any) -> TurnTrace:
        self.marks.setdefault(hop, time.monotonic())
        self.notes.update(notes)
        return self

    def span(self, name: str, started: float, **notes: Any) -> None:
        """Record ``<name>_ms`` = now - ``started`` (a ``time.monotonic()`` taken before the phase)."""
        self.notes[f"{name}_ms"] = round((time.monotonic() - started) * 1000)
        self.notes.update(notes)

    def line(self) -> str:
        hops = " ".join(f"{h}={round((self.marks[h] - self.t0) * 1000)}" for h in _TURN_HOPS if h in self.marks)
        if "prompt_start" in self.marks and "prompt_built" in self.marks:
            self.notes["prompt_build_ms"] = round((self.marks["prompt_built"] - self.marks["prompt_start"]) * 1000)
        notes = " ".join(f"{k}={v}" for k, v in self.notes.items())
        return f"session={self.session_id or '-'} {hops} (ms since received) {notes}".rstrip()


@_best_effort()
def turn_trace_begin(hop: str, *, session_id: str = "") -> None:
    """Stamp ``hop`` on the turn's trace, starting one now when the context has none, or only an
    earlier turn's (it already passed ``hop``): turns that skip the admission ledger get a line too."""
    trace = TURN_TRACE.get()
    if trace is None or hop in trace.marks:
        trace = TurnTrace(session_id=session_id)
        TURN_TRACE.set(trace)
    trace.mark(hop)


@contextlib.contextmanager
def claimed_turn_trace(admission_id: Any, session_id: str) -> Any:
    """Scope of one claimed admission: its parked trace (else one starting now) is installed for the
    whole row and restored on every exit (early returns, errors), never left in the drain task."""
    trace = _parked.pop(str(admission_id), None) or TurnTrace(session_id=session_id)
    token = TURN_TRACE.set(trace.mark("claimed"))
    try:
        yield trace
    finally:
        TURN_TRACE.reset(token)
        if trace.stages is not None:  # no channel send logged it (local/Desktop turn): delivery=unknown
            trace.stages.log_once()


@_best_effort()
def park_turn_trace(key: Any, trace: TurnTrace) -> None:
    """Hold an admitted input's trace until its turn claims it (bounded: an input never run is dropped)."""
    _parked[str(key)] = trace
    while len(_parked) > _PARKED_MAX:
        _parked.popitem(last=False)


@_best_effort()
def turn_trace_mark(hop: str, **notes: Any) -> None:
    if (trace := TURN_TRACE.get()) is not None:
        trace.mark(hop, **notes)


@_best_effort()
def turn_trace_span(name: str, started: float, **notes: Any) -> None:
    if (trace := TURN_TRACE.get()) is not None:
        trace.span(name, started, **notes)


@_best_effort()
def bind_turn_trace(agent: Any) -> Optional[TurnTrace]:
    """The turn's trace as ``agent`` may use it: the first agent to call the model in the turn owns it.
    Child conversations (``delegate_task`` subagents copy the turn's context) get None, so a child's
    first output can never log or rewrite the parent's line; their own API timing is unaffected."""
    trace = TURN_TRACE.get()
    if trace is None:
        return None
    if trace.owner is None:
        try:
            trace.owner = weakref.ref(agent)
        except TypeError:  # not weak-referenceable: the trace is turn-scoped anyway
            trace.owner = lambda: agent
    return trace if trace.owner() is agent else None


# Stop/finish reasons meaning "the model declined": Anthropic ``refusal``, OpenAI-style ``content_filter``,
# Bedrock ``content_filtered`` / ``guardrail_intervened``.
_REFUSAL_STOPS = frozenset({"refusal", "content_filter", "content_filtered", "guardrail_intervened"})


@_best_effort()
def note_refusal(agent: Any, *, stop_reason: Any = None, response: Any = None) -> None:
    """Record a refusal as the attempt's first output (kind ``refusal``) when a wire reports one by
    stop reason, or by a normalized ``response`` whose first choice finished ``content_filter``; text
    the refusal already streamed keeps its earlier stamp (first stamp wins)."""
    if stop_reason is None and response is not None:
        choices = getattr(response, "choices", None) or [None]
        stop_reason = getattr(choices[0], "finish_reason", None)
    if stop_reason in _REFUSAL_STOPS:
        note_first_output(agent, "refusal")


async def turn_trace_await(span: str, hop: str, awaitable: Any) -> Any:
    """Await ``awaitable`` as the ``span`` phase (``<span>_ms`` + ``rows`` when it returns a sized
    result), then stamp ``hop``. The result and any exception pass through untouched."""
    started = time.monotonic()
    result = await awaitable
    turn_trace_span(span, started, rows=len(result) if hasattr(result, "__len__") else "-")
    turn_trace_mark(hop)
    return result


@_best_effort()
def note_first_output(agent: Any, kind: str) -> None:
    """The attempt's first output a user can see: ``text`` after the think/context scrubbers delivered
    it, ``reasoning`` on a surface showing it, a ``tool`` call starting, Codex ``commentary``. Called
    from the agent's shared delivery seams (every wire), not the spinner callback: stamp the API clock
    and, once per turn, log the hop trace with this attempt's send/headers/first-chunk folded in.
    A wire with no API clock still gets its ``first_delta`` stamped on the trace. A retired attempt's
    late output (its worker still reading after a retry opened a new clock) stamps nothing."""
    timing = _current_timing(agent)
    if timing is None:
        return
    if timing and "first_delta" not in timing:
        timing["first_delta"], timing["first_kind"] = time.monotonic(), kind
        _stage_first_output(agent, timing)
    trace = getattr(agent, "_api_turn_trace", None)
    if trace is None or trace.logged:
        return
    trace.logged = True
    for hop, key in (("http_send", "send"), ("headers", "headers"), ("first_chunk", "first_chunk"),
                     ("first_delta", "first_delta")):
        if key in timing:
            trace.marks.setdefault(hop, timing[key])
    trace.mark("first_delta", first_output=timing.get("first_kind", kind))
    trace.session_id = str(getattr(agent, "session_id", "") or trace.session_id)
    logger.info("Turn timing: %s", trace.line())


# ── Turn stages: where one turn's wall time went (opt-in, ``logging.turn_stages``) ─────────────────
# Durations only (never prompt or reply text), written to the local agent.log. A stage nothing
# measured prints ``unknown``, never 0: a route that cannot report a model load has not loaded in 0 ms.
TURN_STAGES = ("model_load", "first_token", "tools", "delivery")


class TurnStages:
    """Summed milliseconds per stage of one turn. ``first_token`` is each model call's wait for its
    first visible output after any observed model load; ``tools`` sums tool run times."""

    __slots__ = ("logged", "ms", "session_id")

    def __init__(self, session_id: str = "") -> None:
        self.ms: dict[str, int] = {}
        self.session_id, self.logged = session_id, False

    def add(self, stage: str, seconds: float) -> None:
        self.ms[stage] = self.ms.get(stage, 0) + max(0, round(seconds * 1000))

    def line(self) -> str:
        parts = " ".join(f"{s}={self.ms[s]}ms" if s in self.ms else f"{s}=unknown" for s in TURN_STAGES)
        longest = max(self.ms, key=self.ms.__getitem__) if self.ms else "unknown"
        return f"session={self.session_id or '-'} {parts} longest={longest}"

    def log_once(self) -> None:
        if not self.logged:
            self.logged = True
            logger.info("Turn stages: %s", self.line())


def turn_stages_enabled() -> bool:
    try:
        from hermes_cli.config import read_raw_config

        return ((read_raw_config() or {}).get("logging") or {}).get("turn_stages") is True
    except Exception:  # an unreadable config leaves the opt-in diagnostic off
        logger.debug("logging.turn_stages unreadable; stage line off", exc_info=True)
        return False


@_best_effort()
def begin_turn_stages(agent: Any) -> None:
    """Turn start: a fresh tally on ``agent`` when the diagnostic is on (else None, nothing measured).
    A gateway turn's trace adopts the first agent's tally, so delivery lands on it and logs it."""
    stages = TurnStages(str(getattr(agent, "session_id", "") or "")) if turn_stages_enabled() else None
    agent._turn_stages = stages
    trace = TURN_TRACE.get()
    if stages is not None and trace is not None and trace.stages is None:
        trace.stages = stages


@_best_effort()
def note_turn_stage(agent: Any, stage: str, seconds: float) -> None:
    if (stages := getattr(agent, "_turn_stages", None)) is not None:
        stages.add(stage, seconds)


@_best_effort()
def note_model_loading(agent: Any) -> None:
    """The managed local engine reports this attempt's model as still loading (latest sighting wins)."""
    timing = _current_timing(agent)
    if timing and "first_delta" not in timing:
        timing["load_seen"] = time.monotonic()


def _stage_first_output(agent: Any, timing: dict) -> None:
    stages = getattr(agent, "_turn_stages", None)
    if stages is None or "send" not in timing:
        return
    wait = timing["first_delta"] - timing["send"]
    load = min(wait, timing["load_seen"] - timing["send"]) if "load_seen" in timing else None
    if load is not None:
        stages.add("model_load", load)
    stages.add("first_token", wait - (load or 0.0))


@_best_effort()
def finish_turn_stages(agent: Any) -> None:
    """Agent turn end: log the tally now unless a gateway turn's delivery will log it after the send."""
    stages = getattr(agent, "_turn_stages", None)
    trace = TURN_TRACE.get()
    if stages is not None and not (trace is not None and trace.stages is stages):
        stages.log_once()


@_best_effort()
def hand_off_turn_stages(event: Any) -> None:
    """A claimed turn whose reply is sent after its claim scope (a native waiter's adapter task, or
    ``deliver_settled``): the tally rides the reply's event with the turn marker, so the send's time
    lands on it and the line logs once that send (or the marker release, when nothing is sent) ends."""
    trace = TURN_TRACE.get()
    if trace is not None and trace.stages is not None and not trace.stages.logged:
        event._turn_stages, trace.stages = trace.stages, None


def take_turn_stages(event: Any) -> Optional[TurnStages]:
    """Remove and return the tally handed to ``event`` (None when it carries none)."""
    stages = getattr(event, "_turn_stages", None)
    if stages is not None:
        del event._turn_stages
    return stages


@_best_effort()
def flush_turn_stages(event: Any) -> None:
    """The reply's owner is done (marker released): log a tally no send logged (delivery=unknown)."""
    if (stages := take_turn_stages(event)) is not None:
        stages.log_once()


@_best_effort()
def note_turn_delivery(seconds: float, stages: Optional[TurnStages] = None) -> None:
    """Gateway final sent: fold its send time into the turn's tally (the one handed to the reply's
    event, else the turn's own trace's) and log it."""
    if stages is None and (trace := TURN_TRACE.get()) is not None:
        stages = trace.stages
    if stages is not None:
        stages.add("delivery", seconds)
        stages.log_once()


def flatten_exception_chain(error: BaseException) -> str:
    """Compact ``Outer(msg) <- Inner(msg) <- ...`` rendering, walking ``__cause__`` then ``__context__``
    (deduped, max 4 deep): the OpenAI SDK wraps httpx errors so only the wrapper class is visible at
    the catch site; the inner RemoteProtocolError/ConnectError/ReadError says WHY the stream died."""
    seen: list[BaseException] = []
    link: Optional[BaseException] = error
    while link is not None and len(seen) < 4 and link not in seen:
        seen.append(link)
        nxt = getattr(link, "__cause__", None) or getattr(link, "__context__", None)
        if nxt is None or nxt is link:
            break
        link = nxt

    def render(e: BaseException) -> str:
        msg = str(e).strip().replace("\n", " ")
        msg = msg[:140] + "…" if len(msg) > 140 else msg
        return f"{type(e).__name__}({msg})" if msg else type(e).__name__

    return " <- ".join(render(e) for e in seen) if seen else type(error).__name__


def _diag_fields(diag: Optional[dict[str, Any]]) -> tuple:
    """(http_status, bytes, chunks, elapsed, ttfb, serving_provider, finish_reason_seen, upstream)
    for the retry log line; ``-`` when unknown."""
    _bytes = _chunks = 0
    _elapsed = 0.0
    _ttfb = _headers_repr = _http_status = _serving_provider = "-"
    _finish_reason_seen = False
    if isinstance(diag, dict):
        try:
            _now = time.time()
            _bytes = int(diag.get("bytes") or 0)
            _chunks = int(diag.get("chunks") or 0)
            _started = float(diag.get("started_at") or _now)
            _elapsed = max(0.0, _now - _started)
            _first = diag.get("first_chunk_at")
            if _first is not None:
                _ttfb = f"{max(0.0, float(_first) - _started):.2f}s"
            headers = diag.get("headers") or {}
            if isinstance(headers, dict) and headers:
                _headers_repr = " ".join(f"{k}={v}" for k, v in headers.items())
            if diag.get("http_status") is not None:
                _http_status = str(diag.get("http_status"))
            if diag.get("serving_provider"):
                _serving_provider = str(diag["serving_provider"])
            _finish_reason_seen = bool(diag.get("finish_reason_seen"))
        except Exception:
            pass
    return _http_status, _bytes, _chunks, _elapsed, _ttfb, _serving_provider, _finish_reason_seen, _headers_repr


def log_stream_retry(
    agent: Any, *, kind: str, error: BaseException, attempt: int, max_attempts: int,
    mid_tool_call: bool, diag: Optional[dict[str, Any]] = None,
) -> None:
    """Structured WARNING to ``agent.log`` for a transient stream drop + retry, always logged regardless of
    UI verbosity. With *diag*, also records upstream headers, HTTP status, bytes/chunks, elapsed and TTFB on
    the dying attempt — enough to tell "one CF edge / downstream provider" from "random across runs".

    The ``serving_provider`` field names the downstream that actually served the attempt (relays re-roll it
    per request and report it only in the chunk body), so a drop can be attributed to a provider even when
    the response carried no ``x-openrouter-provider`` header."""
    try:
        try:
            _summary = agent._summarize_api_error(error)
        except Exception:
            _summary = str(error)
        if _summary and len(_summary) > 240:
            _summary = _summary[:240] + "…"
        try:
            _chain = flatten_exception_chain(error)
        except Exception:
            _chain = type(error).__name__

        logger.warning(
            "Stream %s on attempt %s/%s — retrying. subagent_id=%s depth=%s provider=%s base_url=%s "
            "error_type=%s error=%s chain=%s http_status=%s bytes=%d chunks=%d elapsed=%.2fs ttfb=%s "
            "serving_provider=%s finish_reason_seen=%s upstream=[%s]",
            kind, attempt, max_attempts,
            getattr(agent, "_subagent_id", None) or "-", getattr(agent, "_delegate_depth", 0),
            agent.provider or "-", agent.base_url or "-",
            type(error).__name__, _summary, _chain, *_diag_fields(diag),
            extra={"mid_tool_call": mid_tool_call},
        )
    except Exception:
        logger.debug("stream-retry log emit failed", exc_info=True)


def emit_stream_drop(
    agent: Any, *, error: BaseException, attempt: int, max_attempts: int,
    mid_tool_call: bool, diag: Optional[dict[str, Any]] = None,
) -> None:
    """One compact user-visible status line for a stream drop+retry, plus the full WARNING via log_stream_retry.
    ``after Xs`` distinguishes "couldn't connect" (0s) from "died mid-stream" (idle-kill / proxy timeout)."""
    kind = "drop mid tool-call" if mid_tool_call else "drop"
    log_stream_retry(
        agent, kind=kind, error=error, attempt=attempt, max_attempts=max_attempts, mid_tool_call=mid_tool_call, diag=diag
    )
    provider = agent.provider or "provider"
    _suffix = ""
    try:
        started = diag.get("started_at") if isinstance(diag, dict) else None
        if started is not None:
            _suffix = f" after {max(0.0, time.time() - float(started)):.1f}s"
    except Exception:
        pass
    try:
        agent._buffer_diagnostic_status(
            f"⚠️ {provider} stream {kind} ({type(error).__name__}){_suffix} "
            f"— attempt {attempt}/{max_attempts} dropped, reconnecting"
        )
        agent._touch_activity(f"stream retry {attempt}/{max_attempts} after {type(error).__name__}")
    except Exception:
        pass


# Above this size a refused/reset connect is as likely a body-size limit on the endpoint or a proxy
# in front of it as an outage, so the notice says so (#97548: an ~829 KB request failed twice
# before the stream opened while short chats went through).
LARGE_REQUEST_HINT_BYTES = 256 * 1024


def _failed_request(error: BaseException) -> Any:
    """The buffered ``httpx.Request`` carried by the exception chain (SDK wrapper or httpx error), else None."""
    link: Optional[BaseException] = error
    for _ in range(8):
        if link is None:
            return None
        try:
            request = getattr(link, "request", None)
        except RuntimeError:  # httpx raises when the error was built without a request
            request = None
        if request is not None:
            return request
        link = link.__cause__ or link.__context__
    return None


def _request_body_bytes(request: Any) -> Optional[int]:
    content = getattr(request, "content", None)
    if isinstance(content, str):
        return len(content.encode("utf-8"))
    if isinstance(content, (bytes, bytearray, memoryview)):
        return len(content)
    return None


def connect_exhausted_notice(error: BaseException, *, attempts: int, base_url: Any) -> str:
    """The one user-facing line for \"no stream event ever arrived and the connect retries are spent\":
    names the host, the attempt count and the serialized request size so a body-size limit is
    distinguishable from an outage without reading agent.log."""
    from urllib.parse import urlparse
    from agent.stream_max_lifetime import StreamLifetimeExceeded
    if isinstance(error, StreamLifetimeExceeded):  # the stream DID open; the opt-in cap cut every attempt
        return f"❌ {error} ({attempts} attempt{'s' if attempts != 1 else ''})"
    request = _failed_request(error)
    host = urlparse(str(getattr(request, "url", None) or base_url or "")).hostname or "the endpoint"
    size = _request_body_bytes(request)
    line = f"❌ Could not open a stream to {host} after {attempts} attempt{'s' if attempts != 1 else ''}"
    if size is None:
        return line + "; the endpoint looks unreachable — try again in a moment."
    line += f" (request {max(1, round(size / 1024))} KB)"
    if size >= LARGE_REQUEST_HINT_BYTES:
        return line + "; the endpoint or a proxy in front of it may reject requests this large."
    return line + "; the endpoint looks unreachable — try again in a moment."


def buffer_connect_exhausted_notice(agent: Any, error: BaseException, *, attempts: int, base_url: Any) -> None:
    """Buffer :func:`connect_exhausted_notice` once per turn: the outer retry/fallback loop re-enters the
    stream call several times, and every pass exhausting the same budget must not add another copy."""
    text = connect_exhausted_notice(error, attempts=attempts, base_url=base_url)
    if any(str(msg) == text for _kind, msg in getattr(agent, "_retry_status_buffer", None) or ()):
        return
    agent._buffer_diagnostic_status(text)


__all__ = [
    "STREAM_DIAG_HEADERS",
    "buffer_connect_exhausted_notice",
    "connect_exhausted_notice",
    "emit_stream_drop",
    "flatten_exception_chain",
    "log_stream_retry",
    "stream_diag_capture_response",
    "stream_diag_init",
]
