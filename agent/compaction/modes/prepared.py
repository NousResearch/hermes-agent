"""Prepared compaction (``compression.prepare_ahead``, default on).

When the provider-reported prompt size comes within ``PREPARE_BAND_RATIO`` of the compaction trigger, the turn loop
(before a tool batch runs, and at turn end) starts ONE background pass. It plans the window
``ContextCompressor.compress`` would plan and runs the existing summariser on copies of the compressor and of that
window's messages, so the live transcript, compressor and prompt cache are untouched.

**Splice.** At the next automatic threshold compaction the completed summary replaces ``messages[start:end]`` when it
still covers the same messages: same session and head boundary, same structure (roles, tool call and result ids), the
same durable ``message_uid`` where both sides carry one, and the same normalised user and assistant text (a row can be
edited under its uid). Tool result bodies and call arguments are not compared: the no-LLM prune and archive stubs
rewrite them in place. Every message after the candidate boundary stays verbatim, wherever a fresh plan would cut. A
summary no smaller than what it replaces never splices: the commit would refuse the grown transcript and strike the
anti-thrash breaker. On a miss compaction runs inline exactly as without the flag.

**Wait.** When only a running pass fits, compaction waits for it: its streamed progress and local prompt reading feed
the waiting compaction's hooks, so the host's idle watchdog and deadline extension see a live summary, and the wait ends
at the host's deadline (the compression aux timeout without one), on cancellation, or when the pass is discarded. A
superseded pass is cancelled: its stream is closed instead of being billed to completion for nothing.

**Server checkpoints.** On the ChatGPT Codex subscription the pass asks the server for its encrypted checkpoint instead
(``modes.native.checkpoint_ahead``): the chat's last request exactly as sent plus a ``compaction_trigger``, over HTTP
beside the chat's own WebSocket. It covers every row before the newest assistant row, which ``modes.native`` attaches it
to. A window's ``route`` (model, instructions and tools it was asked with) must match too, and tells the two kinds
apart. One such pass runs per approach to the trigger, whatever became of it, and the user's Stop cancels it.

**Lifetime.** The pass writes its result on the session row (``SAVED_SUMMARY_KEY`` in ``model_config``) before waking
waiters, so a crash loses only unfinished work. Eviction leaves a running pass for the next agent to join, while closing
the chat cancels it. Both leave finished work for a retry until the transcript commits or /new or /reset deletes it. A
chat that never returns costs one saved result and its message fingerprints, with no agent kept alive. A rewind that
keeps the agent has what is held checked the same way at the next pass hook. Focused manual, overflow-recovery and
memory-provider-context compactions always summarise fresh; the first one that needs provider context stops further passes for the agent. A failed pass
backs off further passes but never touches the live compressor's cooldown or failure state.

Only the standard library is imported at module level: a process that outlived ``hermes update`` can load this module
through an old path's shim beside older cached copies of its dependencies. For the same reason process-wide state (the
handoffs, pass slots and the classes ``isinstance`` checks name) is taken over from a pre-update copy, and the module functions
call only the ``PreparedCompaction`` members such a copy has.
"""
from __future__ import annotations

import copy
import hashlib
import logging
import sqlite3
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional, Protocol, assert_never, runtime_checkable

logger = logging.getLogger(__name__)

# Earlier paths of this module, newest first.
_PRIOR_PATHS = ("agent.compaction.prepared_compaction", "agent.prepared_compaction")


def _prior_owned(name: str, kind: type) -> Any:
    """``name`` from the first pre-update copy of this module that really owns it, else None (a shim that is still
    executing is in ``sys.modules`` too but owns nothing yet, so it is skipped)."""
    owned = (vars(sys.modules[old]).get(name) for old in _PRIOR_PATHS if sys.modules.get(old) is not None)
    return next((value for value in owned if isinstance(value, kind)), None)


# Start a pass once the real prompt count is within this fraction below ``threshold_tokens``.
PREPARE_BAND_RATIO = 0.12
# Minimum pause after a failed pass (the summariser's own cooldown applies when longer).
_FAILED_PASS_BACKOFF_SECONDS = 60.0
# Passes running across the process; a cancelled one frees its slot as it unwinds, normally within one chunk.
_slots: threading.BoundedSemaphore = _prior_owned("_slots", threading.BoundedSemaphore) or threading.BoundedSemaphore(2)
# How often a compaction waiting on a running pass re-checks cancellation and the deadline.
_WAIT_POLL_SECONDS = 0.5
# Attempt telemetry the summary call fills; a splice copies the pass's values onto the attempt.
_SUMMARY_CALL_TELEMETRY = (
    "aux_prompt_tokens", "aux_output_reservation", "aux_provider", "aux_model", "effective_aux_context", "fit_margin",
    "aux_call_duration_ms", "queue_wait_ms", "prompt_build_ms", "time_to_first_progress_ms", "summary_generation_ms",
    "summary_input_chars", "summary_input_sampled_chars", "summary_input_omitted_chars", "summary_input_record_count",
    "summary_input_sampled_record_count", "summary_input_elided_record_count", "fallback_used", "failure_class",
)

# The session row's ``model_config`` key a completed summary is saved under
# (``persistence.workers.vocabulary.PREPARED_SUMMARY_MODEL_CONFIG_KEY``, which releases before v1.0 lack; a test
# pins the two equal).
SAVED_SUMMARY_KEY = "_prepared_compaction_summary"
_SAVED_VERSION = 1

_Rows = list[dict[str, Any]]  # chat rows, or the Responses items they become
# Per message: (structure, durable uid or None, live text digest[, clean text digest]).
_Identity = tuple[str, Optional[str], str]
_PlannedIdentity = _Identity | tuple[str, Optional[str], str, str]
# Why a compaction stopped waiting on a running pass; the pass then records it as its cancel reason.
_WAIT_CANCEL_REASONS = frozenset({"wait_timeout", "host_cancelled"})


class _Miss(str):
    """A splice-miss reason: the log text, plus the closed code opt-in shared metrics count."""

    code: str
    waited: Optional[float] = None  # seconds the compaction waited for a running pass before this miss

    def __new__(cls, code: str, text: str) -> _Miss:
        miss = super().__new__(cls, text)
        miss.code = code
        return miss

    def after(self, waited: Optional[float]) -> _Miss:
        self.waited = waited
        return self

    def __getnewargs_ex__(self):  # copy/pickle rebuild via __new__, which needs the code
        return (self.code, str(self)), {}


def _record(event: str, **dims: Any) -> None:
    """Count one event in opt-in shared metrics (a no-op when off; never raises)."""
    from hermes_cli.observability.shared_metrics_prepared_compaction import record_prepared_compaction

    record_prepared_compaction(event, **dims)


@dataclass(frozen=True, slots=True)
class _Window:
    session_id: str
    compress_start: int
    compress_end: int
    identities: tuple[_PlannedIdentity, ...]  # one per message of ``messages[:compress_end]``
    # Digest of the model, instructions and tools a server checkpoint was asked with; None for a text summary.
    route: Optional[str] = field(default=None, kw_only=True)
    # Only a running auto-routed text pass depends on the main model. Finished text travels freely.
    follows: Optional[tuple[str, str]] = field(default=None, kw_only=True)
    waited: Optional[float] = field(default=None, compare=False, kw_only=True)  # seconds its compaction waited for it
    restored: bool = field(default=False, compare=False, kw_only=True)  # loaded from the session row


@dataclass(frozen=True, slots=True)
class PreparedSummary(_Window):
    summary: str  # prefixed handoff text, exactly as ``_generate_summary`` returns it
    body: str  # bare body the next compaction extends iteratively
    call_state: Any = field(default=None, compare=False)  # the pass's SummaryCallState (modes.summary_call_state)
    telemetry: dict[str, Any] = field(default_factory=dict, compare=False)  # _SUMMARY_CALL_TELEMETRY of the pass


@dataclass(frozen=True, slots=True)
class PreparedCheckpoint(_Window):
    """A server checkpoint of the rows before ``compress_end - 1``, the assistant row it will be attached to."""

    items: tuple[dict[str, Any], ...] = field(compare=False)


_Prepared = PreparedSummary | PreparedCheckpoint


@dataclass(frozen=True, slots=True)
class _Failed:
    """A pass that ended without anything to publish; ``retry_after`` is the summariser's own cooldown."""

    error: str
    failure_class: str = "exception"
    retry_after: float = 0.0


@dataclass(frozen=True, slots=True)
class _Cancelled:
    """Nothing can use the pass any more (the token holds the reason)."""


@dataclass(frozen=True, slots=True)
class _Crashed:
    """The pass raised (already logged)."""


_Outcome = _Prepared | _Failed | _Cancelled | _Crashed


class _PendingPass:
    """The one running pass allowed to publish: its planned window, completion and cancel events, and
    the progress and prompt-reading hooks of a compaction waiting on it."""

    def __init__(self, window: _Window) -> None:
        from agent.compaction.persistence.locks import CompressionClock

        self.owner: PreparedCompaction
        self.row: Any = None
        self.writing = False
        self.window = window
        self.clock = CompressionClock(time.monotonic)
        self.done = threading.Event()
        self.cancelled = threading.Event()  # nothing can use the pass any more: its summary stream is closed
        self.cancel_reason = "superseded"  # set by whoever cancels first; the pass records it
        self.on_progress: Optional[Callable[[], None]] = None
        self.on_reading: Optional[Callable[[float], None]] = None

    @property
    def running(self) -> bool:
        return not self.done.is_set() and not self.cancelled.is_set()

    def unregister(self) -> None:
        key = _key(self.row._persistence, self.window.session_id)
        if _sessions.get(key) is self:
            del _sessions[key]

    def cancel(self, reason: str) -> None:
        if not self.cancelled.is_set():
            self.cancel_reason = reason
        self.cancelled.set()

    def touch(self) -> None:
        if (hook := self.on_progress) is not None:
            hook()

    def read(self, seconds: float) -> None:
        if (hook := self.on_reading) is not None:
            hook(seconds)


def _tool_call_identity(call: Any) -> str:
    if isinstance(call, dict):
        fn = call.get("function") or {}
        return f"{call.get('id', '')}:{fn.get('name', '') if isinstance(fn, dict) else ''}"
    return f"{getattr(call, 'id', '')}:{getattr(getattr(call, 'function', None), 'name', '')}"


def _message_identity(msg: Any) -> _Identity:
    """Role, tool call ids/names and tool result ids; the ``message_uid`` of a persisted message; and a digest of
    its text, normalised the way a SessionDB round trip normalises it."""
    if not isinstance(msg, dict):
        return "?", None, ""
    from session_rules.turns import sanitize_context, flatten_message_text, message_uid_or_none

    role, uid = str(msg.get("role") or ""), message_uid_or_none(msg)
    if role == "tool":
        return f"tool\x1f{msg.get('tool_call_id') or ''}", uid, ""
    text = sanitize_context(flatten_message_text(msg.get("content"))).strip()
    digest = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=8).hexdigest()
    return "\x1f".join([role, *map(_tool_call_identity, msg.get("tool_calls") or [])]), uid, digest


def prefix_identities(messages: _Rows, end: int, agent: Any = None) -> tuple[_PlannedIdentity, ...]:
    """Only this turn's user row can have a second, clean spelling. Freeze both before the pass starts:
    a replay's api_content can still describe the old words after an edit."""
    identities: list[_PlannedIdentity] = [_message_identity(msg) for msg in messages[:end]]
    idx = getattr(agent, "_persist_user_message_idx", None)  # an agent built without ``__init__`` has none
    if isinstance(idx, int) and 0 <= idx < len(identities) and messages[idx].get("role") == "user":
        from agent.session_persistence import durable_user_row_content

        msg = messages[idx]
        clean, _ = durable_user_row_content(agent, msg, msg.get("content"), msg.get("api_content"))
        if clean != msg.get("content"):
            digest = _message_identity({**msg, "content": clean})[2]
            structure, uid, live = identities[idx][:3]
            if digest != live:
                identities[idx] = structure, uid, live, digest
    return tuple(identities)


def _preparing_engine(compressor: Any) -> Any:
    """*compressor* when it can prepare (``PreparedEngine``), else None."""
    from agent.compaction.protocols import PreparedEngine
    return compressor if isinstance(compressor, PreparedEngine) else None


def _prepared_state(compressor: Any) -> Any:
    """The ``prepared_compaction`` slot of an engine that can prepare, else None."""
    engine = _preparing_engine(compressor)
    return engine.prepared_compaction if engine is not None else None


def _agent_prepared(agent: Any) -> tuple[Any, Any]:
    """``(engine, prepared state)`` of *agent*. The release/save/forget hooks and ``hand_over`` are also handed
    ``None`` or the gateway agent cache's pending sentinel (no agent yet), which own no engine: ``(None, None)``."""
    from agent.compaction.host_defaults import context_engine_of

    compressor = context_engine_of(agent)
    return compressor, _prepared_state(compressor)


def _output_cap_inputs(agent: Any) -> tuple[Any, ...]:
    values = (agent.api_mode, agent.provider, agent.base_url, agent.model, agent.max_tokens, agent.reasoning_config,
              agent.request_overrides)
    return tuple(copy.deepcopy(value) if isinstance(value, dict) else value for value in values)


def note_output_reserve(agent: Any, reserve: int) -> None:
    """Remember the output cap a main-turn request carries. Most routes fill in their own when none is
    configured (Claude's is 64K-128K), so ``agent.max_tokens`` alone understates what the next one needs."""
    agent._noted_output_reserve = (_output_cap_inputs(agent), reserve)


def _next_output_reserve(agent: Any) -> Optional[int]:
    """The cap the next request will carry. None when that is unknown: no request has gone out with the
    current settings, or a one-shot cap is waiting for the next one."""
    if agent._ephemeral_max_output_tokens is not None:
        return None
    noted_for, reserve = agent._noted_output_reserve or (None, None)
    return reserve if noted_for == _output_cap_inputs(agent) else None


def _next_request_fits(agent: Any, messages: _Rows, request_tokens: Any, active_system_prompt: Optional[str]) -> bool:
    """The rebuilt request fits the model window with the output cap it will carry (False when either is unknown)."""
    from agent.turn_api_request import projected_request_fits

    if isinstance(request_tokens, bool) or not isinstance(request_tokens, int) or request_tokens < 0:
        return False
    reserve = _next_output_reserve(agent)
    return reserve is not None and projected_request_fits(
        agent, messages, active_system_prompt, request_tokens, reserve)


def _grants_wait(compressor: Any, request_tokens: int) -> bool:
    """The shared verdict owner's answer (``evaluate_compaction_decision``) on waiting (``prepare_bg``) for the
    pending pass of a request that fits."""
    from agent.compaction.decision import CompactionGuard, CompactionSnapshot, evaluate_compaction_decision
    from agent.context_engine import ContextEngine

    sized = isinstance(compressor, ContextEngine)
    return evaluate_compaction_decision(
        CompactionSnapshot(
            prompt_tokens=request_tokens, threshold_tokens=int(compressor.threshold_tokens or 0) if sized else 0,
            context_window=int(compressor.context_length or 0) if sized else 0, strategy="prepared",
            prepared_enabled=True, lock_held=False, turn_fits_window=True, has_pending_prepared=True,
            is_overflow=False, new_messages_since_last_compaction=0,
        ),
        CompactionGuard(),
    ).action == "prepare_bg"


def defer_for_running_prepared(
    agent: Any, messages: _Rows, request_tokens: Any, *, provider_overflow: bool = False,
    active_system_prompt: Optional[str] = None,
) -> bool:
    """Defer synchronous compression while a matching prepared pass is already running (never starts one) and the
    request fits the model window with the next output reserve. Arms ``_deferred_prepared_pass`` so
    ``build_request_payload`` re-validates the full wire request (``deferred_request_fits``) before any send."""
    if provider_overflow:
        return False
    compressor = agent.context_compressor
    prepared = _prepared_state(compressor)
    if not isinstance(prepared, PreparedCompaction) or _for_a_fork(prepared):
        return False
    if _survives_replacement(prepared):
        prepared.acquire_left(compressor)
    if not prepared.has_running_pass():
        return False
    session_id = compressor._session_id or agent.session_id
    if not isinstance(session_id, str) or not session_id or not _next_request_fits(
            agent, messages, request_tokens, active_system_prompt):
        return False
    pending = _matching_running_pass(compressor, prepared, messages, session_id, _checkpoint_route(agent))
    if pending is None or not _grants_wait(compressor, request_tokens):
        return False
    agent._deferred_prepared_pass = (session_id, pending)
    return True


def _checkpoint_route(agent: Any) -> Optional[str]:
    """What a checkpoint for *agent*'s next request must have been asked with; None where text summaries are."""
    from agent.compaction.modes.native import checkpoint_route, native_compaction_enabled

    return checkpoint_route(agent) if native_compaction_enabled(agent) else None


def _matching_running_pass(
    compressor: Any, prepared: PreparedCompaction, messages: _Rows, session_id: str, route: Optional[str],
) -> Optional[_PendingPass]:
    """The running pass whose window still splices into *messages*: at the tail cut compress() would take, or,
    with the chat's *route*, a checkpoint pass that fits it."""
    if route is not None:
        return prepared.matching_running_pass(messages, session_id, 0, route)
    # ``prepared`` came off this compressor, so it is a ``PreparedEngine``.
    working, _pruned, start, _end = compressor._plan_compaction_window(messages)
    pending = prepared.matching_running_pass(working, session_id, start)
    if pending is None:
        return None
    end = pending.window.compress_end
    return pending if compressor._user_leading_tail_cut(working, start, end) == end else None


def _deferred_pass(agent: Any) -> Optional[_PendingPass]:
    """The pass this session's preflight deferred compression for, else None."""
    match agent._deferred_prepared_pass:
        case (str() as sid, _PendingPass() as pending) if sid == agent.session_id:
            return pending
        case _:
            return None


def has_deferred_prepared_guard(agent: Any) -> bool:
    """True while the current iteration's retry cycle owes a full-wire fit check because preflight deferred
    compression for a running prepared pass, even once the pass finished mid-cycle. Cleared at the start of the next
    preflight decision."""
    if _deferred_pass(agent) is not None:
        return True
    agent._deferred_prepared_pass = None
    return False


def is_deferred_prepared_active(agent: Any) -> bool:
    """True only while this session's deferred prepared pass is still running; clears the marker once the pass
    completes or is cancelled, or the session changes."""
    pending = _deferred_pass(agent)
    prepared = _prepared_state(agent.context_compressor) if pending is not None else None
    if pending is not None and isinstance(prepared, PreparedCompaction) and prepared.is_pass_running(pending):
        return True
    agent._deferred_prepared_pass = None
    return False


def _changed_row(idx: int, planned: _PlannedIdentity, msg: Any) -> Optional[_Miss]:
    """Why message *idx* is no longer the one the window was planned on. A uid names the row, not its text, so the
    text is compared too; tool results carry no digest, so stubbing or pruning a result body stays a match."""
    (structure, uid), (now_structure, now_uid, now_digest) = planned[:2], _message_identity(msg)
    if now_structure != structure:
        return _Miss("shape_changed", f"message {idx} changed shape")
    if uid and now_uid and uid != now_uid:
        return _Miss("rewound", f"message {idx} is a different message (rewound or branched)")
    if now_digest not in planned[2:] and not _matches_stamped_replay(msg, planned):
        return _Miss("text_changed", f"message {idx} text changed since the summary was written")
    return None


def _mismatch(
    window: _Window, messages: _Rows, session_id: str, start: int, route: Optional[str] = None,
) -> Optional[_Miss]:
    """Why *window* cannot splice into ``messages`` with the head ending at ``start``, or None. The fresh tail
    cut is not consulted: the candidate's boundary is where the tail starts (one summary, never redone)."""
    if window.session_id != session_id:
        return _Miss("other_session", "another session")
    if window.route != route:
        return _Miss("superseded", "asked for another model, instructions, tools or kind of compaction")
    if window.compress_start != start:
        return _Miss("head_moved", f"head moved ({window.compress_start} -> {start})")
    if window.compress_end > len(messages):
        return _Miss("transcript_shorter", "transcript shorter than the prepared window")
    if len(window.identities) != window.compress_end:
        return _Miss("shape_changed", "prepared window does not identify every message it covers")
    changed = (_changed_row(idx, *row) for idx, row in enumerate(zip(window.identities, messages)))
    return next((miss for miss in changed if miss is not None), None)


def _matches_stamped_replay(msg: dict[str, Any], identity: _PlannedIdentity) -> bool:
    """Gateway replay can render the row's timestamp in front of the clean text. Remove only that exact stamp."""
    content = msg.get("content")
    if len(identity) != 4 or not isinstance(content, str) or not msg.get("timestamp"):
        return False
    from gateway.message_timestamps import format_message_timestamp
    from hermes_time import get_timezone

    stamp = format_message_timestamp(msg["timestamp"], tz=get_timezone())
    clean = content.removeprefix(f"{stamp} ") if stamp else content
    return clean != content and _message_identity({**msg, "content": clean})[2] == identity[3]


def _origin(entry: Optional[_Prepared]) -> Optional[str]:
    """The ``origin`` a compaction-side event of *entry* records: ``restored`` for a summary read from the row."""
    return "restored" if entry is not None and entry.restored else None


def _record_used(taken: _Prepared) -> None:
    fallback = isinstance(taken, PreparedSummary) and taken.telemetry.get("fallback_used")
    _record("used", reason="aux_fallback_main" if fallback else None, wait_seconds=taken.waited, origin=_origin(taken))


def _saved_row(entry: _Prepared) -> dict[str, Any]:
    """*entry* as the JSON object saved on the session row. The pass's per-call summary state (the summary model it
    fell back to, its aux failure) belongs to the preparing agent and is not saved: the next agent resolves its own."""
    row = {
        "version": _SAVED_VERSION, "session_id": entry.session_id, "compress_start": entry.compress_start,
        "compress_end": entry.compress_end, "identities": [list(identity) for identity in entry.identities],
    }
    match entry:
        case PreparedCheckpoint():  # a release without checkpoints finds no summary and drops the row
            return {**row, "route": entry.route, "checkpoint": list(entry.items)}
        case PreparedSummary():
            return {**row, "summary": entry.summary, "body": entry.body, "telemetry": entry.telemetry}
        case _:
            assert_never(entry)


def _read_identity(item: Any) -> _PlannedIdentity:
    structure, uid, digest, *extra = item
    live = str(structure), None if uid is None else str(uid), str(digest)
    if not extra:
        return live
    clean, = extra  # unknown shapes invalidate the whole window, as on older readers
    return (*live, str(clean))


def _from_saved_row(row: Any) -> Optional[_Prepared]:
    """The summary a saved row holds, or None for a row this version cannot read."""
    try:
        identities = tuple(_read_identity(item) for item in row["identities"])
        start, end = int(row["compress_start"]), int(row["compress_end"])
        # Every message of the window needs its identity: a short list would vouch only for the messages it covers.
        if row["version"] != _SAVED_VERSION or not 0 <= start < end or len(identities) != end:
            return None
        window = (str(row["session_id"]), start, end, identities)
        if "checkpoint" in row:
            items = tuple(dict(item) for item in row["checkpoint"])
            return PreparedCheckpoint(*window, items=items, route=str(row["route"]), restored=True)
        return PreparedSummary(
            *window, str(row["summary"]), str(row["body"]), telemetry=dict(row.get("telemetry") or {}), restored=True)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _load_saved(row: Any, session_id: str) -> _Prepared | _Miss:
    entry = _from_saved_row(row)
    if entry is None:
        return _Miss("shape_changed", "saved summary unreadable")
    if entry.session_id != session_id:
        return _Miss("other_session", "saved for another session")  # a rotation copied the parent's row
    return entry


def _no_shrink(
    entry: PreparedSummary, messages: _Rows, start: int,
    canonical: Optional[_Rows] = None,
) -> Optional[_Miss]:
    """Why *entry* must not splice although its messages match: its summary is no smaller than the window it
    replaces (the window was planned when it was smaller). The window is measured on *canonical* (the unpruned rows)
    when it is index-aligned with *messages*: the commit guard compares against the unpruned transcript, so sizing the
    pruned plan's stubs would refuse a summary the commit accepts."""
    from agent.model_metadata import estimate_messages_tokens_rough

    baseline = canonical if canonical is not None and len(canonical) == len(messages) else messages
    summary = estimate_messages_tokens_rough([{"role": "user", "content": entry.summary}])
    if summary < estimate_messages_tokens_rough(baseline[start:entry.compress_end]):
        return None
    return _Miss("would_grow", "prepared summary is not smaller than the messages it replaces")


def _worker_copy(compressor: Any) -> Any:
    """A compressor copy whose writes stay off the live one: no durable row, private attempt
    telemetry, no host cancel consult (those belong to a foreground attempt), and the per-call
    fallback fields cleared as a compaction attempt clears them."""
    worker = copy.copy(compressor)
    worker._session_db = worker._persistence = None
    worker._compression_cancelled_check = None
    worker._last_aux_model_failure_error = worker._last_aux_model_failure_model = None
    worker._begin_compression_telemetry(current_tokens=None)
    return worker


_LOCAL_SINGLE_GPU_PROVIDERS = frozenset({"ollama", "ollama-launch", "lmstudio", "lm-studio", "lm_studio"})
_LOCAL_SINGLE_GPU_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_LOCAL_SINGLE_GPU_PORTS = frozenset({11434, 1234, 8080, 9931, 18434})


@runtime_checkable
class _RouteHost(Protocol):
    provider: Any
    requested_provider: Any
    base_url: Any


def _endpoint_is_local_single_gpu(provider: str, base_url: str = "", requested_provider: str = "") -> bool:
    """True when ``(provider, requested_provider, base_url)`` targets a local single-GPU backend. A hosted URL wins
    over a local-sounding provider name (``ollama`` pointed at ollama.com)."""
    from agent.model_metadata import is_local_endpoint
    from hermes_cli.local_runtime.capabilities import is_managed_provider
    from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

    p = (provider or "").strip().lower()
    rp = (requested_provider or "").strip().lower()
    url = (base_url or "").strip()
    if url and not is_local_endpoint(url):
        return False
    local_aliases = _LOCAL_SINGLE_GPU_PROVIDERS | LLAMACPP_ALIASES
    if p in local_aliases or rp in local_aliases or is_managed_provider(p, url):
        return True
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(url)
        host, port = (parsed.hostname or "").lower(), parsed.port
    except ValueError:
        return False
    return port == 11434 or (host in _LOCAL_SINGLE_GPU_HOSTS and port in _LOCAL_SINGLE_GPU_PORTS)


def _summary_shares_local_gpu(agent: Any) -> bool:
    """True when the chat AND its summaries run on a local single-GPU backend, so a background summary would hold up
    the reply. Either one elsewhere leaves nothing to compete for."""
    if not isinstance(agent, _RouteHost):
        return False
    if not _endpoint_is_local_single_gpu(agent.provider, agent.base_url, agent.requested_provider):
        return False
    from agent.auxiliary_client import _resolve_task_provider_model
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    provider, _model, base_url, _key, _mode = _resolve_task_provider_model("compression")
    if not base_url:
        if provider in ("auto", "main", "custom"):
            return True  # no endpoint of its own: summaries follow the chat
        base_url = (_get_named_custom_provider(provider, resolve_credentials=False) or {}).get("base_url")
    return _endpoint_is_local_single_gpu(provider, base_url or "")


def _blocked_for_platform(agent: Any, origin: str) -> bool:
    """A turn-end pass in a session that ends with its turn (a cron run, a delegated child, a one-shot) is never
    used."""
    if origin != "turn-end":
        return False
    if agent.platform in ("cron", "subagent") or agent._delegate_depth > 0:
        return True
    from agent.oneshot_footprint import agent_is_oneshot

    return agent_is_oneshot(agent)  # ``chat -q``: the agent is released right after the reply


def _engine_paused(compressor: Any) -> bool:
    """No real usage since the last compaction, the summary model is benched, or a rapid-refill pause is active."""
    engine = _preparing_engine(compressor)
    return bool(
        compressor.awaiting_real_usage_after_compression or compressor._fallback_compression_streak >= 2
        or (engine is not None and engine._refill_watch.tripped))


# Protect only in-memory transitions. A pass stays discoverable throughout its store write.
_handoffs: threading.Condition = _prior_owned("_handoffs", threading.Condition) or threading.Condition()
_sessions = _prior_owned("_sessions", dict)
if _sessions is None:
    _sessions = {}


def _survives_replacement(state: Any) -> bool:
    """False for the state of an agent built before ``hermes update`` brought the session registry."""
    return hasattr(state, "acquire_left")


def _for_a_fork(state: Any) -> bool:
    """A background review shares the chat's session id, but what it prepares is not the chat's."""
    agent = state._host() if _survives_replacement(state) and state._host else None
    return agent is not None and agent._persist_disabled


def _key(store: Any, sid: str):
    return (store.scope.hermes_home_key, sid) if sid and store is not None else None


def _write(row: Any, value: Optional[_Prepared]) -> bool:
    return row is not None and row._durable_write("patch_session_model_config", "prepared summary",
                              {SAVED_SUMMARY_KEY: _saved_row(value) if value else None})


def cancel_running(home: str, sid: Optional[str] = None) -> None:
    """A deleted session or removed profile: cancel even after cache eviction, without writing."""
    with _handoffs:
        for (profile, session), token in _sessions.items():
            if profile == home and (sid is None or session == sid):
                token.cancel("user_reset")


def shutdown_handoffs() -> int:
    with _handoffs:
        for token in _sessions.values():
            token.cancel("chat_closed")
        return sum(token.writing for token in _sessions.values())


def _followed_model(compressor: Any) -> Optional[tuple[str, str]]:
    """The main model a text pass runs on, when no summary model of its own is pinned."""
    from agent.auxiliary_task_config import _get_auxiliary_task_config

    config = _get_auxiliary_task_config("compression")
    model = compressor.summary_model or config.get("model")
    pinned = any(str(v or "").strip().lower() not in ("", "auto") for v in (config.get("provider"), model))
    pinned = pinned or bool(str(config.get("base_url") or "").strip())
    return None if pinned and not compressor._summary_model_fallen_back else (compressor.provider, compressor.model)


def _for_new_owner(entry: _Prepared) -> _Prepared:
    """*entry* for the agent that took its pass over: it keeps its own summary model, but still says that one failed."""
    if not isinstance(entry, PreparedSummary) or not entry.call_state:
        return entry
    state = {name: value for name, value in entry.call_state.items() if name != "summary_model"}
    return replace(entry, call_state=state)


class PreparedCompaction:
    """Prepared-summary state owned by one ``ContextCompressor``. At most one of ``_entry`` and ``_pending`` is held."""

    def __init__(self, agent: Any = None) -> None:
        self._host = weakref.ref(agent) if agent is not None else None
        self._row: Any = None
        self._ended = False
        self._lock = _handoffs
        self._entry: Optional[_Prepared] = None
        self._saved = False
        self._pending: Optional[_PendingPass] = None  # the one pass allowed to publish
        self._retry_after = 0.0  # monotonic; set by a failed pass
        # Set by the first compaction that needed memory-provider context; such compactions summarise fresh.
        self._needs_provider_context = False
        self._band_tokens = 0
        self._busy_window: Optional[tuple[str, int, int]] = None  # last window the slot cap refused (counted once)
        self._taken: Optional[_Prepared] = None  # retained through retries until commit
        # A pre-commit cancel restores compressor telemetry before the attempt record is emitted.
        self.spliced_attempt_id: Optional[str] = None
        self._boundaries = 0  # discard() calls that dropped something; a wait that spans one was discarded
        # The held candidate is not yet checked against the live transcript: it was restored from the
        # session row, or held across a rewind on this agent (revalidate()).
        self._unchecked = False
        # The chat's last request and the rows it carried, from its send to the next pass hook.
        self._sent: Optional[tuple[dict[str, Any], int]] = None
        # A checkpoint pass was started since the prompt last read below the band: no other one is paid for.
        self._checkpoint_spent = False

    def _held(self) -> Optional[_Window]:
        """The window of what is held: a completed candidate or the running pass."""
        with self._lock:
            return self._entry or (self._pending.window if self._pending is not None else None)

    def discard(self, reason: str, code: str = "session_boundary") -> None:
        """Drop the candidate and cancel a running pass (it can no longer publish); ``code`` is the closed
        reason opt-in shared metrics count."""
        self._sent = None
        with self._lock:
            entry, pending, self._entry, self._pending = self._entry, self._pending, None, None
            taken, self._taken = self._taken, None
            if pending is not None:
                pending.cancel(code)  # under the lock: the pass reads its cancel reason after it
            if entry is not None or pending is not None:
                self._boundaries += 1
        if entry is not None and code not in {"agent_released", "chat_closed", "user_reset"}:
            _write(self._row, None)
        if taken and not self._saved and code in {"agent_released", "chat_closed"}:
            # A detached compressor without a store has no later commit callback or retry.
            if self.spliced_attempt_id is not None:
                _record_used(taken)
            else:
                _record("discarded", reason="compaction_aborted", wait_seconds=taken.waited, origin=_origin(taken))
        elif pending is not None or (entry is not None and code not in {"agent_released", "chat_closed"}):
            _record("discarded", reason=code, origin=_origin(entry))
        dropped = entry or (pending.window if pending is not None else None)
        if dropped is not None:
            logger.info(
                "prepared compaction: dropped session=%s window=%d-%d reason=%s%s", dropped.session_id,
                dropped.compress_start, dropped.compress_end, reason, "" if entry is not None else " (pass running)",
            )

    def reset(self, compressor: Any) -> None:
        self._band_tokens = 0
        self.discard("user reset", "user_reset")
        # CLI /resume and /branch point the agent at the destination before resetting the old engine.
        agent = self._host() if self._host else None
        if self._host and (agent is None or agent.session_id != compressor._session_id):
            return
        if compressor._persistence is not None:
            forget_saved(compressor._persistence, compressor._session_id)
        else:
            _write(compressor, None)

    # What a compressor loaded before an update still calls: at the end of its chat, and on its reset.
    def save(self, _compressor: Any, reason: str, code: str) -> None:
        self.discard(reason, code)

    def forget(self, compressor: Any) -> None:
        self.reset(compressor)

    def consumed(self) -> None:
        """Only the committed boundary consumes a splice. A failed attempt can take it again."""
        with self._lock:
            self._band_tokens = 0
            entry, self._entry = self._entry, None
            taken, self._taken = self._taken, None
        if taken is not None:
            _record_used(taken)
        if entry is not None and self._row is not None:
            _write(self._row, None)

    def acquire_left(self, compressor: Any) -> None:
        """Transfer a running pass, including the thread's publication destination."""
        if _for_a_fork(self):
            return
        sid = compressor._session_id
        with self._lock:
            token = self._pending or _sessions.get(_key(compressor._persistence, sid))
            if token is None or token.cancelled.is_set() or self._entry is not None:
                return
            held = token is self._pending
            # Detached /compress can spell the resident's model differently. Trust its direct handover.
            follows = None if held and self._host is None else token.window.follows
            if not token.writing and follows and follows != (compressor.provider, compressor.model):
                token.cancel("superseded")
                token.owner._pending = None
                return
            if held:
                return
            old = token.owner
            old._pending, self._pending, token.owner = None, token, self
            self._checkpoint_spent, self._unchecked = old._checkpoint_spent, True
        logger.info("prepared compaction: taken over session=%s", sid)

    def restore(self, compressor: Any, *, store: Any = None) -> None:
        """Read without consuming. Never cache an empty lookup across a publication."""
        if _for_a_fork(self):
            return
        if store is not None:  # detached /compress must not bind its summariser to the store
            self._row = copy.copy(compressor)
            self._row._session_db = self._row._persistence = store
        elif compressor._session_db is not None or self._row is None:
            self._row = compressor
        session_id = compressor._session_id
        self.acquire_left(self._row)
        with self._lock:
            if (not session_id or self._entry is not None or self._pending is not None
                    or _key(self._row._persistence, session_id) in _sessions):
                return
        _, row = self._row._durable_read(
            "get_session_model_config_value", "prepared summary", None, None, SAVED_SUMMARY_KEY,
        )
        if row is None:
            return
        saved = _load_saved(row, session_id)
        with self._lock:
            if not isinstance(saved, _Miss):
                if self._entry is None and self._pending is None:
                    self._entry, self._unchecked, self._saved = saved, True, True
                else:
                    saved = _Miss("superseded", "a newer summary is held")
        if isinstance(saved, _Miss):
            _write(self._row, None)
            _record("discarded", reason=saved.code, origin="restored")
            logger.info("prepared compaction: saved summary dropped session=%s reason=%s", session_id, saved)
            return
        logger.info("prepared compaction: restored session=%s window=%d-%d", session_id, saved.compress_start,
                    saved.compress_end)

    def revalidate(self) -> None:
        """The live transcript was cut back on this agent (/undo, /retry, /rewind): check the held candidate
        against it at the next ``maybe_prepare``, as a restored one is. Plans nothing until then."""
        self._unchecked = True

    def _check_held(self, compressor: Any, messages: _Rows) -> None:
        """Drop what is held when the live transcript no longer matches the window it covers (rewound, branched,
        edited), so a new pass can be prepared instead of the next compaction refusing it."""
        self._unchecked = False
        window = self._held()
        if window is None:
            return
        working, start = messages, 0
        if window.route is None:
            working, _, start, _ = compressor._plan_compaction_window(messages)
        miss = _mismatch(window, working, compressor._session_id, start, window.route)
        if miss is not None:
            # Only this thread starts passes, so what is held now is this window (a pass may have published it).
            self.discard(f"splice miss ({miss})", miss.code)

    def stop_for_provider_context(self) -> None:
        """A memory provider supplied summary context: stop preparing summaries that would be discarded."""
        if not self._needs_provider_context:
            self._needs_provider_context = True
            logger.info("prepared compaction: off for this agent (memory provider supplies compaction context)")
            _record("auto_disabled", reason="provider_context")

    def _running(self) -> Optional[_PendingPass]:
        """The running pass a compaction could wait for, while no completed summary is ready to splice."""
        with self._lock:
            entry, pending = self._entry, self._pending
        usable = not self._needs_provider_context and entry is None and pending is not None and pending.running
        return pending if usable else None

    def has_running_pass(self) -> bool:
        """Fast read-only check before planning a window."""
        return self._running() is not None

    def matching_running_pass(
        self, messages: _Rows, session_id: str, start: int, route: Optional[str] = None,
    ) -> Optional[_PendingPass]:
        """Read-only peek: the running pass when it matches *messages* at planned *start*."""
        pending = self._running() if session_id else None
        if pending is None or _mismatch(pending.window, messages, session_id, start, route) is not None:
            return None
        return pending

    def is_pass_running(self, pending: _PendingPass) -> bool:
        """True only while *pending* is still the active, uncompleted, uncancelled pass."""
        with self._lock:
            return self._pending is pending and pending.running

    def has_saved_result(self) -> bool:
        with self._lock:
            return self._entry is not None and self._saved

    def compaction_window(self, session_id: str, tokens: int) -> Optional[_Window]:
        held = self._held()
        if held is None and self._band_tokens and tokens:
            logger.info("prepared compaction: nothing prepared session=%s prompt=%d->%d jump=%d",
                        session_id, self._band_tokens, tokens, tokens - self._band_tokens)
            self._band_tokens = 0
        return held

    def take_checkpoint(
        self, messages: _Rows, session_id: str, route: str, tokens: int = 0,
    ) -> Optional[PreparedCheckpoint]:
        """``take`` for a compaction by server checkpoint. A held text summary (the chat ran on another model)
        is left alone, as the inline checkpoint request leaves it."""
        held = self.compaction_window(session_id, tokens)
        if held is None or held.route is None:
            return None
        taken = self._take(messages, session_id, 0, eligible=True, route=route)
        return taken if isinstance(taken, PreparedCheckpoint) else None

    def checkpoint_attached(self, taken: PreparedCheckpoint, attempt_id: Optional[str]) -> None:
        with self._lock:
            if self._taken is taken:
                self.spliced_attempt_id = attempt_id

    def stop_checkpoint_pass(self) -> None:
        """The user pressed Stop: close a running checkpoint request (its thread then clears it)."""
        self._sent = None
        with self._lock:
            if self._pending is not None and self._pending.window.route is not None:
                self._pending.cancel("host_cancelled")

    def take(
        self, messages: _Rows, session_id: str, start: int, *, eligible: bool,
        canonical: Optional[_Rows] = None,
    ) -> Optional[PreparedSummary]:
        """The text summary ``compress()`` splices, under the rules of ``_take``; a held checkpoint is dropped.
        *canonical* is the unpruned transcript, index-aligned with *messages*, that sizes the would-grow check."""
        taken = self._take(messages, session_id, start, eligible=eligible, route=None, canonical=canonical)
        return taken if isinstance(taken, PreparedSummary) else None

    def _take(
        self, messages: _Rows, session_id: str, start: int, *, eligible: bool, route: Optional[str],
        canonical: Optional[_Rows] = None,
    ) -> Optional[_Prepared]:
        """The completed candidate when it still covers the same messages after ``compress()``'s head, else
        what a running pass whose window does publishes while this compaction waits for it, else None. A hit stays
        available until commit."""
        with self._lock:
            entry, pending, boundaries = self._entry, self._pending, self._boundaries
        found: _Prepared | _Miss = _Miss(
            "provider_context" if self._needs_provider_context else "fresh_required", "fresh summary required")
        decided = retained = False
        try:
            if eligible:
                found = self._resolve(
                    entry, pending, boundaries, lambda window: _mismatch(window, messages, session_id, start, route))
            if isinstance(found, PreparedSummary):
                grown = _no_shrink(found, messages, start, canonical)
                found = grown.after(found.waited) if grown is not None else found
            decided = True
        finally:
            retained = self._supersede(pending, found if decided else None)
        if isinstance(found, _Miss):
            if entry is not None or pending is not None:
                logger.info("prepared compaction: splice miss session=%s reason=%s", session_id, found)
                # The discard() that woke the wait counted it; a retained one is not lost yet.
                if not retained and found.code != "discarded_while_waiting":
                    _record("discarded", reason=found.code, wait_seconds=found.waited,
                            origin=_origin(entry) if found.waited is None else None)
            return None
        logger.info("prepared compaction: splice hit session=%s window=%d-%d", session_id, found.compress_start,
                    found.compress_end)
        with self._lock:
            self._taken, self.spliced_attempt_id = found, None
        return found

    def _supersede(self, pending: Optional[_PendingPass], found: _Prepared | _Miss | None) -> bool:
        """This compaction decided (None: it was interrupted): a running *pending* is not paid for any more, and a
        candidate that no longer fits is dropped, saved copy included. True when one stays held for a retry."""
        code = found.code if isinstance(found, _Miss) else None
        with self._lock:
            if pending is not None and self._pending is pending:
                self._pending = None
                pending.cancel(code if code in _WAIT_CANCEL_REASONS else "superseded")
            drop = code is not None and code not in _WAIT_CANCEL_REASONS and self._entry is not None
            if drop:
                self._entry = self._taken = None
            retained = self._entry is not None
        if drop:
            _write(self._row, None)
        return retained

    def _resolve(
        self, entry: Optional[_Prepared], pending: Optional[_PendingPass], boundaries: int,
        miss_of: Callable[[_Window], Optional[_Miss]],
    ) -> _Prepared | _Miss:
        """The candidate that fits, else the outcome of waiting for a running pass that does, else why neither."""
        stale = miss_of(entry) if entry is not None else None
        if entry is not None and stale is None:
            return entry
        unfit = miss_of(pending.window) if pending is not None else None
        if pending is not None and unfit is None:
            return self._wait_for(pending, boundaries)
        if stale is not None:
            return stale
        if pending is not None:
            return _Miss("running_not_fit", f"running pass does not fit ({unfit})")
        return _Miss("none", "no candidate")

    def _wait_for(self, pending: _PendingPass, boundaries: int) -> _Prepared | _Miss:
        started = time.monotonic()
        with pending.clock.share_with_waiter():
            found = self._await(pending)
        waited = time.monotonic() - started
        if not isinstance(found, _Miss):
            return replace(found, waited=waited)
        if self._boundaries != boundaries:
            # The pass published, then a boundary dropped it before this wait read it: a discard,
            # already counted by the boundary, not a failed pass.
            found = _Miss("discarded_while_waiting", "running pass discarded")
        return found.after(waited)

    def _await(self, pending: _PendingPass) -> _Prepared | _Miss:
        """Wait on the compacting thread for *pending*: what it published, or why there is nothing. Meanwhile the
        pass's streamed progress and local prompt reading feed this thread's hooks; the deadline is re-read on every
        poll because prompt reading pushes it back."""
        from agent.auxiliary_client import (
            _aux_progress, _capture_aux_cancel_check, _captured_aux_cancel_requested, _current_aux_stream_deadline,
            _effective_aux_timeout,
        )
        from agent.local_prompt_progress import current_prompt_reading_hook

        # Hooks first: the pass may stream while the rest of the setup runs (the timeout loads config).
        pending.on_progress = getattr(_aux_progress, "hook", None)
        pending.on_reading = current_prompt_reading_hook()
        cancel_check = _capture_aux_cancel_check()
        fallback = time.monotonic() + float(_effective_aux_timeout("compression", None))
        window = pending.window
        logger.info("prepared compaction: waiting for the running pass session=%s window=%d-%d", window.session_id,
                    window.compress_start, window.compress_end)

        def left() -> float:
            return (_current_aux_stream_deadline() or fallback) - time.monotonic()

        discarded = _Miss("discarded_while_waiting", "running pass discarded")
        try:
            while not pending.done.wait(max(0.0, min(_WAIT_POLL_SECONDS, left()))):
                if pending.cancelled.is_set():
                    return discarded
                if cancel_check is not None and _captured_aux_cancel_requested(cancel_check):
                    return _Miss("host_cancelled", "host cancelled the wait")
                if left() <= 0:
                    return _Miss("wait_timeout", "running pass did not finish in time")
        finally:
            pending.on_progress = pending.on_reading = None
        with self._lock:  # a discard() between the pass publishing and this wake took the entry and cancelled
            entry = self._entry
            if pending.cancelled.is_set():
                return discarded
        if entry is None or entry.identities != window.identities:
            return _Miss("pass_failed_while_waiting", "running pass failed")
        return entry

    def _blocked(self, agent: Any, compressor: Any, origin: str) -> bool:
        from agent.compaction.route_plan import route_plan_for_agent

        plan = route_plan_for_agent(agent, compressor=compressor)
        if (
            not plan.prepared_enabled  # compression off, or another path (Codex app-server, server-side) owns it
            or agent._persist_disabled  # a background-review fork of the live session
            or self._needs_provider_context or _blocked_for_platform(agent, origin)
            # Mid-turn the summary would queue ahead of the reply. At turn end the GPU is idle while the user reads.
            or (origin == "tool-batch" and _summary_shares_local_gpu(agent))
            or _engine_paused(compressor)
        ):
            return True
        tokens, threshold = compressor.last_prompt_tokens, plan.threshold_tokens
        if tokens <= 0 or threshold <= 0 or tokens < int(threshold * (1 - PREPARE_BAND_RATIO)):
            self._band_tokens = 0
            self._checkpoint_spent = False  # the next time the prompt gets here is another approach
            return True
        if tokens < threshold:
            self._band_tokens = tokens
        return time.monotonic() < max(compressor._summary_failure_cooldown_until, self._retry_after)

    def _claim(self, window: _Window, origin: str) -> Optional[_PendingPass]:
        """Take a slot and publish the pass for *window*, or None. Never queue threads that retain transcripts
        while every slot is busy."""
        key = (window.session_id, window.compress_start, window.compress_end)
        if not _slots.acquire(blocking=False):
            if self._busy_window != key:  # count refused passes, not tool batches
                self._busy_window = key
                logger.info("prepared compaction: no slot free session=%s window=%d-%d", *key)
                _record("skipped_busy", origin=origin)
            return None
        with self._lock:
            session_key = _key(self._row._persistence, window.session_id)
            other = _sessions.get(session_key)
            # A cancelled pass that is not saving can no longer write (decided under this lock): do not wait for it.
            busy = other is not None and (other.writing or not other.cancelled.is_set())
            if self._ended or self._pending is not None or self._entry is not None or busy:
                _slots.release()
                return None
            token = self._pending = _PendingPass(window)
            token.owner, token.row = self, copy.copy(self._row)  # pin the starting handle and session across rebind
            if session_key is not None:
                _sessions[session_key] = token
        return token

    def _start(
        self, window: _Window, origin: str, run: Callable[..., None], job: Callable[[], tuple[Any, ...]],
    ) -> Optional[threading.Thread]:
        """Claim *window* and start *run* on ``job()``, built only once the pass is claimed."""
        from agent.memory_provider import spawn_context_thread

        token = self._claim(window, origin)
        if token is None:
            return None
        try:
            # Profile and secret scope ride the contextvars into the pass.
            thread = spawn_context_thread(run, name="compaction-prepare", args=(*job(), token, origin))
            thread.start()
        except Exception:
            with self._lock:
                token.owner._pending = None
                token.unregister()
            token.done.set()
            _slots.release()
            raise
        _record("pass_started", origin=origin)
        return thread

    def _start_checkpoint(
        self, agent: Any, compressor: Any, messages: _Rows, origin: str, route: str,
        sent: Optional[tuple[dict[str, Any], int]],
    ) -> Optional[threading.Thread]:
        from agent.compaction.modes.native import checkpoint_ahead

        request = None if self._checkpoint_spent else checkpoint_ahead(agent, messages, sent)
        if request is None:
            return None
        end = request.covered + 1  # with the assistant row the checkpoint goes on
        window = _Window(compressor._session_id, 0, end, prefix_identities(messages, end, agent), route=route)

        def job() -> tuple[Any, ...]:
            self._checkpoint_spent = True
            return (request,)

        return self._start(window, origin, self._run_checkpoint_pass, job)

    def _start_summary(
        self, agent: Any, compressor: Any, messages: _Rows, origin: str,
    ) -> Optional[threading.Thread]:
        working, _pruned, start, end = compressor._plan_compaction_window(messages)
        if start >= end:
            return None
        # Same handoff rehydration and window rows compress() uses (mutates only the worker).
        planner = _worker_copy(compressor)
        scan = planner._scan_window_handoffs(working, start, end, working[start:end])
        if scan.tail_start != end or not scan.turns_to_summarize:
            return None  # a handoff inside the protected tail is left to compress()
        focus = planner._derive_auto_focus_topic(working)

        def job() -> tuple[Any, ...]:
            # The pass summarizes the window's ORIGINAL rows and writes nothing: the splicing compaction
            # archives what it replaces once its summary is adopted (summarize first, archive after).
            from agent.compaction.attempt import summary_view

            source = summary_view(working, compressor._drop_blank_echoes(messages), start, end)
            worker = _worker_copy(compressor)  # the gating scan mutated the planner
            turns = worker._scan_window_handoffs(source, start, end, source[start:end]).turns_to_summarize
            return worker, copy.deepcopy(turns), focus

        window = _Window(compressor._session_id, start, end, prefix_identities(working, end, agent),
                         follows=_followed_model(compressor))
        return self._start(window, origin, self._run_pass, job)

    def maybe_prepare(
        self, agent: Any, compressor: Any, messages: _Rows, origin: str,
    ) -> Optional[threading.Thread]:
        """Start the pass when the next compaction is near and none ran yet; returns the started thread.
        Never raises."""
        sent, self._sent = self._sent, None
        try:
            if self._blocked(agent, compressor, origin):
                return None
            self.restore(compressor)
            if self._unchecked:
                self._check_held(compressor, messages)
            route, held = _checkpoint_route(agent), self._held()
            if held is not None:
                if held.route == route:
                    return None  # one summary per compaction: later messages join the tail at the splice
                self.discard("the chat moved to another model, instructions or tools", "superseded")
            if route is not None:
                return self._start_checkpoint(agent, compressor, messages, origin, route, sent)
            return self._start_summary(agent, compressor, messages, origin)
        except Exception:
            logger.debug("prepared compaction: maybe_prepare failed", exc_info=True)
            _record("internal_error", origin=origin, failure_class="exception")
            return None

    def _run_pass(
        self, worker: Any, turns: _Rows, focus: Optional[str], token: _PendingPass, origin: str,
    ) -> None:
        """Write the text summary of *turns* on *worker*."""

        def summarize() -> _Prepared | _Failed:
            from agent.compaction.modes.summary_call_state import SummaryCallState, summary_failure_class

            window, summary = token.window, worker._generate_summary(turns, focus_topic=focus)
            if not summary:
                return _Failed(
                    worker._last_summary_error or "summariser returned nothing", summary_failure_class(worker),
                    worker._summary_failure_cooldown_until,
                )
            telemetry = worker._active_compression_telemetry or {}
            return PreparedSummary(
                window.session_id, window.compress_start, window.compress_end, window.identities,
                summary, worker._previous_summary, call_state=SummaryCallState.of(worker),
                telemetry={key: telemetry.get(key) for key in _SUMMARY_CALL_TELEMETRY},
            )

        self._publish(summarize, token, origin, f"turns={len(turns)}")

    def _run_checkpoint_pass(self, request: Any, token: _PendingPass, origin: str) -> None:
        """Ask the server for the checkpoint *request* (``native.CheckpointRequest``) describes."""

        def ask() -> _Prepared | _Failed:
            window = token.window
            try:
                items = request.send_background()
            except Exception as exc:  # health: allow BLE001 -- whatever refused it, compaction asks again inline
                return _Failed(f"{type(exc).__name__}: {exc}")
            if not items:
                return _Failed("the server returned no checkpoint")
            return PreparedCheckpoint(
                window.session_id, window.compress_start, window.compress_end, window.identities,
                items=tuple(items), route=window.route,
            )

        self._publish(ask, token, origin, "server checkpoint")

    def _publish(
        self, produce: Callable[[], _Prepared | _Failed], token: _PendingPass, origin: str, what: str,
    ) -> None:
        """Run *produce* on this thread under the pass's cancel, clock and progress hooks and publish what it
        returns, unless the pass was cancelled or overtaken meanwhile."""
        from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection, aux_progress_hook
        from agent.local_prompt_progress import prompt_reading_hook
        from agent.thread_scoped_output import thread_scoped_silence

        window, started = token.window, time.monotonic()
        outcome: _Outcome = _Cancelled()
        saved = False
        try:
            logger.info("prepared compaction: pass started session=%s origin=%s window=%d-%d %s", window.session_id,
                        origin, window.compress_start, window.compress_end, what)
            with (
                thread_scoped_silence(), aux_interrupt_protection(cancel_event=token.cancelled),
                token.clock.bind(), aux_progress_hook(token.touch), prompt_reading_hook(token.read),
            ):
                if not token.cancelled.is_set():
                    outcome = produce()
            with _handoffs:
                token.writing = isinstance(outcome, _Window) and not token.cancelled.is_set()
            if token.cancelled.is_set():
                outcome = _Cancelled()
            elif isinstance(outcome, (PreparedSummary, PreparedCheckpoint)):
                saved = _write(token.row, outcome)
        except AuxiliaryExplicitCancellation:
            pass  # the closed stream raises a BaseException; it must not reach the thread's excepthook (stderr)
        except Exception:
            logger.warning("prepared compaction: pass crashed session=%s", window.session_id, exc_info=True)
            outcome = _Crashed()
        finally:
            self._settle(token, outcome, origin, time.monotonic() - started, saved=saved)

    def _settle(self, token: _PendingPass, outcome: _Outcome, origin: str, took: float, *, saved: bool) -> None:
        """Publish a finished pass to whoever owns it now or drop it, back off after one that published nothing, and
        free its slot. *saved*: its result is on the session row."""
        window, entry, failure_class, retry_after = token.window, None, None, 0.0
        match outcome:
            case PreparedSummary() | PreparedCheckpoint():
                event, entry = "pass_completed", outcome
                logger.info("prepared compaction: pass completed session=%s window=%d-%d in %.1fs", window.session_id,
                            window.compress_start, window.compress_end, took)
            case _Failed(error, failure_class, retry_after):
                event = "pass_failed"
                logger.warning("prepared compaction: pass failed session=%s after %.1fs: %s", window.session_id, took,
                               error)
            case _Cancelled():
                event = "pass_cancelled"
                logger.info("prepared compaction: pass cancelled session=%s after %.1fs (%s)", window.session_id, took,
                            token.cancel_reason)
            case _Crashed():
                event, failure_class = "internal_error", "exception"
            case _:
                assert_never(outcome)
        with _handoffs:
            owner, cancelled = token.owner, token.cancelled.is_set()
            held = owner._pending is token
            if held:
                owner._pending = None
            if held and entry is not None and not cancelled:
                owner._entry, owner._saved = entry if owner is self else _for_new_owner(entry), saved
            elif held:
                owner._retry_after = max(retry_after, time.monotonic() + _FAILED_PASS_BACKOFF_SECONDS)
            if entry is not None and (cancelled or not held):
                event = "pass_cancelled"  # overtaken
            undo = saved and cancelled
            if not undo:
                token.unregister()
        if undo:
            _write(token.row, None)  # cancellation raced the write
            with _handoffs:
                token.unregister()
        elif saved:
            _record("saved", origin=origin)
        token.done.set()
        _slots.release()
        _record(event, origin=origin, reason=token.cancel_reason if event == "pass_cancelled" else None,
                failure_class=failure_class)


def note_main_request(agent: Any, api_kwargs: dict[str, Any], rows: int) -> None:
    """Keep the chat's outgoing request, which carries its first *rows* messages, until the next pass hook: a
    checkpoint is asked for with exactly these bytes, so the server reads them from its prompt cache."""
    _, state = _agent_prepared(agent)
    if state is not None and agent.api_mode == "codex_responses":
        state._sent = (api_kwargs, rows)


def stop_checkpoint_for_agent(agent: Any) -> None:
    """The user pressed Stop on *agent*'s turn."""
    compressor, state = _agent_prepared(agent)
    if state is not None and _survives_replacement(state):  # older states never ask a server for a checkpoint
        state.acquire_left(compressor)
        state.stop_checkpoint_pass()


def release_clients_for_agent(agent: Any) -> None:
    """Soft release: the registry already owns the pass, even if eviction preceded its start."""
    compressor, state = _agent_prepared(agent)
    if state is None:
        return
    if not _survives_replacement(state):
        state.save(compressor, "agent released", "agent_released")
        return
    with _handoffs:
        if state._pending is not None and _key(compressor._persistence, compressor._session_id) is not None:
            compressor.prepared_compaction = PreparedCompaction()
        else:
            state.discard("agent released", "agent_released")
            return
    logger.info("prepared compaction: left session=%s", compressor._session_id)


def release_for_agent(agent: Any, *, end_session: bool = False) -> None:
    """Close the stream and release the in-memory copy. Finished work is already durable, except where the
    state is from before the update: that one saves its own."""
    compressor, prepared = _agent_prepared(agent)
    if prepared is not None and not _survives_replacement(prepared):
        prepared.save(compressor, "agent released", "agent_released")
    elif prepared is not None:
        with _handoffs:
            prepared._ended |= end_session  # a mid-turn eviction can precede the turn-end pass
            prepared.discard("agent released", "agent_released")


def revalidate_for_agent(agent: Any) -> None:
    """*agent*'s transcript was cut back in place (it keeps serving the session): what is held is checked against
    the cut transcript at the next pass hook."""
    _, prepared = _agent_prepared(agent)
    if prepared is not None:
        prepared.revalidate()


def save_for_agent(agent: Any) -> None:
    """A chat switch leaves the completed row for a later /resume."""
    release_for_agent(agent)


def forget_saved(store: Any, session_id: Optional[str]) -> None:
    """/new or /reset with no live agent to forget through: delete the summary saved for *session_id* on *store*
    (the owning profile's storage interface handle; None is a no-op). Best-effort, like every saved-state write."""
    if store is None or not session_id:
        return
    from persistence.core.errors import PersistenceError

    try:
        cancel_running(store.scope.hermes_home_key, session_id)
        store.sessions.patch_model_config(session_id, {SAVED_SUMMARY_KEY: None})
    except (sqlite3.Error, PersistenceError, RuntimeError) as exc:
        logger.info("prepared summary delete failed for %s: %s", session_id, exc)


def forget_for_agent(agent: Any) -> None:
    """/new or /reset on *agent*'s chat: drop its summary and delete the one saved for the session it leaves."""
    compressor, prepared = _agent_prepared(agent)
    if prepared is not None:
        (prepared.reset if _survives_replacement(prepared) else prepared.forget)(compressor)


def hand_over(source: Any, target: Any) -> None:
    """A detached compaction of the same session (gateway hygiene) takes over what the live agent *source*
    prepared: *target*'s compressor gets the state, a running pass included, so its compaction splices or
    waits for it under the rules of ``take``, and *target*'s release (not *source*'s eviction) discards
    what is left. If eviction won the race, take from the session instead."""
    (live, state), (detached, target_state) = _agent_prepared(source), _agent_prepared(target)
    if target_state is None or _for_a_fork(target_state):
        return
    with _handoffs:
        if state is not None and live.prepared_compaction is state and not _for_a_fork(state):
            detached.prepared_compaction, live.prepared_compaction = state, PreparedCompaction()
            if _survives_replacement(state):
                live.prepared_compaction._host, state._host = state._host, target_state._host
            return
    if _survives_replacement(target_state):
        target_state.acquire_left(detached)


def adopt(compressor: Any, prepared: PreparedSummary) -> None:
    """Leave the live compressor as the inline summary call would have: the summary is the iterative base,
    failure state cleared, the pass's main-model fallback (if any) carried over, its call in the telemetry. A
    restored summary's pass ran on another agent, so its per-call state is never applied here."""
    state, telemetry = _prepared_state(compressor), compressor._active_compression_telemetry
    if state is not None:
        with state._lock:
            state.spliced_attempt_id = telemetry.get("attempt_id") if isinstance(telemetry, dict) else None
    compressor._record_summary_success(prepared.body)
    if not prepared.restored:
        from agent.compaction.modes.summary_call_state import apply_call_state
        apply_call_state(compressor, prepared.call_state)
    if isinstance(telemetry, dict):
        telemetry.update({key: value for key, value in prepared.telemetry.items() if value is not None})
        telemetry["prepared_summary"] = True


def maybe_prepare(agent: Any, messages: _Rows, *, origin: str) -> Optional[threading.Thread]:
    """Turn-loop hook; a no-op unless ``compression.prepare_ahead`` gave the compressor state."""
    compressor, state = _agent_prepared(agent)
    if state is None:
        return None
    compressor.adopt_main_credential(agent)  # the worker copy summarizes with the key the agent sends now (#138469)
    return state.maybe_prepare(agent, compressor, messages, origin)


# Reuse pre-update class identities when an open process loaded an earlier path of this module before
# ``hermes update`` so ``isinstance(..., PreparedCompaction | _PendingPass)`` checks in newly-loaded
# turn helpers still recognize instances built before the update.
PreparedCompaction = _prior_owned("PreparedCompaction", type) or PreparedCompaction  # type: ignore[misc]
_PendingPass = _prior_owned("_PendingPass", type) or _PendingPass  # type: ignore[misc]