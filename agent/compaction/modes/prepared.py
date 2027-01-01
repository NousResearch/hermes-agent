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

**Lifetime.** State is per compressor. A completed summary outlives its agent: when the chat closes it is saved on the
session row (``SAVED_SUMMARY_KEY`` in ``model_config``), and the session's next agent loads it once, deleting the row,
under the same splice rules. A rewind that keeps the agent has what is held checked the same way at the next pass hook.
/new and /reset discard it and any saved copy. Manual focus, overflow-recovery and memory-provider-context compactions
always summarise fresh; the first one that needs provider context stops further passes for the agent. A failed pass
backs off further passes but never touches the live compressor's cooldown or failure state.

Only the standard library is imported at module level: a process that outlived ``hermes update`` can load this module
through an old path's shim beside older cached copies of its dependencies. For the same reason process-wide state (the
pass slots and the classes ``isinstance`` checks name) is taken over from a pre-update copy, and the module functions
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

# The session row's ``model_config`` key a closed chat's completed summary is saved under
# (``persistence.workers.vocabulary.PREPARED_SUMMARY_MODEL_CONFIG_KEY``, which releases before v1.0 lack; a test
# pins the two equal).
SAVED_SUMMARY_KEY = "_prepared_compaction_summary"
_SAVED_VERSION = 1

_Rows = list[dict[str, Any]]  # chat rows, or the Responses items they become
# Per message: (structure, durable uid or None, text digest).
_Identity = tuple[str, Optional[str], str]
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
    identities: tuple[_Identity, ...]  # one per message of ``messages[:compress_end]``
    # Digest of the model, instructions and tools a server checkpoint was asked with; None for a text summary.
    route: Optional[str] = field(default=None, kw_only=True)
    waited: Optional[float] = field(default=None, compare=False, kw_only=True)  # seconds its compaction waited for it
    restored: bool = field(default=False, compare=False, kw_only=True)  # loaded from the row a closed agent saved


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


def prefix_identities(messages: _Rows, end: int) -> tuple[_Identity, ...]:
    """Identity of each message in ``messages[:end]``."""
    return tuple(_message_identity(msg) for msg in messages[:end])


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
    if not isinstance(prepared, PreparedCompaction) or not prepared.has_running_pass():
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


def _changed_row(idx: int, planned: _Identity, msg: Any) -> Optional[_Miss]:
    """Why message *idx* is no longer the one the window was planned on. A uid names the row, not its text, so the
    text is compared too; tool results carry no digest, so stubbing or pruning a result body stays a match."""
    (structure, uid, digest), (now_structure, now_uid, now_digest) = planned, _message_identity(msg)
    if now_structure != structure:
        return _Miss("shape_changed", f"message {idx} changed shape")
    if uid and now_uid and uid != now_uid:
        return _Miss("rewound", f"message {idx} is a different message (rewound or branched)")
    if digest != now_digest:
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


def _origin(entry: Optional[_Prepared]) -> Optional[str]:
    """The ``origin`` a compaction-side event of *entry* records: ``restored`` for a summary a closed chat saved."""
    return "restored" if entry is not None and entry.restored else None


def _saved_row(entry: _Prepared) -> dict[str, Any]:
    """*entry* as the JSON object saved on the session row. The pass's per-call summary state (the summary model it
    fell back to, its aux failure) is the closed agent's and is not saved: the next agent resolves its own."""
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


def _from_saved_row(row: Any) -> Optional[_Prepared]:
    """The summary a saved row holds, or None for a row this version cannot read."""
    try:
        identities = tuple((str(s), None if u is None else str(u), str(d)) for s, u, d in row["identities"])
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
    worker._session_db = None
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


class PreparedCompaction:
    """Prepared-summary state owned by one ``ContextCompressor``. At most one of ``_entry`` and ``_pending`` is held."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entry: Optional[_Prepared] = None
        self._pending: Optional[_PendingPass] = None  # the one pass allowed to publish
        self._retry_after = 0.0  # monotonic; set by a failed pass
        # Set by the first compaction that needed memory-provider context; such compactions summarise fresh.
        self._needs_provider_context = False
        self._busy_window: Optional[tuple[str, int, int]] = None  # last window the slot cap refused (counted once)
        self._taken: Optional[_Prepared] = None  # handed to compress(), not yet spliced by adopt()
        # The attempt that spliced the last summary. Lives here, not on the compressor, because a pre-commit
        # cancel restores the compressor's attempt telemetry before the attempt record is emitted.
        self.spliced_attempt_id: Optional[str] = None
        self._boundaries = 0  # discard() calls that dropped something; a wait that spans one was discarded
        self._restored_for: Optional[str] = None  # the session whose saved summary was looked up
        self._unchecked = False  # what is held was restored, or held across a rewind: check it before trusting it
        # The chat's last request and the rows it carried, from its send to the next pass hook.
        self._sent: Optional[tuple[dict[str, Any], int]] = None
        # A checkpoint pass was started since the prompt last read below the band: no other one is paid for.
        self._checkpoint_spent = False

    def _held(self) -> Optional[_Window]:
        """The window of what is held: a completed candidate or the running pass."""
        with self._lock:
            return self._entry or (self._pending.window if self._pending is not None else None)

    def _count_unspliced(self) -> None:
        """A summary take() handed out that adopt() never spliced (the compaction aborted or no-opped after
        taking it) is counted once, at the next touch, so every summary ends as used or discarded."""
        with self._lock:
            taken, self._taken = self._taken, None
        if taken is not None:
            _record("discarded", reason="compaction_aborted", wait_seconds=taken.waited, origin=_origin(taken))

    def discard(self, reason: str, code: str = "session_boundary") -> None:
        """Drop the candidate and cancel a running pass (it can no longer publish); ``code`` is the closed
        reason opt-in shared metrics count."""
        self._count_unspliced()
        self._sent = None
        with self._lock:
            entry, pending, self._entry, self._pending = self._entry, self._pending, None, None
            if pending is not None:
                pending.cancel(code)  # under the lock: the pass reads its cancel reason after it
            dropped = entry or (pending.window if pending is not None else None)
            if dropped is None:
                return
            self._boundaries += 1
        _record("discarded", reason=code, origin=_origin(entry))
        logger.info(
            "prepared compaction: dropped session=%s window=%d-%d reason=%s%s", dropped.session_id,
            dropped.compress_start, dropped.compress_end, reason, "" if entry is not None else " (pass running)",
        )

    def save(self, compressor: Any, reason: str, code: str) -> None:
        """The chat closes (``code`` ``agent_released`` or ``chat_closed``): save a completed summary of this
        session on its row for the next agent of the session, and cancel a running pass as ``discard`` does.
        A summary that cannot be saved (no store, a failed write, another session's) is discarded."""
        self._count_unspliced()
        session_id = compressor._session_id
        with self._lock:
            entry = self._entry if self._entry is not None and self._entry.session_id == session_id else None
            if entry is not None:
                self._entry = None
        if entry is not None:
            if compressor._durable_write(
                "patch_session_model_config", "prepared summary", {SAVED_SUMMARY_KEY: _saved_row(entry)},
            ):
                self._restored_for = None  # should this state serve the session again, it reloads the row
                _record("saved", reason=code, origin=_origin(entry))
                logger.info("prepared compaction: saved session=%s window=%d-%d reason=%s", session_id,
                            entry.compress_start, entry.compress_end, reason)
            else:
                with self._lock:
                    self._entry = entry  # discard() below counts it
        self.discard(reason, code)

    def forget(self, compressor: Any) -> None:
        """/new or /reset: the user ended the chat, so its summary is dropped and its saved copy deleted."""
        self.discard("user reset", "user_reset")
        if compressor._session_id:
            self._restored_for = compressor._session_id
            compressor._durable_write("patch_session_model_config", "prepared summary", {SAVED_SUMMARY_KEY: None})

    def restore(self, compressor: Any) -> None:
        """Load the summary a closed chat saved for the bound session (once per session) as the candidate, and
        delete the row: the summary is used or discarded once, by this state. A summary held in memory wins."""
        session_id = compressor._session_id
        if not session_id or self._restored_for == session_id:
            return
        self._restored_for = session_id
        _found, row = compressor._durable_read(
            "get_session_model_config_value", "prepared summary", None, None, SAVED_SUMMARY_KEY,
        )
        if row is None:
            return
        compressor._durable_write("patch_session_model_config", "prepared summary", {SAVED_SUMMARY_KEY: None})
        saved = _load_saved(row, session_id)
        with self._lock:
            if not isinstance(saved, _Miss):
                if self._entry is None and self._pending is None:
                    self._entry, self._unchecked = saved, True
                else:
                    saved = _Miss("superseded", "a newer summary is held")
        if isinstance(saved, _Miss):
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
        working = messages if window.route is not None else compressor._plan_compaction_window(messages)[0]
        miss = _mismatch(window, working, compressor._session_id, window.compress_start, window.route)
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

    def take_checkpoint(
        self, messages: _Rows, session_id: str, route: str,
    ) -> Optional[PreparedCheckpoint]:
        """``take`` for a compaction by server checkpoint. A held text summary (the chat ran on another model)
        is left alone, as the inline checkpoint request leaves it."""
        held = self._held()
        if held is None or held.route is None:
            return None
        taken = self._take(messages, session_id, 0, eligible=True, route=route)
        return taken if isinstance(taken, PreparedCheckpoint) else None

    def checkpoint_attached(self, taken: PreparedCheckpoint, attempt_id: Optional[str]) -> None:
        """The compaction *attempt_id* attached *taken*: it is counted as used."""
        with self._lock:
            if self._taken is taken:
                self._taken = None
            self.spliced_attempt_id = attempt_id
        _record("used", wait_seconds=taken.waited, origin=_origin(taken))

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
        what a running pass whose window does publishes while this compaction waits for it, else None. Either way
        the state is cleared and a running pass is cancelled: this compaction consumes or supersedes it."""
        self._count_unspliced()
        with self._lock:
            entry, pending, self._entry, boundaries = self._entry, self._pending, None, self._boundaries
        found: _Prepared | _Miss = _Miss(
            "provider_context" if self._needs_provider_context else "fresh_required", "fresh summary required")
        try:
            if eligible:
                found = self._resolve(
                    entry, pending, boundaries, lambda window: _mismatch(window, messages, session_id, start, route))
            if isinstance(found, PreparedSummary):
                grown = _no_shrink(found, messages, start, canonical)
                found = grown.after(found.waited) if grown is not None else found
        finally:
            self._supersede(pending, found)
        if isinstance(found, _Miss):
            if entry is not None or pending is not None:
                logger.info("prepared compaction: splice miss session=%s reason=%s", session_id, found)
                if found.code != "discarded_while_waiting":  # the discard() that woke the wait counted it
                    _record("discarded", reason=found.code, wait_seconds=found.waited,
                            origin=_origin(entry) if found.waited is None else None)
            return None
        logger.info("prepared compaction: splice hit session=%s window=%d-%d", session_id, found.compress_start,
                    found.compress_end)
        with self._lock:
            self._taken = found  # counted as used once adopt() splices it
        return found

    def _supersede(self, pending: Optional[_PendingPass], found: _Prepared | _Miss) -> None:
        """This compaction decided: nothing stays held, and *pending* (done already, or superseded) is not paid for."""
        with self._lock:
            if self._pending is pending:
                self._pending = None
            # A pass that published after ``_take``'s snapshot planned on the pre-compaction transcript.
            self._entry = None
            if pending is not None:
                code = found.code if isinstance(found, _Miss) else None
                pending.cancel(code if code in _WAIT_CANCEL_REASONS else "superseded")

    def _resolve(
        self, entry: Optional[_Prepared], pending: Optional[_PendingPass], boundaries: int,
        miss_of: Callable[[_Window], Optional[_Miss]],
    ) -> _Prepared | _Miss:
        """The candidate that fits, else the outcome of waiting for a running pass that does, else why neither."""
        stale = miss_of(entry) if entry is not None else None
        if entry is not None and stale is None:
            return entry
        if pending is not None and miss_of(pending.window) is None:
            return self._wait_for(pending, boundaries)
        if stale is not None:
            return stale
        if pending is not None:
            return _Miss("running_not_fit", "running pass does not fit")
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
            entry, self._entry = self._entry, None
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
            self._checkpoint_spent = False  # the next time the prompt gets here is another approach
            return True
        return time.monotonic() < max(compressor._summary_failure_cooldown_until, self._retry_after)

    def _claim(self, window: _Window, origin: str) -> Optional[_PendingPass]:
        """Take a slot and publish the pass for *window*, or None. Never queue threads that retain transcripts
        while every slot is busy."""
        key = (window.session_id, window.compress_start, window.compress_end)
        if not _slots.acquire(blocking=False):
            if self._busy_window != key:  # count refused passes, not tool batches
                self._busy_window = key
                _record("skipped_busy", origin=origin)
            return None
        with self._lock:
            if self._pending is not None or self._entry is not None:
                _slots.release()
                return None
            token = self._pending = _PendingPass(window)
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
                if self._pending is token:
                    self._pending = None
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
        window = _Window(compressor._session_id, 0, end, prefix_identities(messages, end), route=route)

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
            from agent.compaction.modes.warm_fork import plan_warm_fork

            source = summary_view(working, compressor._drop_blank_echoes(messages), start, end)
            worker = _worker_copy(compressor)  # the gating scan mutated the planner
            turns = worker._scan_window_handoffs(source, start, end, source[start:end]).turns_to_summarize
            cancelled = self._pending.cancelled if self._pending is not None else threading.Event()
            warm_fork = plan_warm_fork(agent, compressor, messages[:end], turns, cancelled)
            return worker, copy.deepcopy(turns), focus, warm_fork

        window = _Window(compressor._session_id, start, end, prefix_identities(working, end))
        return self._start(window, origin, self._run_pass, job)

    def maybe_prepare(
        self, agent: Any, compressor: Any, messages: _Rows, origin: str,
    ) -> Optional[threading.Thread]:
        """Start the pass when the next compaction is near and none ran yet; returns the started thread.
        Never raises."""
        sent, self._sent = self._sent, None
        try:
            self._count_unspliced()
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
        self, worker: Any, turns: _Rows, focus: Optional[str], warm_fork: Any, token: _PendingPass, origin: str,
    ) -> None:
        """Write the text summary of *turns* on *worker*, from the chat's warm cache when *warm_fork* is set."""

        def summarize() -> _Prepared | _Failed:
            from agent.compaction.modes.summary_call_state import SummaryCallState, summary_failure_class

            window = token.window
            extra = {"warm_fork": warm_fork} if warm_fork is not None else {}
            summary = worker._generate_summary(turns, focus_topic=focus, **extra)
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
                items = request.send()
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
        try:
            logger.info("prepared compaction: pass started session=%s origin=%s window=%d-%d %s", window.session_id,
                        origin, window.compress_start, window.compress_end, what)
            with (
                thread_scoped_silence(), aux_interrupt_protection(cancel_event=token.cancelled),
                token.clock.bind(), aux_progress_hook(token.touch), prompt_reading_hook(token.read),
            ):
                produced = produce()
            if not token.cancelled.is_set():
                outcome = produced
        except AuxiliaryExplicitCancellation:
            pass  # the closed stream raises a BaseException; it must not reach the thread's excepthook (stderr)
        except Exception:
            logger.warning("prepared compaction: pass crashed session=%s", window.session_id, exc_info=True)
            outcome = _Crashed()
        finally:
            self._settle(token, outcome, origin, time.monotonic() - started)

    def _settle(self, token: _PendingPass, outcome: _Outcome, origin: str, took: float) -> None:
        """Publish or drop a finished pass, back off after one that published nothing, and free its slot."""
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
        with self._lock:
            if self._pending is token:
                self._pending, self._entry = None, entry
                if entry is None:
                    self._retry_after = max(retry_after, time.monotonic() + _FAILED_PASS_BACKOFF_SECONDS)
            elif entry is not None:
                event = "pass_cancelled"  # overtaken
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
    _, state = _agent_prepared(agent)
    if state is not None:
        state.stop_checkpoint_pass()


def release_for_agent(agent: Any) -> None:
    """The agent is being released (cache eviction, rewind, close): no compaction of it can splice the summary,
    so a completed one is saved for the session's next agent and a running pass is cancelled."""
    compressor, prepared = _agent_prepared(agent)
    if prepared is not None:
        prepared.save(compressor, "agent released", "agent_released")


def revalidate_for_agent(agent: Any) -> None:
    """*agent*'s transcript was cut back in place (it keeps serving the session): what is held is checked against
    the cut transcript at the next pass hook."""
    _, prepared = _agent_prepared(agent)
    if prepared is not None:
        prepared.revalidate()


def save_for_agent(agent: Any) -> None:
    """A chat switch (/resume, /branch) on *agent*, before it rebinds: save the completed summary of the chat it
    leaves on that session's row, for when the user comes back."""
    compressor, prepared = _agent_prepared(agent)
    if prepared is not None:
        prepared.save(compressor, "chat switched", "chat_closed")


def forget_saved(store: Any, session_id: Optional[str]) -> None:
    """/new or /reset with no live agent to forget through: delete the summary saved for *session_id* on *store*
    (the owning profile's storage interface handle; None is a no-op). Best-effort, like every saved-state write."""
    if store is None or not session_id:
        return
    from persistence.core.errors import PersistenceError

    try:
        store.sessions.patch_model_config(session_id, {SAVED_SUMMARY_KEY: None})
    except (sqlite3.Error, PersistenceError) as exc:
        logger.info("prepared summary delete failed for %s: %s", session_id, exc)


def forget_for_agent(agent: Any) -> None:
    """/new or /reset on *agent*'s chat: drop its summary and delete the one saved for the session it leaves."""
    compressor, prepared = _agent_prepared(agent)
    if prepared is not None:
        prepared.forget(compressor)


def hand_over(source: Any, target: Any) -> None:
    """A detached compaction of the same session (gateway hygiene) takes over what the live agent *source*
    prepared: *target*'s compressor gets the state, a running pass included, so its compaction splices or
    waits for it under the rules of ``take``, and *target*'s release (not *source*'s eviction) discards
    what is left. *source* keeps empty state. A no-op unless both compressors have prepared state."""
    (live, state), (detached, target_state) = _agent_prepared(source), _agent_prepared(target)
    if state is None or target_state is None:
        return
    detached.prepared_compaction, live.prepared_compaction = state, PreparedCompaction()


def adopt(compressor: Any, prepared: PreparedSummary) -> None:
    """Leave the live compressor as the inline summary call would have: the summary is the iterative base,
    failure state cleared, the pass's main-model fallback (if any) carried over, its call in the telemetry. A
    restored summary's pass ran on another agent, so its per-call state is never applied here."""
    state, telemetry = _prepared_state(compressor), compressor._active_compression_telemetry
    if state is not None:
        with state._lock:
            if state._taken is prepared:
                state._taken = None
            state.spliced_attempt_id = telemetry.get("attempt_id") if isinstance(telemetry, dict) else None
    compressor._record_summary_success(prepared.body)
    if not prepared.restored:
        from agent.compaction.modes.summary_call_state import apply_call_state
        apply_call_state(compressor, prepared.call_state)
    if isinstance(telemetry, dict):
        telemetry.update({key: value for key, value in prepared.telemetry.items() if value is not None})
        telemetry["prepared_summary"] = True
    _record("used", reason="aux_fallback_main" if prepared.telemetry.get("fallback_used") else None,
            wait_seconds=prepared.waited, origin=_origin(prepared))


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
