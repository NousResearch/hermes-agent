"""Prepared compaction (``compression.prepare_ahead``, default on).

When the provider-reported prompt size comes within ``PREPARE_BAND_RATIO`` of
the compaction trigger, the turn loop (before a tool batch runs, and at turn
end) starts ONE background pass. The pass plans the same window
``ContextCompressor.compress`` would plan and runs the existing summariser on a
copy of the compressor and of that window's messages. The live transcript and
compressor are untouched, so the prompt cache is too.

At the next automatic threshold compaction ``compress`` takes the completed
summary if the messages it covers are still the same messages: same session,
same head boundary, and the same message structure (roles, tool call and result ids) up to that boundary, each
message vouched for by its durable ``message_uid`` where both sides carry one. The normalised text of every
user and assistant message is compared too, uid or not: a row edited under the same uid (live, or in the
session store before a saved summary is restored) is no longer the text the summary describes. Tool result
bodies and tool call arguments are not compared, since the no-LLM prune and archive stubs rewrite them in
place without changing what was said. A summary no smaller than the
messages it would replace never splices either (the window it was planned on was smaller than the one
compaction now sees): the commit would refuse the grown transcript and strike the anti-thrash breaker,
so the compaction summarises its fresh window inline instead. On a hit the summary replaces
``messages[start:candidate_end]`` and every message after the candidate
boundary, however many arrived since the pass started, stays verbatim in the
tail. Where the fresh plan would cut does not matter, earlier or later: the
summary is never redone over a moved cut, and the candidate boundary is the
tail's start. On a miss compaction runs inline exactly as without the flag.

When no completed summary exists but a running pass fits, compaction waits for
that pass instead of starting the same summary over: the pass's streamed
progress and local prompt reading feed the waiting compaction's hooks, so the
host's idle watchdog and deadline extension see a live summary exactly as they
would inline, and the wait ends at the host's deadline (the compression aux
timeout without one), on cancellation, or when the pass is discarded. A pass
that compaction or a session boundary supersedes is cancelled: its summary
stream is closed instead of being billed to completion for nothing.

On the ChatGPT Codex subscription the server condenses the chat, so the pass there asks it for its encrypted
checkpoint instead of writing a summary (``modes.native.checkpoint_ahead``): the chat's last request exactly as
sent, plus a ``compaction_trigger``, over HTTP beside the chat's own WebSocket. It covers every row before the
newest assistant row. At the trigger ``modes.native`` attaches the checkpoint to that assistant row, so it and
every later row stay verbatim. State, matching, waiting, cancelling and saving are the ones below; a window's
``route`` (model, instructions and tools it was asked with) must match too, and tells the two kinds apart. One
such pass runs per approach to the trigger, whatever became of it, and the user's Stop cancels it.

The pass writes its result on the session row before waking waiters, so a crash loses only unfinished work.
Eviction leaves a running pass for the next agent to join, while closing the chat cancels it. Both leave
finished work for a retry until the transcript commits or /new or /reset deletes it. A chat that never
returns costs one saved result and its message fingerprints, with no agent kept alive.
A rewind that keeps the agent (the CLI's /undo, /retry and /rewind)
has the held summary or running pass checked the same way at the next pass hook: one that covers cut
messages is dropped there, so a fresh pass can be prepared instead of the next compaction refusing the
stale one and summarising inline. Focused manual,
overflow-recovery and memory-provider-context compactions always summarise
fresh; the first compaction that needs provider context stops further passes
for the agent, since every later one would need it too. A failed pass backs off
further passes but never touches the live compressor's cooldown or failure
state; a pass that recovered on the main model hands that fallback to the live
compressor on a splice, as an inline summary would.

Only the standard library is imported at module level: every first-party dependency is imported inside the
function that uses it, so a process that outlived ``hermes update`` can load this module through an old path's
shim beside older cached copies of those owners. Process-wide state (the handoffs, pass slots and the classes
``isinstance`` checks name) is taken over from a pre-update copy of this module when one is loaded.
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
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Earlier paths of this module, newest first. A process that loaded one before ``hermes update`` keeps that
# module object (and the objects it made) while code loaded after the update imports this path.
_PRIOR_PATHS = ("agent.compaction.prepared_compaction", "agent.prepared_compaction")


def _prior_owned(name: str, kind: type) -> Any:
    """``name`` from the first pre-update copy of this module that really owns it, else None.

    A shim that is still executing is in ``sys.modules`` too but owns nothing yet, so it is skipped
    instead of hiding the real pre-update module behind it.
    """
    for old in _PRIOR_PATHS:
        prior = sys.modules.get(old)
        value = prior.__dict__.get(name) if prior is not None else None
        if isinstance(value, kind):
            return value
    return None


# Start a pass once the real prompt count is within this fraction of the
# compaction trigger (a band below ``threshold_tokens``).
PREPARE_BAND_RATIO = 0.12
# Minimum pause after a failed pass (the summariser's own cooldown applies when longer).
_FAILED_PASS_BACKOFF_SECONDS = 60.0
# Background passes running across the process (a cancelled pass frees its slot as it unwinds; its
# provider stream closes on the aux cancel path, normally within one chunk).
# Reuse the pre-update module's semaphore if an open process loaded an old path before hermes update.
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

# Per message: (structure, durable uid or None, live text digest[, clean text digest]).
_Identity = tuple[str, Optional[str], str]
_PlannedIdentity = _Identity | tuple[str, Optional[str], str, str]
# Why a compaction stopped waiting on a running pass; the pass then records it as its cancel reason.
_WAIT_CANCEL_REASONS = frozenset({"wait_timeout", "host_cancelled"})


class _Miss(str):
    """A splice-miss reason: the log text, plus the closed code opt-in shared metrics count."""

    code: str

    def __new__(cls, code: str, text: str) -> _Miss:
        miss = super().__new__(cls, text)
        miss.code = code
        return miss

    def __getnewargs_ex__(self):  # copy/pickle rebuild via __new__, which needs the code
        return (self.code, str(self)), {}


def _record(event: str, **dims: Any) -> None:
    """Count one event in opt-in shared metrics (a no-op when off; never raises)."""
    from hermes_cli.observability.shared_metrics_prepared_compaction import record_prepared_compaction

    record_prepared_compaction(event, **dims)


@dataclass(frozen=True)
class _Window:
    session_id: str
    compress_start: int
    compress_end: int
    identities: tuple[_PlannedIdentity, ...]  # one per message of ``messages[:compress_end]``
    # Digest of the model, instructions and tools a server checkpoint was asked with; None for a text summary.
    route: Optional[str] = field(default=None, kw_only=True)
    # Only a running auto-routed text pass depends on the main model. Finished text travels freely.
    follows: Optional[tuple[str, str]] = field(default=None, kw_only=True)


@dataclass(frozen=True)
class PreparedSummary(_Window):
    summary: str  # prefixed handoff text, exactly as ``_generate_summary`` returns it
    body: str  # bare body the next compaction extends iteratively
    call_state: Any = field(default=None, compare=False)  # the pass's SummaryCallState (modes.summary_call_state)
    telemetry: dict[str, Any] = field(default_factory=dict, compare=False)  # _SUMMARY_CALL_TELEMETRY of the pass
    waited: Optional[float] = field(default=None, compare=False)  # seconds the taking compaction waited on the pass
    restored: bool = field(default=False, compare=False)  # loaded from the session row


@dataclass(frozen=True)
class PreparedCheckpoint(_Window):
    """A server checkpoint of the rows before ``compress_end - 1``, the assistant row it will be attached to."""

    items: tuple[dict[str, Any], ...] = field(compare=False)
    waited: Optional[float] = field(default=None, compare=False)
    restored: bool = field(default=False, compare=False)


_Prepared = PreparedSummary | PreparedCheckpoint


class _PassFailed(Exception):
    """A pass that ended without anything to publish; ``retry_after`` is the summariser's own cooldown."""

    def __init__(self, error: str, failure_class: Optional[str], retry_after: float = 0.0) -> None:
        super().__init__(error)
        self.failure_class, self.retry_after = failure_class, retry_after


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
        # Set once nothing can use the pass any more; its summary stream is closed (the aux hard-cancel path).
        self.cancelled = threading.Event()
        self.cancel_reason = "superseded"  # set by whoever cancels first; the pass records it
        self.on_progress: Optional[Callable[[], None]] = None
        self.on_reading: Optional[Callable[[float], None]] = None

    def unregister(self) -> None:
        key = _key(self.row._persistence, self.window.session_id)
        if _sessions.get(key) is self:
            del _sessions[key]

    def cancel(self, reason: str) -> None:
        if not self.cancelled.is_set():
            self.cancel_reason = reason
        self.cancelled.set()

    def touch(self) -> None:
        hook = self.on_progress
        if hook is not None:
            hook()

    def read(self, seconds: float) -> None:
        hook = self.on_reading
        if hook is not None:
            hook(seconds)


def _message_identity(msg: Any) -> _Identity:
    """Role, tool call ids/names and tool result ids; the durable ``message_uid`` when the message has
    been persisted; and a digest of its text (compared even when a uid vouches for the row). Tool arguments
    and result bodies are left out: the no-LLM prune rewrites them in place."""
    if not isinstance(msg, dict):
        return "?", None, ""
    from session_rules.turns import sanitize_context, flatten_message_text, message_uid_or_none

    role = str(msg.get("role") or "")
    uid = message_uid_or_none(msg)
    if role == "tool":
        return f"tool\x1f{msg.get('tool_call_id') or ''}", uid, ""
    # Normalised the way a SessionDB round trip normalises it.
    text = sanitize_context(flatten_message_text(msg.get("content"))).strip()
    digest = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=8).hexdigest()
    parts = [role]
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            parts.append(f"{tc.get('id', '')}:{fn.get('name', '') if isinstance(fn, dict) else ''}")
        else:
            parts.append(f"{getattr(tc, 'id', '')}:{getattr(getattr(tc, 'function', None), 'name', '')}")
    return "\x1f".join(parts), uid, digest


def prefix_identities(messages: list[dict[str, Any]], end: int, agent: Any = None) -> tuple[_PlannedIdentity, ...]:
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


def defer_for_running_prepared(
    agent: Any,
    messages: list[dict[str, Any]],
    request_tokens: Any,
    *,
    provider_overflow: bool = False,
    active_system_prompt: Optional[str] = None,
) -> bool:
    """Defer synchronous compression while a matching prepared pass is already running and the request fits
    the model window (``request_exceeds_model_window`` with the next output reserve). Arms
    ``_deferred_prepared_pass`` so ``build_request_payload`` re-validates the full assembled wire request via
    ``deferred_request_fits`` before any send side effect.

    Only joins a pass that is already running: it never starts one. The facts go to the shared verdict owner
    (``evaluate_compaction_decision``), which grants the wait (``prepare_bg``) only for a pending pass."""
    if provider_overflow:
        return False
    compressor = agent.context_compressor
    prepared = _prepared_state(compressor)
    if not isinstance(prepared, PreparedCompaction) or _for_a_fork(prepared):
        return False
    prepared.acquire_left(compressor)
    if not prepared.has_running_pass():
        return False
    # Only the built-in compressor holds a PreparedCompaction, and it always binds ``_session_id``.
    session_id = compressor._session_id or agent.session_id
    if not isinstance(session_id, str) or not session_id:
        return False
    if isinstance(request_tokens, bool) or not isinstance(request_tokens, int) or request_tokens < 0:
        return False
    from agent.turn_api_request import projected_request_fits

    reserve = _next_output_reserve(agent)
    fits = reserve is not None and projected_request_fits(agent, messages, active_system_prompt, request_tokens, reserve)
    pending = _matching_running_pass(
        compressor, prepared, messages, session_id, _checkpoint_route(agent)) if fits else None
    from agent.compaction.decision import CompactionGuard, CompactionSnapshot, evaluate_compaction_decision
    from agent.context_engine import ContextEngine

    engine = compressor if isinstance(compressor, ContextEngine) else None
    decision = evaluate_compaction_decision(
        CompactionSnapshot(
            prompt_tokens=request_tokens, threshold_tokens=int((engine.threshold_tokens if engine else 0) or 0),
            context_window=int((engine.context_length if engine else 0) or 0), strategy="prepared",
            prepared_enabled=True, lock_held=False, turn_fits_window=fits, has_pending_prepared=pending is not None,
            is_overflow=provider_overflow, new_messages_since_last_compaction=0,
        ),
        CompactionGuard(),
    )
    if decision.action != "prepare_bg" or pending is None:
        return False
    agent._deferred_prepared_pass = (session_id, pending)
    return True


def _checkpoint_route(agent: Any) -> Optional[str]:
    """What a checkpoint for *agent*'s next request must have been asked with; None where text summaries are."""
    from agent.compaction.modes.native import checkpoint_route, native_compaction_enabled

    return checkpoint_route(agent) if native_compaction_enabled(agent) else None


def _matching_running_pass(
    compressor: Any, prepared: PreparedCompaction, messages: list[dict[str, Any]], session_id: str,
    route: Optional[str] = None,
) -> Optional[_PendingPass]:
    """The running pass whose window still splices into *messages*: at the tail cut compress() would take, or,
    with the chat's *route*, a checkpoint pass that fits it."""
    if route is not None:
        return prepared.matching_running_pass(messages, session_id, 0, route)
    engine = _preparing_engine(compressor)
    if engine is not None:
        working, _pruned, start, _end = engine._plan_compaction_window(messages)
    else:
        working, start = messages, 0
    pending = prepared.matching_running_pass(working, session_id, start)
    if not isinstance(pending, _PendingPass):
        return None
    end = pending.window.compress_end
    if engine is not None and engine._user_leading_tail_cut(working, start, end) != end:
        return None
    return pending


def has_deferred_prepared_guard(agent: Any) -> bool:
    """True while the current iteration's retry cycle owes a full-wire fit check because
    preflight deferred compression for a running prepared pass. Persists across rebuilt
    retries within the same attempt cycle (even if the background pass finishes mid-cycle)
    and is cleared at the start of the next preflight decision."""
    marker = agent._deferred_prepared_pass
    if not isinstance(marker, tuple) or len(marker) != 2:
        return False
    sid, pending = marker
    if (
        isinstance(sid, str)
        and sid == agent.session_id
        and isinstance(pending, _PendingPass)
    ):
        return True
    agent._deferred_prepared_pass = None
    return False


def is_deferred_prepared_active(agent: Any) -> bool:
    """True only while this session's deferred prepared pass is still actively running;
    clears the marker automatically once the pass completes, cancels, or session changes."""
    marker = agent._deferred_prepared_pass
    if not isinstance(marker, tuple) or len(marker) != 2:
        return False
    sid, pending = marker
    prepared = _prepared_state(agent.context_compressor)
    if (
        isinstance(sid, str)
        and sid == agent.session_id
        and isinstance(prepared, PreparedCompaction)
        and isinstance(pending, _PendingPass)
        and prepared.is_pass_running(pending)
    ):
        return True
    agent._deferred_prepared_pass = None
    return False


def _mismatch(
    window: _Window, messages: list[dict[str, Any]], session_id: str, start: int, route: Optional[str] = None,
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
    for idx, (identity, msg) in enumerate(zip(window.identities, messages)):
        structure, uid = identity[:2]
        now_structure, now_uid, now_digest = _message_identity(msg)
        if now_structure != structure:
            return _Miss("shape_changed", f"message {idx} changed shape")
        if uid and now_uid and uid != now_uid:
            return _Miss("rewound", f"message {idx} is a different message (rewound or branched)")
        # A uid names the row, not its text: an edit under the same uid leaves the summary describing old
        # text. Tool results carry no digest, so stubbing or pruning a result body stays a match.
        if now_digest not in identity[2:] and not _matches_stamped_replay(msg, identity):
            return _Miss("text_changed", f"message {idx} text changed since the summary was written")
    return None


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
    if isinstance(entry, PreparedCheckpoint):  # a release without checkpoints finds no summary and drops the row
        return {**row, "route": entry.route, "checkpoint": list(entry.items)}
    return {**row, "summary": entry.summary, "body": entry.body, "telemetry": entry.telemetry}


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
        if row.get("version") != _SAVED_VERSION:
            return None
        identities = tuple(_read_identity(item) for item in row["identities"])
        start, end = int(row["compress_start"]), int(row["compress_end"])
        # Every message of the window needs its identity: _mismatch zips identities against the live
        # transcript, so a short list would vouch only for the messages it covers.
        if not 0 <= start < end or len(identities) != end:
            return None
        if "checkpoint" in row:
            return PreparedCheckpoint(
                str(row["session_id"]), start, end, identities, items=tuple(dict(item) for item in row["checkpoint"]),
                route=str(row["route"]), restored=True,
            )
        return PreparedSummary(
            str(row["session_id"]), start, end, identities,
            str(row["summary"]), str(row["body"]), telemetry=dict(row.get("telemetry") or {}), restored=True,
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _no_shrink(entry: PreparedSummary, messages: list[dict[str, Any]], start: int) -> Optional[_Miss]:
    """Why *entry* must not splice although its messages match: its summary is no smaller than the window it
    replaces, so the commit would refuse the compaction as growing the transcript and strike the anti-thrash
    breaker. The window was planned when it was smaller; the fresh window is summarised inline instead."""
    from agent.model_metadata import estimate_messages_tokens_rough

    summary = estimate_messages_tokens_rough([{"role": "user", "content": entry.summary}])
    if summary < estimate_messages_tokens_rough(messages[start:entry.compress_end]):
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


def _blocked_for_platform(agent: Any, origin: str) -> bool:
    """A turn-end pass in a session that ends with its turn (a cron run, a delegated child, a one-shot) is never
    used."""
    if origin != "turn-end":
        return False
    if agent.platform in ("cron", "subagent") or agent._delegate_depth > 0:
        return True
    from agent.oneshot_footprint import agent_is_oneshot

    return agent_is_oneshot(agent)  # ``chat -q``: the agent is released right after the reply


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


class PreparedCompaction:
    """Prepared-summary state owned by one ``ContextCompressor``."""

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
        _record("taken_over")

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
        entry = _from_saved_row(row)
        if entry is None:
            miss: Optional[_Miss] = _Miss("shape_changed", "saved summary unreadable")
        elif entry.session_id != session_id:
            miss = _Miss("other_session", "saved for another session")  # a rotation copied the parent's row
        else:
            miss = None
        with self._lock:
            if miss is None and (self._entry is not None or self._pending is not None):
                miss = _Miss("superseded", "a newer summary is held")
            if miss is None:
                self._entry, self._unchecked, self._saved = entry, True, True
        if miss is not None or entry is None:
            _write(self._row, None)
            _record("discarded", reason=miss.code if miss is not None else "none", origin="restored")
            logger.info("prepared compaction: saved summary dropped session=%s reason=%s", session_id, miss)
            return
        logger.info(
            "prepared compaction: restored session=%s window=%d-%d", session_id, entry.compress_start,
            entry.compress_end,
        )

    def revalidate(self) -> None:
        """The live transcript was cut back on this agent (/undo, /retry, /rewind): check the held candidate
        against it at the next ``maybe_prepare``, as a restored one is. Plans nothing until then."""
        self._unchecked = True

    def _check_held(self, compressor: Any, messages: list[dict[str, Any]]) -> None:
        """Drop the held candidate (a completed summary or a running pass) when the live transcript no longer
        matches the window it covers (rewound, branched, edited), so a new pass can be prepared instead of
        waiting for a compaction to refuse it and summarise inline. A running pass is cancelled."""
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

    def has_running_pass(self) -> bool:
        """Fast read-only check before planning a window: True only while an active pass
        is running and no completed summary is ready to splice yet."""
        if self._needs_provider_context:
            return False
        with self._lock:
            entry, pending = self._entry, self._pending
        return (
            entry is None
            and pending is not None
            and not pending.done.is_set()
            and not pending.cancelled.is_set()
        )

    def matching_running_pass(
        self, messages: list[dict[str, Any]], session_id: str, start: int, route: Optional[str] = None,
    ) -> Optional[_PendingPass]:
        """Peek at the session's running pass without consuming it."""
        if self._needs_provider_context or not session_id:
            return None
        with self._lock:
            entry, pending = self._entry, self._pending
        if entry is not None or pending is None:
            return None
        if pending.done.is_set() or pending.cancelled.is_set():
            return None
        return None if _mismatch(pending.window, messages, session_id, start, route) else pending

    def is_pass_running(self, pending: _PendingPass) -> bool:
        """True only while *pending* is still the active, uncompleted, uncancelled pass."""
        with self._lock:
            return (
                self._pending is pending
                and not pending.done.is_set()
                and not pending.cancelled.is_set()
            )

    def _held(self) -> Optional[_Window]:
        with self._lock:
            return self._entry or (self._pending.window if self._pending is not None else None)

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
        self, messages: list[dict[str, Any]], session_id: str, route: str, tokens: int = 0,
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
        self, messages: list[dict[str, Any]], session_id: str, start: int, *, eligible: bool,
    ) -> Optional[PreparedSummary]:
        """The text summary ``compress()`` splices, under the rules of ``_take``; a held checkpoint is dropped."""
        taken = self._take(messages, session_id, start, eligible=eligible, route=None)
        return taken if isinstance(taken, PreparedSummary) else None

    def _take(
        self, messages: list[dict[str, Any]], session_id: str, start: int, *, eligible: bool, route: Optional[str],
    ) -> Optional[_Prepared]:
        """The completed candidate when it still covers the same messages after ``compress()``'s head, else
        what a running pass whose window does publishes while this compaction waits for it, else None. A hit stays available until commit."""
        with self._lock:
            entry, pending = self._entry, self._pending
            boundaries = self._boundaries
        reason = None if eligible else _Miss(
            "provider_context" if self._needs_provider_context else "fresh_required", "fresh summary required",
        )
        if reason is None and entry is not None:
            reason = _mismatch(entry, messages, session_id, start, route)
        waited = None
        try:
            if eligible and (entry is None or reason is not None):
                mismatch = _mismatch(pending.window, messages, session_id, start, route) if pending else None
                if pending is not None and mismatch is None:
                    wait_started = time.monotonic()
                    with pending.clock.share_with_waiter():
                        entry, reason = self._await(pending)
                    waited = time.monotonic() - wait_started
                    if entry is None and self._boundaries != boundaries:
                        # The pass published, then a boundary dropped it before this wait read it: a discard,
                        # already counted by the boundary, not a failed pass.
                        reason = _Miss("discarded_while_waiting", "running pass discarded")
                elif entry is None:
                    reason = _Miss(
                        "running_not_fit", f"running pass does not fit ({mismatch})",
                    ) if pending is not None else _Miss("none", "no candidate")
            if reason is None and isinstance(entry, PreparedSummary):
                reason = _no_shrink(entry, messages, start)
        finally:
            with self._lock:
                code = reason.code if reason is not None else None
                if pending is not None and self._pending is pending:
                    self._pending = None
                    pending.cancel(code if code in _WAIT_CANCEL_REASONS else "superseded")
                drop = reason is not None and code not in _WAIT_CANCEL_REASONS and self._entry is not None
                if drop:
                    self._entry = self._taken = None
                retained = self._entry is not None
            if drop:
                _write(self._row, None)
        if reason is not None or entry is None:
            if entry is not None or pending is not None:
                logger.info("prepared compaction: splice miss session=%s reason=%s", session_id, reason)
                if not retained and reason.code != "discarded_while_waiting":
                    _record("discarded", reason=reason.code, wait_seconds=waited, origin=_origin(entry))
            return None
        logger.info(
            "prepared compaction: splice hit session=%s window=%d-%d", session_id, entry.compress_start,
            entry.compress_end,
        )
        taken = replace(entry, waited=waited)
        with self._lock:
            self._taken, self.spliced_attempt_id = taken, None
        return taken

    def _await(self, pending: _PendingPass) -> tuple[Optional[_Prepared], Optional[_Miss]]:
        """Wait on the compacting thread for *pending*: what it published, or None and why (the host's
        deadline, or the compression aux timeout without one; a host cancel; a discard; a failed pass).
        Meanwhile the pass's streamed progress and local prompt reading feed this thread's hooks, so the
        host's idle watchdog and deadline extension see a live summary exactly as they would inline; the
        deadline is re-read on every poll because prompt reading pushes it back."""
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
        logger.info(
            "prepared compaction: waiting for the running pass session=%s window=%d-%d",
            pending.window.session_id, pending.window.compress_start, pending.window.compress_end,
        )
        try:
            while not pending.done.wait(
                max(0.0, min(_WAIT_POLL_SECONDS, (_current_aux_stream_deadline() or fallback) - time.monotonic())),
            ):
                if pending.cancelled.is_set():
                    return None, _Miss("discarded_while_waiting", "running pass discarded")
                if cancel_check is not None and _captured_aux_cancel_requested(cancel_check):
                    return None, _Miss("host_cancelled", "host cancelled the wait")
                if time.monotonic() >= (_current_aux_stream_deadline() or fallback):
                    return None, _Miss("wait_timeout", "running pass did not finish in time")
        finally:
            pending.on_progress = pending.on_reading = None
        with self._lock:  # a discard() between the pass publishing and this wake took the entry and cancelled
            entry = self._entry
            discarded = pending.cancelled.is_set()
        if discarded:
            return None, _Miss("discarded_while_waiting", "running pass discarded")
        if entry is None or entry.identities != pending.window.identities:
            return None, _Miss("pass_failed_while_waiting", "running pass failed")
        return entry, None

    def _blocked(self, agent: Any, compressor: Any, origin: str) -> bool:
        from agent.compaction.route_plan import route_plan_for_agent

        plan = route_plan_for_agent(agent, compressor=compressor)
        if not plan.prepared_enabled:
            return True  # compression off, or another path (Codex app-server, server-side) owns compaction
        if agent._persist_disabled:
            return True  # a background-review fork of the live session
        if self._needs_provider_context or _blocked_for_platform(agent, origin):
            return True
        if (
            compressor.awaiting_real_usage_after_compression
            or compressor._fallback_compression_streak >= 2
            or ((engine := _preparing_engine(compressor)) is not None and engine._refill_watch.tripped)
        ):
            return True  # no real usage yet, summary model benched, or rapid-refill pause active
        tokens = compressor.last_prompt_tokens
        threshold = plan.threshold_tokens
        band_floor = int(threshold * (1 - PREPARE_BAND_RATIO))
        if tokens <= 0 or threshold <= 0 or tokens < band_floor:
            self._band_tokens = 0
            self._checkpoint_spent = False  # the next time the prompt gets here is another approach
            return True
        if tokens < threshold:
            self._band_tokens = tokens
        now = time.monotonic()
        return now < compressor._summary_failure_cooldown_until or now < self._retry_after

    def _plan_summary(
        self, agent: Any, compressor: Any, messages: list[dict[str, Any]],
    ) -> Optional[tuple[_Window, list[dict[str, Any]], Optional[str]]]:
        """``(window, pruned rows, focus)`` of the next text summary, or None when there is nothing to prepare."""
        working, _pruned, start, end = compressor._plan_compaction_window(messages)
        if start >= end:
            return None
        worker = _worker_copy(compressor)
        # Same handoff rehydration and window rows compress() uses (mutates only the worker).
        scan = worker._scan_window_handoffs(working, start, end, working[start:end])
        # A handoff inside the protected tail is left to compress().
        if scan.tail_start != end or not scan.turns_to_summarize:
            return None
        focus = worker._derive_auto_focus_topic(working)
        from agent.auxiliary_task_config import _get_auxiliary_task_config

        config = _get_auxiliary_task_config("compression")
        model = compressor.summary_model or config.get("model")
        pinned = any(str(v or "").strip().lower() not in ("", "auto") for v in (config.get("provider"), model))
        pinned = pinned or bool(str(config.get("base_url") or "").strip())
        follows = None if pinned and not compressor._summary_model_fallen_back else (compressor.provider, compressor.model)
        return _Window(compressor._session_id, start, end, prefix_identities(working, end, agent),
                       follows=follows), working, focus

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
            if self._ended or self._pending is not None or self._entry is not None or session_key in _sessions:
                _slots.release()
                return None
            token = self._pending = _PendingPass(window)
            token.owner, token.row = self, copy.copy(self._row)  # pin the starting handle and session across rebind
            if session_key is not None:
                _sessions[session_key] = token
        return token

    def maybe_prepare(
        self, agent: Any, compressor: Any, messages: list[dict[str, Any]], origin: str,
    ) -> Optional[threading.Thread]:
        """Start the pass when the next compaction is near and none ran yet; returns the started thread.
        Never raises."""
        token: Optional[_PendingPass] = None
        sent, self._sent = self._sent, None
        try:
            if self._blocked(agent, compressor, origin):
                return None
            self.restore(compressor)
            if self._unchecked:
                self._check_held(compressor, messages)
            route = _checkpoint_route(agent)
            held = self._held()
            if held is not None:
                if held.route == route:
                    return None  # one summary per compaction: later messages join the tail at the splice
                self.discard("the chat moved to another model, instructions or tools", "superseded")
            # Profile and secret scope ride the contextvars into the pass.
            from agent.memory_provider import spawn_context_thread

            if route is not None:
                from agent.compaction.modes.native import checkpoint_ahead

                request = None if self._checkpoint_spent else checkpoint_ahead(agent, messages, sent)
                if request is None:
                    return None
                end = request.covered + 1  # with the assistant row the checkpoint goes on
                window = _Window(compressor._session_id, 0, end, prefix_identities(messages, end, agent), route=route)
                token = self._claim(window, origin)
                if token is None:
                    return None
                self._checkpoint_spent = True
                thread = spawn_context_thread(
                    self._run_checkpoint_pass, name="compaction-prepare", args=(request, token, origin))
            else:
                plan = self._plan_summary(agent, compressor, messages)
                token = self._claim(plan[0], origin) if plan is not None else None
                if plan is None or token is None:
                    return None
                (window, working, focus), start = plan, token.window.compress_start
                # The summariser sees ORIGINAL rows and writes nothing: the splicing compaction
                # archives what it replaces once its summary is adopted (summarize first, archive after).
                from agent.compaction.attempt import summary_view

                end = window.compress_end
                source = summary_view(working, compressor._drop_blank_echoes(messages), start, end)
                worker = _worker_copy(compressor)  # the gating scan mutated the first copy
                turns = worker._scan_window_handoffs(source, start, end, source[start:end]).turns_to_summarize
                thread = spawn_context_thread(
                    self._run_pass, name="compaction-prepare",
                    args=(worker, copy.deepcopy(turns), focus, token, origin),
                )
            thread.start()
            _record("pass_started", origin=origin)
            return thread
        except Exception:
            if token is not None:
                with self._lock:
                    token.owner._pending = None
                    token.unregister()
                token.done.set()
                _slots.release()
            logger.debug("prepared compaction: maybe_prepare failed", exc_info=True)
            _record("internal_error", origin=origin, failure_class="exception")
            return None

    def _run_pass(
        self, worker: Any, turns: list[dict[str, Any]], focus: Optional[str], token: _PendingPass, origin: str,
    ) -> None:
        """Write the text summary of *turns* on *worker*."""

        def summarize() -> _Prepared:
            from agent.compaction.modes.summary_call_state import SummaryCallState, summary_failure_class

            window, summary = token.window, worker._generate_summary(turns, focus_topic=focus)
            if not summary:
                raise _PassFailed(
                    worker._last_summary_error or "summariser returned nothing", summary_failure_class(worker),
                    worker._summary_failure_cooldown_until,
                )
            telemetry = worker._active_compression_telemetry or {}
            return PreparedSummary(
                window.session_id, window.compress_start, window.compress_end, window.identities,
                summary, worker._previous_summary,
                call_state=SummaryCallState.of(worker),
                telemetry={key: telemetry.get(key) for key in _SUMMARY_CALL_TELEMETRY},
            )

        self._publish(summarize, token, origin, f"turns={len(turns)}")

    def _run_checkpoint_pass(self, request: Any, token: _PendingPass, origin: str) -> None:
        """Ask the server for the checkpoint *request* (``native.CheckpointRequest``) describes."""

        def ask() -> _Prepared:
            window = token.window
            try:
                items = request.send_background()
            except Exception as exc:  # health: allow BLE001 -- whatever refused it, compaction asks again inline
                raise _PassFailed(f"{type(exc).__name__}: {exc}", "exception") from exc
            if not items:
                raise _PassFailed("the server returned no checkpoint", "exception")
            return PreparedCheckpoint(
                window.session_id, window.compress_start, window.compress_end, window.identities,
                items=tuple(items), route=window.route,
            )

        self._publish(ask, token, origin, "server checkpoint")

    def _publish(self, produce: Callable[[], _Prepared], token: _PendingPass, origin: str, what: str) -> None:
        """Run *produce* on this thread under the pass's cancel, clock and progress hooks and publish what it
        returns, unless the pass was cancelled or overtaken meanwhile."""
        from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection, aux_progress_hook
        from agent.local_prompt_progress import prompt_reading_hook
        from agent.thread_scoped_output import thread_scoped_silence

        window = token.window
        entry: Optional[_Prepared] = None
        saved = False
        event, failure_class = "pass_cancelled", None  # a published summary records pass_completed instead
        started, retry_after = time.monotonic(), 0.0
        try:
            logger.info(
                "prepared compaction: pass started session=%s origin=%s window=%d-%d %s",
                window.session_id, origin, window.compress_start, window.compress_end, what,
            )
            failed: Optional[_PassFailed] = None
            with (
                thread_scoped_silence(), aux_interrupt_protection(cancel_event=token.cancelled),
                token.clock.bind(), aux_progress_hook(token.touch), prompt_reading_hook(token.read),
            ):
                try:
                    if not token.cancelled.is_set():
                        entry = produce()
                except _PassFailed as exc:
                    failed, retry_after = exc, exc.retry_after
            with _handoffs:
                token.writing = entry is not None and not token.cancelled.is_set()
            if token.cancelled.is_set():
                entry = None
                logger.info("prepared compaction: pass cancelled session=%s after %.1fs (%s)", window.session_id,
                            time.monotonic() - started, token.cancel_reason)
            elif failed is None:
                saved = _write(token.row, entry)
                logger.info("prepared compaction: pass completed session=%s window=%d-%d in %.1fs",
                            window.session_id, window.compress_start, window.compress_end, time.monotonic() - started)
            else:
                logger.warning("prepared compaction: pass failed session=%s after %.1fs: %s", window.session_id,
                               time.monotonic() - started, failed)
                event, failure_class = "pass_failed", failed.failure_class
        except AuxiliaryExplicitCancellation:
            # The closed stream raises a BaseException; it must not reach the thread's excepthook (stderr).
            logger.info("prepared compaction: pass cancelled session=%s after %.1fs (%s)", window.session_id,
                            time.monotonic() - started, token.cancel_reason)
        except Exception:
            logger.warning("prepared compaction: pass crashed session=%s", window.session_id, exc_info=True)
            event, failure_class = "internal_error", "exception"
        finally:
            with _handoffs:
                owner = token.owner
                if owner._pending is token:
                    owner._pending = None
                    if entry is not None and not token.cancelled.is_set():
                        if owner is not self and isinstance(entry, PreparedSummary) and entry.call_state:
                            # Taken over: the new agent keeps its own summary model, but still says that one failed.
                            state = {name: value for name, value in entry.call_state.items() if name != "summary_model"}
                            entry = replace(entry, call_state=state)
                        event, owner._entry, owner._saved = "pass_completed", entry, saved
                    else:
                        owner._retry_after = max(retry_after, time.monotonic() + _FAILED_PASS_BACKOFF_SECONDS)
                undo = saved and token.cancelled.is_set()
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
            _record(
                event, origin=origin, reason=token.cancel_reason if event == "pass_cancelled" else None,
                failure_class=failure_class,
            )


def note_main_request(agent: Any, api_kwargs: dict[str, Any], rows: int) -> None:
    """Keep the chat's outgoing request, which carries its first *rows* messages, until the next pass hook: a
    checkpoint is asked for with exactly these bytes, so the server reads them from its prompt cache."""
    _, state = _agent_prepared(agent)
    if state is not None and agent.api_mode == "codex_responses":
        state._sent = (api_kwargs, rows)


def stop_checkpoint_for_agent(agent: Any) -> None:
    """The user pressed Stop on *agent*'s turn."""
    compressor, state = _agent_prepared(agent)
    if state is not None:
        state.acquire_left(compressor)
        state.stop_checkpoint_pass()


def release_clients_for_agent(agent: Any) -> None:
    """Soft release: the registry already owns the pass, even if eviction preceded its start."""
    compressor, state = _agent_prepared(agent)
    if state is None:
        return
    with _handoffs:
        if state._pending is not None and _key(compressor._persistence, compressor._session_id) is not None:
            compressor.prepared_compaction = PreparedCompaction()
        else:
            state.discard("agent released", "agent_released")
            return
    logger.info("prepared compaction: left session=%s", compressor._session_id)
    _record("left")


def release_for_agent(agent: Any, *, end_session: bool = False) -> None:
    """Close the stream and release the in-memory copy. Finished work is already durable."""
    _, prepared = _agent_prepared(agent)
    if prepared is not None:
        with _handoffs:
            prepared._ended |= end_session  # a mid-turn eviction can precede the turn-end pass
            prepared.discard("agent released", "agent_released")


def revalidate_for_agent(agent: Any) -> None:
    """*agent*'s transcript was cut back in place (it keeps serving the session): its held summary or running
    pass is checked against the cut transcript at the next pass hook."""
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
    state = _prepared_state(compressor)
    # The live built-in compressor (``_record_summary_success`` below is its own), which sets this in ``__init__``.
    telemetry = compressor._active_compression_telemetry
    if state is not None:
        with state._lock:
            state.spliced_attempt_id = telemetry.get("attempt_id") if isinstance(telemetry, dict) else None
    compressor._record_summary_success(prepared.body)
    if not prepared.restored:  # a pre-update pass recorded a dict: apply_call_state reads both
        from agent.compaction.modes.summary_call_state import apply_call_state
        apply_call_state(compressor, prepared.call_state)
    if isinstance(telemetry, dict):
        telemetry.update({key: value for key, value in prepared.telemetry.items() if value is not None})
        telemetry["prepared_summary"] = True


def maybe_prepare(agent: Any, messages: list[dict[str, Any]], *, origin: str) -> Optional[threading.Thread]:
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
