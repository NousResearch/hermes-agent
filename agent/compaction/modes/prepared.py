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

State is per compressor. A completed summary outlives its agent: when the chat
closes (the agent is released or evicted, the session ends, the user switches
to another chat, or the compressor is rebound to another id) it is saved on the session row (``SAVED_SUMMARY_KEY`` in its
``model_config``), and the next agent of that session loads it once, deleting the
row, as a ready candidate under the same splice rules (fit checks run against
the transcript it is restored into). A rewind that keeps the agent (the CLI's /undo, /retry and /rewind)
has the held summary or running pass checked the same way at the next pass hook: one that covers cut
messages is dropped there, so a fresh pass can be prepared instead of the next compaction refusing the
stale one and summarising inline. A running pass is cancelled at close. /new
and /reset discard it and delete any saved copy. Manual, focus,
overflow-recovery and memory-provider-context compactions always summarise
fresh; the first compaction that needs provider context stops further passes
for the agent, since every later one would need it too. A failed pass backs off
further passes but never touches the live compressor's cooldown or failure
state; a pass that recovered on the main model hands that fallback to the live
compressor on a splice, as an inline summary would.

Only the standard library is imported at module level: every first-party dependency is imported inside the
function that uses it, so a process that outlived ``hermes update`` can load this module through an old path's
shim beside older cached copies of those owners. Process-wide state (the pass slots and the classes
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
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional, Protocol, runtime_checkable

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
# Compressor state a summary call leaves behind besides the summary: the main-model fallback after a
# failed summary model and the warning it raises (the next compaction tries the summary model again,
# inline or prepared alike). A splice adopts the pass's.
_SUMMARY_CALL_STATE = (
    "summary_model", "_last_aux_model_failure_error", "_last_aux_model_failure_model", "_last_aux_resolved_model",
)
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

# Per message: (structure, durable uid or None, text digest).
_Identity = tuple[str, Optional[str], str]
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
    identities: tuple[_Identity, ...]  # one per message of ``messages[:compress_end]``


@dataclass(frozen=True)
class PreparedSummary(_Window):
    summary: str  # prefixed handoff text, exactly as ``_generate_summary`` returns it
    body: str  # bare body the next compaction extends iteratively
    call_state: dict[str, Any] = field(default_factory=dict, compare=False)  # _SUMMARY_CALL_STATE after the pass
    telemetry: dict[str, Any] = field(default_factory=dict, compare=False)  # _SUMMARY_CALL_TELEMETRY of the pass
    waited: Optional[float] = field(default=None, compare=False)  # seconds the taking compaction waited on the pass
    restored: bool = field(default=False, compare=False)  # loaded from the session row a closed agent saved it on


class _PendingPass:
    """The one running pass allowed to publish: its planned window, completion and cancel events, and
    the progress and prompt-reading hooks of a compaction waiting on it."""

    def __init__(self, window: _Window) -> None:
        from agent.compaction.persistence.locks import CompressionClock

        self.window = window
        self.clock = CompressionClock(time.monotonic)
        self.done = threading.Event()
        # Set once nothing can use the pass any more; its summary stream is closed (the aux hard-cancel path).
        self.cancelled = threading.Event()
        self.cancel_reason = "superseded"  # set by whoever cancels first; the pass records it
        self.on_progress: Optional[Callable[[], None]] = None
        self.on_reading: Optional[Callable[[float], None]] = None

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


def prefix_identities(messages: list[dict[str, Any]], end: int) -> tuple[_Identity, ...]:
    """Identity of each message in ``messages[:end]``."""
    return tuple(_message_identity(msg) for msg in messages[:end])


@runtime_checkable
class _CompressorOwner(Protocol):
    """An agent that owns a context engine. The release/save/forget hooks and ``hand_over`` are also handed
    ``None`` or the gateway agent cache's pending sentinel (no agent yet), which own none."""

    context_compressor: Any


def _prepared_state(compressor: Any) -> Any:
    """The ``prepared_compaction`` slot of an engine that can prepare (``PreparedEngine``), else None."""
    from agent.compaction.protocols import PreparedEngine

    return compressor.prepared_compaction if isinstance(compressor, PreparedEngine) else None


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
    if not isinstance(prepared, PreparedCompaction) or not prepared.has_running_pass():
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
    pending = _matching_running_pass(compressor, prepared, messages, session_id) if fits else None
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


def _matching_running_pass(
    compressor: Any, prepared: PreparedCompaction, messages: list[dict[str, Any]], session_id: str,
) -> Optional[_PendingPass]:
    """The running pass whose window still splices into *messages* at the tail cut compress() would take."""
    from agent.compaction.protocols import PreparedEngine

    engine = compressor if isinstance(compressor, PreparedEngine) else None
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


def _mismatch(window: _Window, messages: list[dict[str, Any]], session_id: str, start: int) -> Optional[_Miss]:
    """Why *window* cannot splice into ``messages`` with the head ending at ``start``, or None. The fresh tail
    cut is not consulted: the candidate's boundary is where the tail starts (one summary, never redone)."""
    if window.session_id != session_id:
        return _Miss("other_session", "another session")
    if window.compress_start != start:
        return _Miss("head_moved", f"head moved ({window.compress_start} -> {start})")
    if window.compress_end > len(messages):
        return _Miss("transcript_shorter", "transcript shorter than the prepared window")
    if len(window.identities) != window.compress_end:
        return _Miss("shape_changed", "prepared window does not identify every message it covers")
    for idx, ((structure, uid, digest), msg) in enumerate(zip(window.identities, messages)):
        now_structure, now_uid, now_digest = _message_identity(msg)
        if now_structure != structure:
            return _Miss("shape_changed", f"message {idx} changed shape")
        if uid and now_uid and uid != now_uid:
            return _Miss("rewound", f"message {idx} is a different message (rewound or branched)")
        # A uid names the row, not its text: an edit under the same uid leaves the summary describing old
        # text. Tool results carry no digest, so stubbing or pruning a result body stays a match.
        if digest != now_digest:
            return _Miss("text_changed", f"message {idx} text changed since the summary was written")
    return None


def _origin(entry: Optional[PreparedSummary]) -> Optional[str]:
    """The ``origin`` a compaction-side event of *entry* records: ``restored`` for a summary a closed chat saved."""
    return "restored" if entry is not None and entry.restored else None


def _saved_row(entry: PreparedSummary) -> dict[str, Any]:
    """*entry* as the JSON object saved on the session row. The pass's per-call summary state (the summary model it
    fell back to, its aux failure) is the closed agent's and is not saved: the next agent resolves its own."""
    return {
        "version": _SAVED_VERSION, "session_id": entry.session_id, "compress_start": entry.compress_start,
        "compress_end": entry.compress_end, "identities": [list(identity) for identity in entry.identities],
        "summary": entry.summary, "body": entry.body, "telemetry": entry.telemetry,
    }


def _from_saved_row(row: Any) -> Optional[PreparedSummary]:
    """The summary a saved row holds, or None for a row this version cannot read."""
    try:
        if row.get("version") != _SAVED_VERSION:
            return None
        identities = tuple((str(s), None if u is None else str(u), str(d)) for s, u, d in row["identities"])
        start, end = int(row["compress_start"]), int(row["compress_end"])
        # Every message of the window needs its identity: _mismatch zips identities against the live
        # transcript, so a short list would vouch only for the messages it covers.
        if not 0 <= start < end or len(identities) != end:
            return None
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
    worker._session_db = None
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


class PreparedCompaction:
    """Prepared-summary state owned by one ``ContextCompressor``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entry: Optional[PreparedSummary] = None
        self._pending: Optional[_PendingPass] = None  # the one pass allowed to publish
        self._retry_after = 0.0  # monotonic; set by a failed pass
        # Set by the first compaction that needed memory-provider context; such compactions summarise fresh.
        self._needs_provider_context = False
        self._busy_window: Optional[tuple[str, int, int]] = None  # last window the slot cap refused (counted once)
        self._taken: Optional[PreparedSummary] = None  # handed to compress(), not yet spliced by adopt()
        # The attempt that spliced the last summary. Lives here, not on the compressor, because a pre-commit
        # cancel restores the compressor's attempt telemetry (and its prepared_summary flag) before the
        # attempt record is emitted.
        self.spliced_attempt_id: Optional[str] = None
        self._boundaries = 0  # discard() calls that dropped something; a wait that spans one was discarded
        self._restored_for: Optional[str] = None  # the session whose saved summary was looked up
        # The held candidate is not yet checked against the live transcript: it was restored from the
        # session row, or held across a rewind on this agent (revalidate()).
        self._unchecked = False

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
        with self._lock:
            entry, pending, self._entry, self._pending = self._entry, self._pending, None, None
            if pending is not None:
                pending.cancel(code)  # under the lock: the pass reads its cancel reason after it
            if entry is not None or pending is not None:
                self._boundaries += 1
        if entry is not None or pending is not None:
            _record("discarded", reason=code, origin=_origin(entry))
        dropped = entry or (pending.window if pending is not None else None)
        if dropped is not None:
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
        if entry is not None and compressor._durable_write(
            "patch_session_model_config", "prepared summary", {SAVED_SUMMARY_KEY: _saved_row(entry)},
        ):
            self._restored_for = None  # should this state serve the session again, it reloads the row
            _record("saved", reason=code, origin=_origin(entry))
            logger.info(
                "prepared compaction: saved session=%s window=%d-%d reason=%s", session_id, entry.compress_start,
                entry.compress_end, reason,
            )
        elif entry is not None:
            with self._lock:
                self._entry = entry  # discard() below counts it
        self.discard(reason, code)

    def forget(self, compressor: Any) -> None:
        """/new or /reset: the user ended the chat, so its summary is dropped and its saved copy deleted."""
        self.discard("user reset", "user_reset")
        session_id = compressor._session_id
        if session_id:
            self._restored_for = session_id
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
                self._entry, self._unchecked = entry, True
        if miss is not None or entry is None:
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
        with self._lock:
            entry, pending = self._entry, self._pending
        window = entry if entry is not None else (pending.window if pending is not None else None)
        if window is None:
            return
        working = compressor._plan_compaction_window(messages)[0]
        miss = _mismatch(window, working, compressor._session_id, window.compress_start)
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
        self, messages: list[dict[str, Any]], session_id: str, start: int,
    ) -> Optional[_PendingPass]:
        """Read-only peek: return the actively running pass when it matches *messages* at
        planned *start* and no completed summary is ready to splice yet. Never clears
        ``_entry`` or cancels ``_pending``."""
        if self._needs_provider_context or not session_id:
            return None
        with self._lock:
            entry, pending = self._entry, self._pending
        if entry is not None or pending is None:
            return None
        if pending.done.is_set() or pending.cancelled.is_set():
            return None
        if _mismatch(pending.window, messages, session_id, start) is not None:
            return None
        return pending

    def is_pass_running(self, pending: _PendingPass) -> bool:
        """True only while *pending* is still the active, uncompleted, uncancelled pass."""
        with self._lock:
            return (
                self._pending is pending
                and not pending.done.is_set()
                and not pending.cancelled.is_set()
            )

    def take(
        self, messages: list[dict[str, Any]], session_id: str, start: int, *, eligible: bool,
    ) -> Optional[PreparedSummary]:
        """The completed candidate when it still covers the same messages after ``compress()``'s head, else
        what a running pass whose window does publishes while this compaction waits for it, else None. Either way the state is
        cleared and a running pass is cancelled: this compaction consumes or supersedes it."""
        self._count_unspliced()
        with self._lock:
            entry, pending = self._entry, self._pending
            self._entry = None
            boundaries = self._boundaries
        reason = None if eligible else _Miss(
            "provider_context" if self._needs_provider_context else "fresh_required", "fresh summary required",
        )
        if reason is None and entry is not None:
            reason = _mismatch(entry, messages, session_id, start)
        waited = None
        try:
            if eligible and (entry is None or reason is not None):
                if pending is not None and _mismatch(pending.window, messages, session_id, start) is None:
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
                        "running_not_fit", "running pass does not fit",
                    ) if pending is not None else _Miss("none", "no candidate")
            if reason is None and entry is not None:
                reason = _no_shrink(entry, messages, start)
        finally:
            with self._lock:
                if self._pending is pending:
                    self._pending = None
                # A pass that published after the snapshot above planned on the pre-compaction transcript.
                self._entry = None
                if pending is not None:
                    # Done already, or superseded: stop paying for it.
                    code = reason.code if reason is not None else None
                    pending.cancel(code if code in _WAIT_CANCEL_REASONS else "superseded")
        if reason is not None or entry is None:
            if entry is not None or pending is not None:
                logger.info("prepared compaction: splice miss session=%s reason=%s", session_id, reason)
                if reason.code != "discarded_while_waiting":  # the discard() that woke the wait counted it
                    _record("discarded", reason=reason.code, wait_seconds=waited, origin=_origin(entry))
            return None
        logger.info(
            "prepared compaction: splice hit session=%s window=%d-%d", session_id, entry.compress_start,
            entry.compress_end,
        )
        taken = replace(entry, waited=waited)  # counted as used once adopt() splices it
        with self._lock:
            self._taken = taken
        return taken

    def _await(self, pending: _PendingPass) -> tuple[Optional[PreparedSummary], Optional[_Miss]]:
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
            entry, self._entry = self._entry, None
            discarded = pending.cancelled.is_set()
        if discarded:
            return None, _Miss("discarded_while_waiting", "running pass discarded")
        if entry is None or entry.identities != pending.window.identities:
            return None, _Miss("pass_failed_while_waiting", "running pass failed")
        return entry, None

    def _blocked(self, agent: Any, compressor: Any, origin: str) -> bool:
        from agent.compaction.protocols import PreparedEngine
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
            or (isinstance(compressor, PreparedEngine) and compressor._refill_watch.tripped)
        ):
            return True  # no real usage yet, summary model benched, or rapid-refill pause active
        tokens = compressor.last_prompt_tokens
        threshold = plan.threshold_tokens
        band_floor = int(threshold * (1 - PREPARE_BAND_RATIO))
        if tokens <= 0 or threshold <= 0 or tokens < band_floor:
            return True
        now = time.monotonic()
        return now < compressor._summary_failure_cooldown_until or now < self._retry_after

    def maybe_prepare(
        self, agent: Any, compressor: Any, messages: list[dict[str, Any]], origin: str,
    ) -> Optional[threading.Thread]:
        """Start the pass when the next compaction is near and none ran yet; returns the started thread.
        Never raises."""
        token: Optional[_PendingPass] = None
        try:
            self._count_unspliced()
            if self._blocked(agent, compressor, origin):
                return None
            self.restore(compressor)
            if self._unchecked:
                self._check_held(compressor, messages)
            with self._lock:
                if self._pending is not None or self._entry is not None:
                    return None  # one summary per compaction: later messages join the tail at the splice
            working, _pruned, start, end = compressor._plan_compaction_window(messages)
            if start >= end:
                return None
            worker = _worker_copy(compressor)
            # Same handoff rehydration and window rows compress() uses (mutates only the worker).
            scan = worker._scan_window_handoffs(working, start, end, working[start:end])
            if scan.tail_start != end:
                return None  # a handoff inside the protected tail: leave it to compress()
            if not scan.turns_to_summarize:
                return None
            focus = worker._derive_auto_focus_topic(working)
            window = _Window(compressor._session_id, start, end, prefix_identities(working, end))
            # Never queue threads that retain transcripts while every slot is busy.
            if not _slots.acquire(blocking=False):
                if self._busy_window != (window.session_id, start, end):  # count refused passes, not tool batches
                    self._busy_window = (window.session_id, start, end)
                    _record("skipped_busy", origin=origin)
                return None
            with self._lock:
                if self._pending is not None or self._entry is not None:
                    _slots.release()
                    return None
                token = self._pending = _PendingPass(window)
            # The pass summarizes the window's ORIGINAL rows and writes nothing: the splicing compaction
            # archives what it replaces once its summary is adopted (summarize first, archive after).
            from agent.compaction.attempt import summary_view

            source = summary_view(working, compressor._drop_blank_echoes(messages), start, end)
            worker = _worker_copy(compressor)  # the gating scan mutated the first copy
            turns = worker._scan_window_handoffs(source, start, end, source[start:end]).turns_to_summarize
            from agent.memory_provider import spawn_context_thread

            # Profile and secret scope ride the contextvars into the pass.
            thread = spawn_context_thread(
                self._run_pass, name="compaction-prepare", args=(worker, copy.deepcopy(turns), focus, token, origin),
            )
            thread.start()
            _record("pass_started", origin=origin)
            return thread
        except Exception:
            if token is not None:
                with self._lock:
                    if self._pending is token:
                        self._pending = None
                token.done.set()
                _slots.release()
            logger.debug("prepared compaction: maybe_prepare failed", exc_info=True)
            _record("internal_error", origin=origin, failure_class="exception")
            return None

    def _run_pass(
        self, worker: Any, turns: list[dict[str, Any]], focus: Optional[str], token: _PendingPass, origin: str,
    ) -> None:
        from agent.auxiliary_client import AuxiliaryExplicitCancellation, aux_interrupt_protection, aux_progress_hook
        from agent.local_prompt_progress import prompt_reading_hook
        from agent.thread_scoped_output import thread_scoped_silence

        window = token.window
        entry: Optional[PreparedSummary] = None
        event, failure_class = "pass_cancelled", None  # a published summary records pass_completed instead
        started = time.monotonic()
        try:
            logger.info(
                "prepared compaction: pass started session=%s origin=%s window=%d-%d turns=%d",
                window.session_id, origin, window.compress_start, window.compress_end, len(turns),
            )
            with (
                thread_scoped_silence(), aux_interrupt_protection(cancel_event=token.cancelled),
                token.clock.bind(), aux_progress_hook(token.touch), prompt_reading_hook(token.read),
            ):
                summary = worker._generate_summary(turns, focus_topic=focus)
            if token.cancelled.is_set():
                logger.info("prepared compaction: pass cancelled session=%s after %.1fs (%s)", window.session_id,
                            time.monotonic() - started, token.cancel_reason)
            elif summary:
                telemetry = worker._active_compression_telemetry or {}
                entry = PreparedSummary(
                    window.session_id, window.compress_start, window.compress_end, window.identities,
                    summary, worker._previous_summary,
                    call_state=_summary_call_state(worker),
                    telemetry={key: telemetry.get(key) for key in _SUMMARY_CALL_TELEMETRY},
                )
                logger.info("prepared compaction: pass completed session=%s window=%d-%d in %.1fs",
                            window.session_id, window.compress_start, window.compress_end, time.monotonic() - started)
            else:
                logger.warning("prepared compaction: pass failed session=%s after %.1fs: %s", window.session_id,
                               time.monotonic() - started,
                               worker._last_summary_error or "summariser returned nothing")
                event, failure_class = "pass_failed", _pass_failure_class(worker)
        except AuxiliaryExplicitCancellation:
            # The closed stream raises a BaseException; it must not reach the thread's excepthook (stderr).
            logger.info("prepared compaction: pass cancelled session=%s after %.1fs (%s)", window.session_id,
                            time.monotonic() - started, token.cancel_reason)
        except Exception:
            logger.warning("prepared compaction: pass crashed session=%s", window.session_id, exc_info=True)
            event, failure_class = "internal_error", "exception"
        finally:
            with self._lock:
                if entry is not None and self._pending is token:
                    event = "pass_completed"
                if self._pending is token:
                    self._pending = None
                    if entry is not None:
                        self._entry = entry
                    else:
                        self._retry_after = max(
                            worker._summary_failure_cooldown_until, time.monotonic() + _FAILED_PASS_BACKOFF_SECONDS,
                        )
            token.done.set()
            _slots.release()
            _record(
                event, origin=origin, reason=token.cancel_reason if event == "pass_cancelled" else None,
                failure_class=failure_class,
            )


def _summary_call_state(worker: Any) -> dict[str, Any]:
    """``_SUMMARY_CALL_STATE`` of the worker copy (a ``ContextCompressor``, which sets every one in ``__init__``)."""
    return {
        "summary_model": worker.summary_model,
        "_last_aux_model_failure_error": worker._last_aux_model_failure_error,
        "_last_aux_model_failure_model": worker._last_aux_model_failure_model,
        "_last_aux_resolved_model": worker._last_aux_resolved_model,
    }


def _apply_summary_call_state(compressor: Any, call_state: dict[str, Any]) -> None:
    """Carry a pass's ``_SUMMARY_CALL_STATE`` (as ``_summary_call_state`` recorded it) onto the live compressor."""
    if "summary_model" in call_state:
        compressor.summary_model = call_state["summary_model"]
    if "_last_aux_model_failure_error" in call_state:
        compressor._last_aux_model_failure_error = call_state["_last_aux_model_failure_error"]
    if "_last_aux_model_failure_model" in call_state:
        compressor._last_aux_model_failure_model = call_state["_last_aux_model_failure_model"]
    if "_last_aux_resolved_model" in call_state:
        compressor._last_aux_resolved_model = call_state["_last_aux_resolved_model"]


def _pass_failure_class(worker: Any) -> str:
    """The class an inline attempt logs for this failed summary call: a terminal failure first."""
    from agent.compaction.context_compressor import _TERMINAL_SUMMARY_FAILURES

    terminal = next((cls for flag, cls, _ in _TERMINAL_SUMMARY_FAILURES if getattr(worker, flag, False)), None)
    return terminal or (worker._active_compression_telemetry or {}).get("failure_class") or "summary_generation_failed"


def release_for_agent(agent: Any) -> None:
    """The agent is being released (cache eviction, rewind, close): no compaction of it can splice the summary,
    so a completed one is saved for the session's next agent and a running pass is cancelled."""
    if not isinstance(agent, _CompressorOwner):
        return
    compressor = agent.context_compressor
    prepared = _prepared_state(compressor)
    if prepared is not None:
        prepared.save(compressor, "agent released", "agent_released")


def revalidate_for_agent(agent: Any) -> None:
    """*agent*'s transcript was cut back in place (it keeps serving the session): its held summary or running
    pass is checked against the cut transcript at the next pass hook."""
    if not isinstance(agent, _CompressorOwner):
        return
    compressor = agent.context_compressor
    prepared = _prepared_state(compressor)
    if prepared is not None:
        prepared.revalidate()


def save_for_agent(agent: Any) -> None:
    """A chat switch (/resume, /branch) on *agent*, before it rebinds: save the completed summary of the chat it
    leaves on that session's row, for when the user comes back."""
    if not isinstance(agent, _CompressorOwner):
        return
    compressor = agent.context_compressor
    prepared = _prepared_state(compressor)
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
    if not isinstance(agent, _CompressorOwner):
        return
    compressor = agent.context_compressor
    prepared = _prepared_state(compressor)
    if prepared is not None:
        prepared.forget(compressor)


def hand_over(source: Any, target: Any) -> None:
    """A detached compaction of the same session (gateway hygiene) takes over what the live agent *source*
    prepared: *target*'s compressor gets the state, a running pass included, so its compaction splices or
    waits for it under the rules of ``take``, and *target*'s release (not *source*'s eviction) discards
    what is left. *source* keeps empty state. A no-op unless both compressors have prepared state."""
    from agent.compaction.protocols import PreparedEngine

    if not isinstance(source, _CompressorOwner) or not isinstance(target, _CompressorOwner):
        return
    live, detached = source.context_compressor, target.context_compressor
    if not isinstance(live, PreparedEngine) or not isinstance(detached, PreparedEngine):
        return
    state = live.prepared_compaction
    if state is None or detached.prepared_compaction is None:
        return
    detached.prepared_compaction, live.prepared_compaction = state, PreparedCompaction()


def adopt(compressor: Any, prepared: PreparedSummary) -> None:
    """Leave the live compressor as the inline summary call would have: the summary is the iterative base,
    failure state cleared, the pass's main-model fallback (if any) carried over, its call in the telemetry. A
    restored summary's pass ran on another agent, so its per-call state is never applied here."""
    state = _prepared_state(compressor)
    # The live built-in compressor (``_record_summary_success`` below is its own), which sets this in ``__init__``.
    telemetry = compressor._active_compression_telemetry
    if state is not None:
        with state._lock:
            if state._taken is prepared:
                state._taken = None
            state.spliced_attempt_id = telemetry.get("attempt_id") if isinstance(telemetry, dict) else None
    compressor._record_summary_success(prepared.body)
    if not prepared.restored:
        _apply_summary_call_state(compressor, prepared.call_state)
    if isinstance(telemetry, dict):
        telemetry.update({key: value for key, value in prepared.telemetry.items() if value is not None})
        telemetry["prepared_summary"] = True
    _record("used", reason="aux_fallback_main" if prepared.telemetry.get("fallback_used") else None,
            wait_seconds=prepared.waited, origin=_origin(prepared))


def maybe_prepare(agent: Any, messages: list[dict[str, Any]], *, origin: str) -> Optional[threading.Thread]:
    """Turn-loop hook; a no-op unless ``compression.prepare_ahead`` gave the compressor state."""
    if not isinstance(agent, _CompressorOwner):
        return None
    compressor = agent.context_compressor
    state = _prepared_state(compressor)
    if state is None:
        return None
    compressor.adopt_main_credential(agent)  # the worker copy summarizes with the key the agent sends now (#138469)
    return state.maybe_prepare(agent, compressor, messages, origin)


# Reuse pre-update class identities when an open process loaded an earlier path of this module before
# ``hermes update`` so ``isinstance(..., PreparedCompaction | _PendingPass)`` checks in newly-loaded
# turn helpers still recognize instances built before the update.
PreparedCompaction = _prior_owned("PreparedCompaction", type) or PreparedCompaction  # type: ignore[misc]
_PendingPass = _prior_owned("_PendingPass", type) or _PendingPass  # type: ignore[misc]
