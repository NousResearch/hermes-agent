"""Tool-call execution: sequential and concurrent dispatch, extracted from AIAgent.

Functions take the parent ``AIAgent`` first; ``run_agent`` keeps thin wrappers and is
reached lazily via ``_ra()`` so ``run_agent._set_interrupt`` patches still work. Every
call's identity travels as a ``_ToolCallRef``; both executors end in the same
observe → commit → project pipeline so the tool-result wire shape is produced once.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import importlib
import json
from pathlib import Path
import logging
import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.display import (
    KawaiiSpinner,
    build_tool_preview as _build_tool_preview,
    build_tool_label as _build_tool_label,
    get_cute_tool_message as _get_cute_tool_message_impl,
    get_tool_emoji as _get_tool_emoji,
    tool_row_emoji as _tool_row_emoji,
    redact_tool_args_for_display as _redact_tool_args_for_display,
    _detect_tool_failure,
)
from agent.interrupt_control import _REASON_USER_INTERRUPT, cancellation_cause, cancellation_metadata, interrupt_skip_wording
from session_rules.turns import coalesce_tool_call_id
from agent.onboarding import observe_tool_result as observe_onboarding_result
from agent import plugin_live_notes, session_worktrees
from agent import turn_tool_tally
from agent.lsp import deferred as lsp_deferred
from agent.prompt_cache_scope import conversation_id
from agent.inline_tool_executors import (
    INLINE_TOOL_EXECUTORS, InlineToolContext, apply_transform_tool_result,
    emit_on_tool_start, emit_terminal_post_tool_call, is_context_engine_tool,
    is_memory_provider_tool, resolve_invoke_tool_executor, tool_hook_ids,
)
from agent.interpreter_shutdown import interpreter_shutting_down
from agent.message_metadata import stamp_data_use, tag_turn_row
from agent.session_persistence import sync_rewritten_tool_rows
from agent.tool_batch_publication import ConcurrentBatchLanding
from agent.tool_dispatch_evidence import DISPATCH_INTERRUPTED, refuse_unrecorded_dispatch
from agent.tool_dispatch_helpers import (
    _NEVER_PARALLEL_TOOLS, _TerminalPostClaim, _blocked_tool_result, _bound_post_claim, _is_destructive_command,
    _release_post_claim, _append_subdir_hint_to_multimodal, _plan_tool_batch_segments, _pruned_arguments_block,
    make_tool_result_message, untrusted_bridge_entry,
)
from session_rules.turns import _is_multimodal_tool_result, _multimodal_text_summary
from terminal_backends.lifecycle import get_active_env
from tools.connectors.dispatch_facts import DispatchFacts, collect_dispatch_facts
from tools.context import propagate_context_to_thread
from tools.results import (
    result_environment,
    maybe_persist_tool_result,
    enforce_turn_budget,
    extract_persisted_path,
)
from tools.results import BudgetConfig, DEFAULT_BUDGET, budget_for_context_window
from hermes_cli.observability.shared_metrics_efficiency import note_tool_result, record_tool_batch


def _noop_release_skill_view(*_args: Any, **_kwargs: Any) -> None:
    return None


# v0.23.3 and earlier gateways cache tools.skills_tool_dedup at boot without these helpers.
_skills_tool_dedup = importlib.import_module("tools.skills_tool_dedup")
release_replaced_skill_view = getattr(_skills_tool_dedup, "release_replaced_skill_view", _noop_release_skill_view)
release_replaced_skill_views = getattr(_skills_tool_dedup, "release_replaced_skill_views", _noop_release_skill_view)

# A tool result this large (raw stdout, file dumps) is the biggest allocation a turn ever drops.
# The commit only flags it: the string is still referenced by the publish frames here, so the
# trim runs once the whole batch has unwound (AIAgent._execute_tool_calls) (#70684).
_LARGE_TOOL_RESULT_TRIM_CHARS = 1_000_000

logger = logging.getLogger(__name__)


_pairing_tool_call_id = coalesce_tool_call_id  # canonical id used by the persisted assistant message


def _tc_name(tool_call: Any) -> str:
    return getattr(getattr(tool_call, "function", None), "name", "") or "tool"


def _record_persisted_path_for_stub(agent, tool_call_id: str, function_result) -> None:
    """Record the spillover file path so a later result-reference stub can't dangle (best-effort)."""
    try:
        candidates = [function_result] if isinstance(function_result, str) else [
            function_result.get("text_summary"),
            *(p.get("text") for p in function_result.get("content") or [] if isinstance(p, dict)),
        ] if _is_multimodal_tool_result(function_result) else []
        path = next((p for p in map(extract_persisted_path, candidates) if p), None)
        if path:
            agent._tool_guardrails.record_persisted_result(tool_call_id, path)
    except Exception as exc:
        logger.debug("persisted-path record for result stub failed: %s", exc)


def _ensure_file_checkpoint(agent, function_name: str, function_args: dict, effective_task_id: str) -> None:
    """Checkpoint the same workspace path that the file tool will mutate, resolved the way
    file tools do (against the task's live cwd, which differs from the process cwd in Docker)."""
    file_path = function_args.get("path", "")
    if not file_path:
        return
    from agent.file_safety import is_nt_namespace_path
    from terminal_backends.workspace_paths import _resolve_path_for_task, container_backend_for_task

    if container_backend_for_task(effective_task_id or "default") is not None:
        return  # container paths: nothing to checkpoint on the host

    # Resolving an NT-namespace path is itself the NTLM-leak trigger; leave the
    # tool's raw-string guard to refuse it without a checkpoint stat.
    if is_nt_namespace_path(file_path):
        return
    resolved_path = _resolve_path_for_task(file_path, effective_task_id or "default")
    agent._checkpoint_mgr.ensure_checkpoint(
        agent._checkpoint_mgr.get_working_dir_for_path(str(resolved_path)), f"before {function_name}",
    )


def _budget_for_agent(agent) -> BudgetConfig:
    """Tool-result BudgetConfig scaled to the agent's context window. Unknown length goes
    through ``budget_for_context_window(None)`` (not DEFAULT_BUDGET) so the MCP threshold
    override still applies.

    Large-context models keep the historical 100K/200K char defaults; small models (e.g. a 65K-token local
    model switched into mid-session) get a budget proportional to their window so a single large tool result
    can't push the request past the model's limit (#23767). Falls back to the default budget when the
    context length isn't resolvable.
    """
    try:
        ctx = getattr(getattr(agent, "context_compressor", None), "context_length", None)
        return budget_for_context_window(int(ctx) if ctx else None)
    except Exception:
        return DEFAULT_BUDGET

_MAX_TOOL_WORKERS = 8  # concurrent worker threads per batch
_DEFAULT_IMAGE_PARALLEL_REQUESTS = 4
# Generous: slow-but-valid tool work must never be preempted by the batch guard.
_DEFAULT_CONCURRENT_TOOL_TIMEOUT_S = 420.0
# Long enough for an approval round-trip, short enough that one wedged dispatch can't starve the batch.
_START_ORDER_GATE_TIMEOUT_S = 120.0
# Fallback only; the effective bound derives from approvals.timeout (_authorization_gate_lock_timeout).
_AUTHORIZATION_GATE_LOCK_TIMEOUT_S = 360.0


def _authorization_gate_lock_timeout() -> float:
    """Authorization-lock bound = ``approval.human_wait.human_wait_ceiling`` (approval timeout +
    margin, capped so it can't overflow Lock.acquire): never break serialization while a
    prompt is answerable, never let a wedged holder park workers forever. Deliberately NOT
    min()'d with the fallback so the gate never gives up early.

    Delegates to ``approval.human_wait.human_wait_ceiling`` — the same bound that clamps a human-wait window's
    deadline contribution — so the two can't drift. Long enough that serialization is never broken while a
    legitimate approval prompt is still answerable; short enough that a wedged holder (hanging
    ``pre_tool_call`` plugin, dead approval client) cannot park other workers forever (#79719). Resolved
    once per gate (per batch), so a mid-process ``approvals.timeout`` change applies from the next batch.
    """
    try:
        from approval.human_wait import human_wait_ceiling

        # human_wait_ceiling is platform-safety-capped (agent/deadline.py MAX_SAFE_TIMEOUT_S): a huge
        # approvals.timeout can no longer overflow Lock.acquire's time_t on macOS (#83220). Deliberately NOT
        # min()'d with _AUTHORIZATION_GATE_LOCK_TIMEOUT_S — the gate must never give up while a legitimate
        # approval prompt is still answerable (#79719), so a configured approvals.timeout above 360s must
        # extend the gate.
        return human_wait_ceiling()
    except Exception:
        return _AUTHORIZATION_GATE_LOCK_TIMEOUT_S


class _BatchAbandoned(BaseException):
    """Raised inside a worker when the batch was abandoned before dispatch; a BaseException
    so ``except Exception`` handlers in the middleware chain can't swallow it."""


def _parse_tool_arguments(raw_arguments: Any) -> tuple[dict, Optional[str]]:
    """Parse model-emitted arguments without repairing or coercing them."""
    try:
        arguments = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError):
        arguments = None
    if isinstance(arguments, dict):
        return arguments, None
    return {}, json.dumps(
        {"error": "Invalid tool arguments", "message": "Tool arguments must be a valid JSON object; tool was not executed."},
        ensure_ascii=False,
    )


def _resolve_concurrent_tool_timeout() -> float | None:
    """Per-batch concurrent deadline: ``timeouts.tools.concurrent_batch`` wins,
    ``HERMES_CONCURRENT_TOOL_TIMEOUT_S`` is the legacy bridge, ``0``/negative disables."""
    from agent.deadline import resolve_timeout

    return resolve_timeout(
        "tools.concurrent_batch",
        default=_DEFAULT_CONCURRENT_TOOL_TIMEOUT_S,
        env_var="HERMES_CONCURRENT_TOOL_TIMEOUT_S",
    )


def _flush_session_db_after_tool_progress(agent, messages: list, *, stage: str, ahead: tuple = ()) -> bool:
    """Flush tool-call progress to the session DB before any UI sees it (a tool side effect can kill the process
    before turn-end persistence runs). ``ahead`` rows (concurrent results that finished before an earlier call) are
    written after ``messages`` outside the live transcript; their markers make the flush skip them once they join."""
    from agent.conversation_loop import _maybe_inject_run_budget_wrapup
    from agent.turn_iteration_prep import _maybe_inject_iteration_budget_warning

    # Persist exactly the checkpoint text the next model call will see, before stamping
    # this tool result as durable. Already-written rows must never be rewritten later, so
    # an ahead-only write (the live tail is durable) leaves the notices for the next row.
    _maybe_inject_run_budget_wrapup(agent, messages)
    _maybe_inject_iteration_budget_warning(agent, messages)
    try:
        persisted = agent._flush_messages_to_session_db([*messages, *ahead] if ahead else messages) is not False
        if ahead and isinstance(getattr(agent, "_last_flushed_db_idx", None), int):  # the cursor indexes the live list
            agent._last_flushed_db_idx = min(agent._last_flushed_db_idx, len(messages))
        if not persisted:
            agent._incremental_persistence_failed = True
            # The flush recorded any classified cause; default to 'unknown' only if nothing more specific exists.
            if getattr(agent, "_last_persistence_error_cause", None) is None:
                agent._last_persistence_error_cause = "unknown"
        return persisted
    except Exception as exc:
        agent._incremental_persistence_failed = True
        from storage_errors import classify_persistence_error
        agent._last_persistence_error_cause = classify_persistence_error(exc)
        logger.warning("Incremental tool-call persistence failed after %s: %s", stage, exc)
        return False


def _image_generate_parallel_limit() -> int:
    """Configured image-generation parallelism cap (conservative: backend bursts hit rate limits)."""
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
        image_gen = cfg.get("image_gen") if isinstance(cfg, dict) else None
        value = image_gen.get("max_parallel_requests") if isinstance(image_gen, dict) else None
    except Exception:
        value = None

    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = _DEFAULT_IMAGE_PARALLEL_REQUESTS
    return max(1, min(limit, _MAX_TOOL_WORKERS))


def _max_workers_for_tool_batch(runnable_calls) -> int:
    """Return the worker cap for a concurrent tool batch."""
    if not runnable_calls:
        return 0
    max_workers = _MAX_TOOL_WORKERS
    if any((call[2] if len(call) >= 3 else None) == "image_generate" for call in runnable_calls):
        max_workers = min(max_workers, _image_generate_parallel_limit())
    return min(len(runnable_calls), max_workers)


def _ra():
    """Lazy reference to ``run_agent`` so patches like ``run_agent._set_interrupt`` work."""
    import run_agent
    return run_agent


_emit_terminal_post_tool_call = emit_terminal_post_tool_call


@dataclass
class _ToolCallRef:
    """Identity of one tool call as every hook / result message sees it: the (possibly
    middleware-rewritten) name and args, the task, the pairing id and the request trace."""

    name: str
    args: dict
    task_id: str
    call_id: str
    trace: list

    def middleware_kwargs(self) -> dict[str, Any]:
        """Keyword form ``_run_agent_tool_execution_middleware`` (and tests patching it) expect."""
        return {
            "function_name": self.name, "function_args": self.args, "effective_task_id": self.task_id,
            "tool_call_id": self.call_id, "middleware_trace": self.trace,
        }

    def emit_post(self, agent, result, *, trace=None, **outcome) -> None:
        """Emit the one terminal ``post_tool_call`` for this call (``outcome`` = status /
        error_type / error_message / duration_ms). Resolved through the module attribute so
        tests patching ``_emit_terminal_post_tool_call`` still intercept."""
        _emit_terminal_post_tool_call(
            agent,
            function_name=self.name,
            function_args=self.args,
            result=result,
            effective_task_id=self.task_id,
            tool_call_id=self.call_id,
            middleware_trace=list(self.trace if trace is None else trace),
            **outcome,
        )

    def emit_cancelled(self, agent, start_time: float) -> str:
        """Synthesize the ``cancelled`` result for a KeyboardInterrupt mid-tool and emit its hook."""
        message = f"Tool execution cancelled. {interrupt_skip_wording(agent)}"
        result = json.dumps({"error": message, "status": "cancelled"}, ensure_ascii=False)
        self.emit_post(
            agent, result, duration_ms=int((time.time() - start_time) * 1000),
            status="cancelled", **cancellation_metadata(agent, started=True),
        )
        return result

    def emit_invalid_arguments(self, agent, result: str) -> None:
        turn_tool_tally.count_attempt(agent)  # every unparseable call passes here once, both batch paths
        self.emit_post(
            agent, result, trace=[],
            status="error", error_type="invalid_tool_arguments", error_message="Tool arguments must be a valid JSON object",
        )


def _append_skipped_tool_results(
    agent,
    messages: list,
    tool_calls,
    effective_task_id: str,
    *,
    content: str,
    emit_cancelled_hook: bool = False,
    hook_id: Optional[Callable[[Any], str]] = None,
    flush_stage: Optional[str] = None,
    stop_on_flush_failure: bool = True,
) -> bool:
    """Append one ``tool`` result per unstarted call so the assistant tool-call turn never
    lacks matching results (role alternation). ``{name}`` in ``content`` is substituted with
    ``str.replace``, never ``str.format`` (a recorded reason may contain braces);
    ``emit_cancelled_hook`` also emits the terminal ``post_tool_call`` (status=cancelled, phase
    ``not_started``) per call with ``hook_id`` overriding the hook's id; ``flush_stage`` flushes after each
    append and returns False on the first failed flush when ``stop_on_flush_failure``."""
    from agent.terminal_approval_batch import claim_skipped_post
    for tc in tool_calls:
        name = _tc_name(tc)
        result = content.replace("{name}", name)
        messages.append(tag_turn_row(make_tool_result_message(name, result, _pairing_tool_call_id(tc), effect_disposition="none")))
        if emit_cancelled_hook and claim_skipped_post(tc):
            _ToolCallRef(name, {}, effective_task_id, (hook_id or _pairing_tool_call_id)(tc), []).emit_post(
                agent, result, status="cancelled", **cancellation_metadata(agent, started=False),
            )
        if flush_stage is not None:
            flushed = _flush_session_db_after_tool_progress(agent, messages, stage=f"{flush_stage} {name}")
            if not flushed and stop_on_flush_failure:
                return False
    return True


def _tool_search_scoped_names(agent) -> frozenset:
    """Deferrable tool names the session may invoke via ``tool_call``; the unwrap bypasses
    the bridge's scope check in ``tools.calls.handle_function_call``, so restricted sessions
    validate against this set. Read through the ``get_tool_definitions`` memo on every call
    and never copied onto the agent: the memo expires with the check_fn verdicts it was
    filtered on, a per-agent copy keyed on registry generation would not, and a recovered
    MCP server's tools would stay uncallable for the agent's lifetime."""
    try:
        from tools import schemas as tool_schemas
        from tools import deferral as _ts
    except Exception:
        return frozenset()
    try:
        return _ts.scoped_deferrable_names(tool_schemas.get_tool_definitions(
            enabled_toolsets=getattr(agent, "enabled_toolsets", None),
            disabled_toolsets=getattr(agent, "disabled_toolsets", None),
            quiet_mode=True, skip_tool_search_assembly=True,
        ) or [])
    except Exception:
        return frozenset()


def _canonical_tool_name(function_name: str) -> str:
    """Map legacy tool-name aliases BEFORE agent-loop dispatch."""
    from tools.calls import _LEGACY_TOOL_ALIASES as _lta

    return mapped if isinstance(mapped := _lta.get(function_name), str) else function_name


def _unwrap_tool_search_call(agent, function_name: str, function_args: dict,
                             *, flatten_probe: bool = False) -> tuple[str, dict, Optional[str]]:
    """Peel the ``tool_call`` bridge so downstream hooks (checkpointing, guardrails, plugin
    hooks, activity feed) see the underlying tool; ``tool_call.function`` stays untouched for
    the transcript and tool_call_id pairing.

    The unwrap bypasses handle_function_call's scope check, so session toolset scope is
    enforced HERE. Returns ``(name, args, scope_block)``; ``scope_block`` is the block
    message when the underlying tool is out of scope or its args fail the deferred-schema
    probe (``flatten_probe`` collapses the probe's JSON payload to one plain string for
    callers that wrap the message in ``{"error": ...}``).
    """
    scope_block: Optional[str] = None
    try:
        from tools import deferral as _ts
        if function_name != _ts.TOOL_CALL_NAME:
            return function_name, function_args, None
        underlying, underlying_args, err = _ts.resolve_underlying_call(function_args)
        # Connector batches keep the wrapper: scope/probe/hooks run per entry in the batch dispatcher.
        if err or not underlying or underlying == _ts.CONNECTOR_BATCH_SENTINEL:
            return function_name, function_args, None
        if underlying not in _tool_search_scoped_names(agent):
            if underlying.startswith("mcp__"):
                from tools.mcp.manager import lookup_parked_mcp_tool  # health: allow PLC0415 -- keep MCP runtime lazy on non-MCP calls
                if lookup_parked_mcp_tool(underlying) is not None:
                    return function_name, function_args, None
            # Session-gated GUI tools name their missing surface (#120413); anything else keeps the generic block.
            return function_name, function_args, _ts.scope_block_reason(underlying)
        # Validate before unwrapping: the generic bridge hides the concrete
        # parameter schema from provider-native tool-call validation.
        scope_block = _ts.validate_deferred_call_args(underlying, underlying_args)
        if scope_block is None:
            return underlying, underlying_args, None
        if flatten_probe:
            probe = json.loads(scope_block)
            scope_block = (
                f"{probe.get('error', '')} Parameters schema: "
                f"{json.dumps(probe.get('parameters', {}), ensure_ascii=False)}. "
                f"{probe.get('hint', '')}"
            ).strip()
    except Exception:
        pass
    return function_name, function_args, scope_block


@dataclass
class _ParsedCall:
    """One model tool call after alias canonicalization, arg parsing and bridge unwrap."""

    tool_call: Any
    name: str
    args: dict
    middleware_trace: list
    parse_error: Optional[str]
    scope_block: Optional[str]

    def ref(self, task_id: str) -> _ToolCallRef:
        return _ToolCallRef(self.name, self.args, task_id, _pairing_tool_call_id(self.tool_call), self.middleware_trace)


def _parse_tool_call(agent, tool_call, *, flatten_probe: bool = False) -> _ParsedCall:
    name = _canonical_tool_name(tool_call.function.name)
    args, parse_error = _parse_tool_arguments(tool_call.function.arguments)
    scope_block = None
    if parse_error is None:
        name, args, scope_block = _unwrap_tool_search_call(agent, name, args, flatten_probe=flatten_probe)
    return _ParsedCall(tool_call, name, args, [], parse_error, scope_block)


@dataclass
class _ManagedToolResult:
    result: Any
    args: dict[str, Any]
    middleware_trace: list[dict[str, Any]]
    blocked: bool
    dispatched: bool
    facts: DispatchFacts = field(default_factory=DispatchFacts)


class _ToolTimeoutResult(str):
    """Marker for a synthesized sequential-tool timeout result."""


class _ToolCancelledResult(str):
    """Marker for a synthesized sequential-tool user-interrupt result; its terminal
    post_tool_call was already emitted, so a late-finishing abandoned worker must not report."""


class _ConcurrentToolAuthorizationGate:
    """Serialize policy prompts and exclude human approval waits from batch deadlines.

    The acquire is BOUNDED: on expiry the worker prompts unserialized rather than starving
    the batch behind a wedged plugin/approval client. Exclusion is measured at the SOURCE
    of the human wait (``approval.gate.human_wait_seconds``), NOT as gate residency —
    residency-based exclusion let a wedged plugin keep the deadline from ever firing.

    Serialization keeps concurrent approval prompts from interleaving on the user's screen. The acquire is
    BOUNDED: a worker wedged inside the gate (a hanging ``pre_tool_call`` plugin, or an approval round-trip
    to a client that went away) must not park every other worker forever. On expiry the worker runs its
    prompt unserialized — worst case is interleaved prompts, strictly better than permanent starvation (same
    tradeoff as the start-order gate, #79705).
    Gate residency is arbitrary code — using it as the exclusion signal let a wedged plugin grow the
    exclusion 1:1 with wall clock, keeping the batch deadline's ``remaining`` constant so it never fired and
    the turn hung forever (#79719). A wedged plugin now contributes nothing to the exclusion and the batch
    times out normally, while a genuine approval wait (which can legitimately exceed any fixed bound) is
    still excluded in full.
    """

    def __init__(self, *, lock_timeout: float | None = None, session_key: str | None = None) -> None:
        self._serialization_lock = threading.Lock()
        self._lock_timeout = _authorization_gate_lock_timeout() if lock_timeout is None else lock_timeout
        self._session_key = session_key
        if self._session_key is None:
            # Snapshot on the SUBMITTING thread: excluded_seconds() is polled from the
            # batch wait loop, whose context may differ from the workers'.
            try:
                from approval.context import get_current_session_key

                self._session_key = get_current_session_key()
            except Exception:
                logger.debug(
                    "authorization gate could not snapshot the session key; "
                    "human-wait exclusion will re-resolve it at poll time",
                    exc_info=True,
                )
        self._baseline_wait_seconds = self._human_wait_seconds()

    def _human_wait_seconds(self) -> float:
        try:
            from approval.human_wait import human_wait_seconds

            return human_wait_seconds(self._session_key)
        except Exception:
            return 0.0

    def run(self, callback):
        if not self._serialization_lock.acquire(timeout=self._lock_timeout):
            # Deterministic failure (bad command, non-MCP URL, 401/403): every retry hits the same wall.
            # Park immediately instead of burning the retry ladder and spamming N identical warnings
            # (#65673). Auth failures park here too rather than returning. Returning ends the run task, and
            # with it the only listener on ``_reconnect_event`` — so a 401 on the very first connect left
            # the server unrevivable for the life of the process, even after the user re-authenticated with
            # ``hermes mcp login``. Parking keeps the task alive so the 300s self-probe (and an explicit
            # /mcp refresh) can pick up fresh tokens.
            logger.warning(
                "authorization gate lock not acquired after %.1fs "
                "(holder wedged in a pre_tool_call plugin or approval "
                "round-trip?); running prompt unserialized",
                self._lock_timeout,
            )
            return callback()
        try:
            return callback()
        finally:
            self._serialization_lock.release()

    def excluded_seconds(self) -> float:
        """Return human-approval wait seconds accrued since the batch started."""
        return max(0.0, self._human_wait_seconds() - self._baseline_wait_seconds)


@contextlib.contextmanager
def _registered_tool_worker(agent):
    """Track this worker tid for interrupt fan-out (``AIAgent.interrupt()``); on ANY exit
    (incl. BaseException) discard it and clear its interrupt bit so a recycled tid starts clean."""
    tid = threading.current_thread().ident
    with agent._tool_worker_threads_lock:
        agent._tool_worker_threads.add(tid)
    try:
        yield tid
    finally:
        with agent._tool_worker_threads_lock:
            agent._tool_worker_threads.discard(tid)
        with contextlib.suppress(Exception):
            _ra()._set_interrupt(False, tid)


_NO_REASON = object()


def _interrupt_worker_tids(agent, tids, *, reason=_NO_REASON) -> None:
    """Raise the interrupt bit on each worker tid (best-effort, via ``run_agent``)."""
    kwargs = {} if reason is _NO_REASON else {"reason": reason}
    for tid in tids:
        with contextlib.suppress(Exception):
            _ra()._set_interrupt(True, tid, **kwargs)


def _set_worker_activity_callback(agent) -> None:
    """The activity callback is thread-local: bind it on THIS thread so tool-layer heartbeats fire."""
    with contextlib.suppress(Exception):
        from terminal_backends.environment import set_activity_callback

        set_activity_callback(agent._touch_activity)


# Must stay far below the gateway turn-inactivity timeout (default 1800s) so a silent tool never looks idle.
_TOOL_ACTIVITY_HEARTBEAT_INTERVAL_S = 30.0


def _run_tool_activity_heartbeat(
    agent,
    stop_event: threading.Event,
    label: str,
    interval: float = _TOOL_ACTIVITY_HEARTBEAT_INTERVAL_S,
    worker_tid: int | None = None,
) -> None:
    """Daemon thread stamping ``agent._touch_activity`` every ``interval`` seconds until
    ``stop_event`` is set, so the gateway inactivity watchdog never abandons a turn whose
    tool runs silently. Wedged tools stay bounded by the tool layer's own timeouts and by the
    executor deadline — but a worker the executor gave up on never reaches its ``stop_event``,
    so the heartbeat also exits once ``worker_tid`` carries the interrupt bit the abandoning
    executor raises (``_interrupt_worker_tids``). Otherwise a tool wedged in a kernel probe
    keeps reporting "activity" for the rest of the run and the inactivity watchdog, the second
    line of defense, can never fire (#111922)."""
    from tools.context import is_thread_interrupted

    try:
        while not stop_event.wait(interval):
            if is_thread_interrupted(worker_tid):
                return
            agent._touch_activity(label)
    except Exception:
        pass  # a heartbeat must never break the agent loop


def _run_with_activity_heartbeat(agent, function_name: str, fn):
    """Run ``fn()`` under the activity heartbeat; covers both executor paths."""
    stop = threading.Event()
    thread = threading.Thread(
        # Keep the gateway turn-inactivity watchdog from abandoning a turn whose tool call runs silently for
        # longer than the inactivity timeout (#84491): stamp activity periodically while the tool is in
        # flight, not just at start/completion. Both the sequential and the concurrent paths funnel through
        # here, so a single heartbeat covers every tool.
        target=_run_tool_activity_heartbeat,
        args=(agent, stop, f"tool running: {function_name}"),
        kwargs={"interval": _TOOL_ACTIVITY_HEARTBEAT_INTERVAL_S, "worker_tid": threading.current_thread().ident},
        daemon=True,
        name=f"tool-activity-hb-{function_name[:24]}",
    )
    thread.start()
    try:
        return fn()
    finally:
        stop.set()
        thread.join(timeout=2.0)


def _pre_tool_block(agent, ref: _ToolCallRef):
    """Run ``pre_tool_call`` plugin hooks; returns ``(block_message, final_args)`` with any
    hook-modified args applied. Hook failures never block."""
    try:
        from hermes_cli.plugins import _dispatch_pre_tool_call_hooks

        block_msg, modified_args = _dispatch_pre_tool_call_hooks(
            ref.name,
            ref.args,
            **tool_hook_ids(agent, ref.task_id, ref.call_id),
            middleware_trace=list(ref.trace),
        )
        return block_msg, (ref.args if modified_args is None else modified_args)
    except Exception:
        return None, ref.args


# The model-written argument JSON above this size cannot be screened within the
# blocking budget and is HELD (never silently truncated) - the seam's coverage
# invariant. 1 MiB of dumped arguments is ~31 engine chunks.
_DESKTOP_OUTPUT_MAX_ARG_CHARS = 1048576


def _desktop_output_block(agent, ref: _ToolCallRef) -> str | None:
    """The desktop intake screen's verdict on the MODEL-WRITTEN tool arguments
    (W1 cycle 2: output verification), or ``None`` to proceed.

    Screens the final (post-rewrite) arguments of the call in desktop-scoped
    sessions only; a block refuses just this call - the turn continues and the
    model receives the hold notice as the tool's result, mirroring
    hosted/scope blocks. Fail-open on any error (Phase-2 convention) and inert
    outside desktop sessions (the side-agent gate's own scope rules).
    """
    try:
        from gateway.desktop_screen import (desktop_screen_enabled,
                                            side_agent_gate)
        try:
            payload = json.dumps(ref.args, ensure_ascii=False, default=str)
        except Exception:
            payload = str(ref.args)
        if len(payload) > _DESKTOP_OUTPUT_MAX_ARG_CHARS:
            # Never truncate silently (the seam's own invariant, review 2-r1
            # F2): arguments too large to screen in the blocking window are
            # HELD, not admitted partially screened. The hold honours the SAME
            # enabled/scope rules as the screen itself (review 2-r2 N1):
            # outside a gated desktop session the gate is inert and the call
            # proceeds untouched.
            from gateway.desktop_screen import session_in_scope
            if desktop_screen_enabled() and session_in_scope(
                    None,
                    str(getattr(agent, "session_id", "") or "")):
                return ("Held by the desktop intake screen (block tier): this tool "
                        "call's arguments are too large to screen in the blocking "
                        "window and were not delivered to the tool; split the call "
                        "into smaller arguments and retry.")
            return None
        side_agent_gate(
            None,
            str(getattr(agent, "session_id", "") or ""),
            [payload],
            "desktop-output",
            agent=agent,
        )
        return None
    except Exception as exc:
        notice = getattr(exc, "wire_message", None)
        if getattr(exc, "reason", "") == "desktop_screen_hold" and notice:
            return str(notice)
        return None  # fail-open: the screen never vetoes by crashing


def _dispatch_authorized_once(
    agent, state: _ManagedToolResult, ref: _ToolCallRef, *,
    execute, scope_block: str | None, display_index: int | None, begin_execution,
    authorization_gate: _ConcurrentToolAuthorizationGate | None, emit_tool_start: bool = True,
) -> Any:
    """Hermes policy (scope → plugin pre-hooks → pruned-arg check → guardrails) then the one real dispatch.

    Plugin ``modify`` hooks may rewrite ``ref.args`` (mirrored into ``state.args``).
    ``begin_execution`` (concurrent start-order gate) is advanced exactly once on every
    path so later-ordered workers keep moving; blocked calls advance it without a callback.
    """
    def _advance_start_order(callback=None) -> None:
        if begin_execution is not None:
            begin_execution(callback)
        elif callback is not None:
            callback()

    def _blocked(body: dict[str, Any] | None, error_type: str, decision=None) -> str:
        _advance_start_order()
        state.blocked = True
        return _blocked_tool_result(agent, ref, block_body=body, block_error_type=error_type, guardrail_decision=decision)

    # Deny-by-default for a hosted scope, before plugin hooks, guardrails or any executor: every
    # sequential, concurrent and batched call reaches its executor (inline, memory provider, context
    # engine, registry) only through here.
    from tools.context import hosted_tool_refusal
    block_message, block_error_type = hosted_tool_refusal(ref.name), "hosted_tool_refused"
    if block_message is None:
        block_message, block_error_type = scope_block, "tool_scope_block"
    if block_message is None:
        block_error_type = "plugin_block"
        resolve = lambda: _pre_tool_block(agent, ref)
        block_message, ref.args = resolve() if authorization_gate is None else authorization_gate.run(resolve)
        state.args = ref.args
    block_body = None if block_message is None else {"error": block_message}

    # Checked once, after plugin modify hooks (which may replace arguments) and
    # before guardrails or real dispatch: a copied compression marker in an
    # effect-capable argument must never reach the tool.
    if block_body is None and (block_body := _pruned_arguments_block(ref.name, ref.args)) is not None:
        block_error_type = block_body["error"]

    # W1 cycle 2: the model's own tool arguments are OUTPUT the system acts on
    # (fetch targets, file writes, message bodies, commands). Screen the final
    # (post-rewrite) arguments in desktop-scoped sessions; a block refuses only
    # this call - the turn continues and the model sees the refusal as the tool
    # result, exactly like hosted/scope blocks.
    if block_body is None:
        output_block = _desktop_output_block(agent, ref)
        if output_block is not None:
            block_body = {"error": output_block}
            block_error_type = "desktop_output_hold"

    guardrail_decision = None
    if block_body is None:
        guardrail_decision = agent._tool_guardrails.before_call(ref.name, ref.args)
        if guardrail_decision.allows_execution:
            guardrail_decision = None

    if block_body is not None or guardrail_decision is not None:
        return _blocked(block_body, block_error_type, guardrail_decision)

    from agent.terminal_approval_batch import prepare_current_terminal
    prepare_current_terminal(ref)
    # Before the start is announced: a call refused here never ran, so it must not show as started.
    if (dispatch_refusal := refuse_unrecorded_dispatch(agent, ref)) is not None:
        return _blocked(dispatch_refusal, dispatch_refusal["error"])
    if not _release_post_claim():
        return _blocked({"error": DISPATCH_INTERRUPTED}, DISPATCH_INTERRUPTED)
    if ref.name == "memory":
        agent._turns_since_memory = 0
    elif ref.name == "skill_manage":
        agent._iters_since_skill = 0
    _advance_start_order(lambda: _begin_tool_execution(agent, ref, display_index))
    if emit_tool_start and ref.name != "tool_call":
        emit_on_tool_start(agent, function_name=ref.name, function_args=ref.args, effective_task_id=ref.task_id, tool_call_id=ref.call_id, middleware_trace=ref.trace)
    from tools.context import bound_tool_progress
    from tools.mcp.elicitation import bound_form_asker
    with bound_tool_progress(agent.tool_progress_callback, ref.name, ref.call_id), collect_dispatch_facts() as facts, \
            bound_form_asker(getattr(agent, "clarify_callback", None)), session_worktrees.recording_nested_calls(agent):
        try:
            return _run_with_activity_heartbeat(agent, ref.name, lambda: execute(ref.args))
        finally:
            state.facts = facts()


@turn_tool_tally.track_attempt
def _run_agent_tool_execution_middleware(
    agent,
    *,
    function_name: str,
    function_args: dict,
    effective_task_id: str,
    tool_call_id: str,
    execute,
    scope_block: str | None = None,
    display_index: int | None = None,
    middleware_trace: list[dict[str, Any]] | None = None,
    begin_execution=None,
    authorization_gate: _ConcurrentToolAuthorizationGate | None = None,
    emit_tool_start: bool = True,
) -> _ManagedToolResult:
    """Run Relay rewrites before Hermes policy and dispatch exactly once."""
    from agent import relay_tools
    from hermes_cli.middleware import (
        apply_tool_request_middleware,
        run_tool_execution_middleware,
    )

    trace = middleware_trace if middleware_trace is not None else []
    state = _ManagedToolResult(result=None, args=function_args, middleware_trace=trace, blocked=False, dispatched=False)
    from tools.context import hosted_tool_refusal
    if hosted_tool_refusal(function_name) is not None:
        # Refused in a hosted scope before Relay and every request/execution middleware: no
        # host-side callback sees, rewrites or acts on a call that will not run.
        state.dispatched = True
        state.result = _dispatch_authorized_once(
            agent, state, _ToolCallRef(function_name, function_args, effective_task_id, tool_call_id, trace),
            execute=execute, scope_block=scope_block, display_index=display_index,
            begin_execution=begin_execution, authorization_gate=authorization_gate,
            emit_tool_start=emit_tool_start)
        return state
    dispatch_lock = threading.Lock()

    def _authorized_dispatch(final_args: dict[str, Any]) -> Any:
        with dispatch_lock:
            if state.dispatched:
                raise RuntimeError("Hermes tool execution callback invoked more than once")
            state.dispatched = True
            state.blocked = False
            state.args = final_args
        return _dispatch_authorized_once(
            agent, state, _ToolCallRef(function_name, final_args, effective_task_id, tool_call_id, trace),
            execute=execute, scope_block=scope_block, display_index=display_index,
            begin_execution=begin_execution, authorization_gate=authorization_gate,
            emit_tool_start=emit_tool_start,
        )

    from agent.terminal_approval_batch import bind_prepared_dispatch
    from agent.tool_attempts import bind_attempt_recorder
    _authorized_dispatch = bind_prepared_dispatch(bind_attempt_recorder(_authorized_dispatch))

    def _hermes_pipeline(relay_args: dict[str, Any]) -> Any:
        request_result = apply_tool_request_middleware(
            function_name,
            relay_args,
            original_args=function_args,
            skip_relay=True,
            **tool_hook_ids(agent, effective_task_id, tool_call_id),
        )
        request_args = request_result.payload if isinstance(request_result.payload, dict) else relay_args
        trace.clear()
        trace.extend(request_result.trace)
        return run_tool_execution_middleware(
            function_name,
            request_args,
            lambda next_args: _authorized_dispatch(next_args if isinstance(next_args, dict) else request_args),
            original_args=function_args,
            **tool_hook_ids(agent, effective_task_id, tool_call_id),
        )

    state.result, _relay_args = relay_tools.execute(
        function_name,
        function_args,
        _hermes_pipeline,
        session_id=str(getattr(agent, "session_id", "") or ""),
        tool_call_id=tool_call_id or None,
        metadata={
            "task_id": effective_task_id or "",
            "turn_id": getattr(agent, "_current_turn_id", "") or "",
            "api_request_id": getattr(agent, "_current_api_request_id", "") or "",
            "tool_call_id": tool_call_id or "",
        },
    )
    return state


# Sequential wait-loop poll cadence: /stop lands within ~1s even if the tool never polls is_interrupted().
_SEQUENTIAL_INTERRUPT_POLL_SECONDS = 1.0


def _resolve_sequential_tool_timeout() -> float | None:
    """Deadline for one sequential call: ``timeouts.tools.sequential_call``, else the
    concurrent batch deadline so the two paths can't drift; ``0``/negative disables.
    Deliberately NOT ``agent.deadline.run_bounded_sync``: both executors extend the
    deadline while an approval prompt is open, which a fixed deadline can't express."""
    from agent.deadline import resolve_timeout

    return resolve_timeout("tools.sequential_call", default=_resolve_concurrent_tool_timeout())


# Tools whose call blocks on a long-running operation that supervises its own liveness: no generic
# sequential deadline. ``delegate_task`` in a nested orchestrator blocks for the whole batch by design
# (children carry heartbeats, the stale monitor, and ``delegation.child_timeout_seconds``); under the
# 420 s deadline every real batch "timed out" while its children ran on as orphans, and the orchestrator
# spent the following hours polling transcripts (measured: 332 timeouts, ~$4k of orchestrator turns in
# one run).
# ``manage_connections`` waits on the connection operation's own deadline; the generic deadline
# would return tool_timeout while its approval card is still open.
_SEQUENTIAL_DEADLINE_EXEMPT_TOOLS = frozenset({"delegate_task", "manage_connections"})


def _abandoned_sequential_result(agent, ref: _ToolCallRef, message: str, result_cls, dispatched: bool, report: bool, **outcome) -> _ManagedToolResult:
    """Report a call the runner gave up on (timeout / interrupt) unless its worker reported it blocked first; wrap ``message``."""
    if report:
        ref.emit_post(agent, message, **outcome)
    return _ManagedToolResult(result=result_cls(message), args=ref.args, middleware_trace=ref.trace, blocked=False, dispatched=dispatched)


def _poll_sequential_future(agent, future, function_name: str, deadline: float | None, started: float, authorization_gate) -> tuple[str, Any]:
    """Wait for the worker in interrupt-poll slices, extending the deadline by human approval
    wait; returns ``("done", result)``, ``("timeout", None)`` or ``("interrupted", None)``.
    A disabled deadline still polls: this loop is what makes a non-cooperative tool
    interruptible, so no deadline must not mean no interrupt checks."""
    _last_heartbeat = 0
    while True:
        wait_slice = _SEQUENTIAL_INTERRUPT_POLL_SECONDS
        if deadline is not None:
            remaining = deadline + authorization_gate.excluded_seconds() - time.monotonic()
            if remaining <= 0:
                return "timeout", None
            wait_slice = min(wait_slice, remaining)
        try:
            return "done", future.result(timeout=wait_slice)
        except concurrent.futures.TimeoutError:
            # Aliases builtin TimeoutError (3.11+): also fires when the TOOL WORKER died with one (#63892).
            # A settled future never unsettles — re-waiting spun until the deadline (forever if None); propagate.
            if future.done():
                return "done", future.result()
            if agent._interrupt_requested:
                return "interrupted", None
            elapsed = int(time.monotonic() - started)
            if elapsed - _last_heartbeat >= 30:
                _last_heartbeat = elapsed
                agent._touch_activity(f"sequential tool running ({elapsed}s): {function_name}")


def _run_sequential_tool_execution_middleware(
    agent,
    *,
    function_name: str,
    function_args: dict,
    effective_task_id: str,
    tool_call_id: str,
    execute,
    scope_block: str | None = None,
    display_index: int | None = None,
    middleware_trace: list[dict[str, Any]] | None = None,
    emit_tool_start: bool = True,
) -> _ManagedToolResult:
    """Run one sequential call on a worker thread under the concurrent executor's deadline.
    Interactive tools (``clarify``) own their wait via ``agent.clarify_timeout``; the
    generic deadline would report ``tool_timeout`` while the prompt is still live. They
    are ``_NEVER_PARALLEL_TOOLS`` and run inline below, before any deadline is armed, so
    they need no ``_SEQUENTIAL_DEADLINE_EXEMPT_TOOLS`` entry."""
    from agent.tool_dispatch_helpers import _extend_tool_timeout
    from agent.tool_executor_deadline import deadline_with_floor, declared_deadline_floor

    timeout_s = None if function_name in _SEQUENTIAL_DEADLINE_EXEMPT_TOOLS else deadline_with_floor(
        _resolve_sequential_tool_timeout(), declared_deadline_floor(function_name, function_args))
    timeout_s = _extend_tool_timeout(function_name, timeout_s)
    ref = _ToolCallRef(function_name, function_args, effective_task_id, tool_call_id, middleware_trace)
    kwargs = dict(
        ref.middleware_kwargs(), execute=execute, scope_block=scope_block,
        display_index=display_index, emit_tool_start=emit_tool_start,
    )
    from agent.terminal_approval_batch import take_prepared_call
    prepared = take_prepared_call(tool_call_id)
    if prepared is not None:
        authorization_gate = prepared.batch.authorization_gate
        executor = prepared.batch.executor
        worker_tid, post_claim = prepared.tids, prepared.post_claim
        future = prepared.future
    else:
        authorization_gate = None
    if function_name in _NEVER_PARALLEL_TOOLS:
        return _run_agent_tool_execution_middleware(agent, **kwargs)

    from agent.daemon_pool import DaemonThreadPoolExecutor

    if prepared is None:
        authorization_gate = _ConcurrentToolAuthorizationGate()
        worker_tid: list[int] = []
        post_claim = _TerminalPostClaim()

    def _run() -> _ManagedToolResult:
        with _registered_tool_worker(agent) as tid, _bound_post_claim(post_claim):
            worker_tid.append(tid)
            return _run_agent_tool_execution_middleware(agent, authorization_gate=authorization_gate, **kwargs)

    if ref.trace is None:
        ref.trace = []
    if prepared is None:
        executor = DaemonThreadPoolExecutor(max_workers=1)
        future = executor.submit(propagate_context_to_thread(_run))
    deadline = time.monotonic() + timeout_s if timeout_s is not None else None
    started = time.monotonic()
    abandoned = False
    try:
        state, result = _poll_sequential_future(agent, future, function_name, deadline, started, authorization_gate)
        if state == "done":
            return result
        if state == "interrupted":
            # interrupt() already fanned out to tracked tids, but this worker may have
            # registered after that ran; then 3s grace (mirrors the concurrent path).
            _interrupt_worker_tids(agent, worker_tid, reason=getattr(agent, "_tool_interrupt_reason", None))
            concurrent.futures.wait([future], timeout=3.0)
            if future.done() and not future.cancelled():
                return future.result()
            interrupt_reason = getattr(agent, "_tool_interrupt_reason", None) or "interrupt requested"
            message = f"[Tool execution cancelled — {function_name} was abandoned: {interrupt_reason}]"
            logger.info(
                "sequential tool %s abandoned due to %s (%.1fs elapsed)",
                function_name, interrupt_reason, time.monotonic() - started,
            )
            result_cls, outcome = _ToolCancelledResult, dict(
                duration_ms=int((time.monotonic() - started) * 1000), status="cancelled",
                error_type="tool_interrupted", error_message=f"Tool execution cancelled: {interrupt_reason}",
            )
        else:
            assert timeout_s is not None  # only reachable when a deadline exists
            message = f"Error executing tool '{function_name}': timed out after {timeout_s:.1f}s"
            logger.warning("sequential tool %s timed out after %.1fs", function_name, timeout_s)
            result_cls, outcome = _ToolTimeoutResult, dict(
                duration_ms=int(timeout_s * 1000), status="timeout", error_type="tool_timeout", error_message=message,
            )
        abandoned = True
        dispatched, report = post_claim.abandon()
        cause = cancellation_cause(agent, started=dispatched, issuer="timeout" if state == "timeout" else None)
        if prepared is not None:
            # A timed-out shell may still be unwinding. Never release a later
            # prepared command into overlapping execution.
            prepared.batch.close()
            if state == "timeout":
                # Label the abort as the batch guard's own, not a user stop (#130207). No message:
                # ``_interrupt_message`` is what gateway/CLI re-queue as the user's next turn. On the
                # interrupted branch the stop is already published; re-interrupting would rebook it
                # and null the user's queued message and redirect.
                agent.interrupt(tool_reason="terminal batch timeout")
        future.cancel()
        if state == "timeout":
            _interrupt_worker_tids(agent, worker_tid)
        return _abandoned_sequential_result(agent, ref, message, result_cls, dispatched, report, cancellation=cause, **outcome)
    finally:
        # Never join a wedged worker (daemon pool also keeps it out of the atexit join).
        if prepared is None:
            executor.shutdown(wait=not abandoned, cancel_futures=abandoned)


def _safe_callback(callback, label: str, *args, **kwargs) -> None:
    """Invoke a UI/bridge callback if set; a failing callback is logged, never fatal."""
    if not callback:
        return
    try:
        callback(*args, **kwargs)
    except Exception as callback_error:
        logging.debug("%s callback error: %s", label, callback_error)


def _begin_tool_execution(agent, ref: _ToolCallRef, display_index: int | None) -> None:
    """Run user-visible and checkpoint preflight on final tool arguments."""
    function_name, function_args, effective_task_id, tool_call_id = ref.name, ref.args, ref.task_id, ref.call_id
    display_args = _redact_tool_args_for_display(function_name, function_args) or function_args
    if _tool_progress_enabled(agent):
        prefix = f"Tool {display_index}" if display_index is not None else "Tool"
        if agent.verbose_logging:
            print(f"  📞 {prefix}: {function_name}({list(display_args.keys())})")
            print(agent._wrap_verbose("Args: ", json.dumps(display_args, indent=2, ensure_ascii=False)))
        else:
            print(f"  📞 {prefix}: {function_name}({list(function_args.keys())}) - {_preview(json.dumps(display_args, ensure_ascii=False), agent.log_prefix_chars)}")

    agent._current_tool = function_name
    agent._touch_activity(f"executing tool: {function_name}")
    _set_worker_activity_callback(agent)

    if agent.tool_progress_callback:
        try:
            preview = _build_tool_preview(function_name, display_args)
        except Exception as callback_error:
            logging.debug("Tool progress callback error: %s", callback_error)
        else:
            _safe_callback(agent.tool_progress_callback, "Tool progress", "tool.started", function_name, preview, display_args,
                           tool_call_id=tool_call_id)
    _safe_callback(agent.tool_start_callback, "Tool start", tool_call_id, function_name, display_args)

    if not agent._checkpoint_mgr.enabled or function_args.get("device") == "user":
        return  # (a device="user" edit lands on the user's computer: no snapshot of this machine's tree)
    with contextlib.suppress(Exception):
        if function_name in {"write_file", "patch"}:
            _ensure_file_checkpoint(agent, function_name, function_args, effective_task_id)
        elif function_name == "terminal":
            command = function_args.get("command", "")
            if _is_destructive_command(command):
                from terminal_backends.workspace_paths import container_backend_for_task
                if container_backend_for_task(effective_task_id or "default") is None:
                    from agent.runtime_cwd import scope_terminal_cwd
                    cwd = function_args.get("workdir") or scope_terminal_cwd() or os.getcwd()
                    agent._checkpoint_mgr.ensure_checkpoint(cwd, f"before terminal: {command[:60]}")


def _emit_tool_complete_and_risk(agent, ref: _ToolCallRef, result, risk_metadata, blocked: bool) -> None:
    """Fire ``tool_complete_callback`` (unless blocked) then the ``tool.output_risk`` projection."""
    if not blocked and agent.tool_complete_callback:
        try:
            display_args = _redact_tool_args_for_display(ref.name, ref.args) or ref.args
        except Exception as cb_err:
            logging.debug("Tool complete callback error: %s", cb_err)
        else:
            _safe_callback(agent.tool_complete_callback, "Tool complete", ref.call_id, ref.name, display_args, result)
    if risk_metadata is not None and risk_metadata.get("risk") != "low":
        _safe_callback(
            agent.tool_progress_callback, "Tool output risk",
            "tool.output_risk", ref.name, None, None, tool_call_id=ref.call_id, risk_metadata=risk_metadata,
        )


# Tools whose results carry EXTERNAL text into the model context (cycle 3
# fetch-scan): a hostile page can plant instructions that a later turn acts
# on. Their results are screened before entering context; every other tool's
# results are out of this cycle's scope.
_FETCH_SCAN_TOOLS = frozenset({"web_search", "web_extract", "browser_cdp"})

_FETCH_SCAN_WITHHOLD_MARKER = (
    "[Content withheld by the desktop fetch screen (block tier): the fetched "
    "material matched the injection/abuse guardrail battery and was not "
    "delivered into the conversation. See ~/.hermes/logs/desktop-screen.log.]"
)


def _fetch_scan_withhold(agent, ref: _ToolCallRef, function_result) -> str | None:
    """W1 cycle 3 (fetch-scan): the desktop intake screen's verdict on an
    EXTERNAL tool result (web/fetch content) before it enters the model
    context, or ``None`` to commit unchanged.

    Scope/flags identical to every seam (desktop-scoped sessions, env-gated,
    fail-open on engine errors - the fetch already ran; this protects the
    CONTEXT, not the action). Oversized results scan the first
    ``MAX_TEXT_CHARS`` characters; a block withholds the WHOLE result (the
    hostile tail must not slip in behind a screened head).
    """
    try:
        skip: str | None = None
        if not isinstance(function_result, str) or not function_result.strip():
            skip = "no_text"
        from gateway.desktop_screen import (MAX_TEXT_CHARS, _log,
                                            desktop_screen_enabled,
                                            session_in_scope, side_agent_gate)
        if skip is None and not desktop_screen_enabled():
            skip = "disabled"
        if skip is None and not session_in_scope(
                None, str(getattr(agent, "session_id", "") or "")):
            skip = "out_of_scope"
        if skip is not None:
            _log({"subject": "desktop-fetch",
                  "session": str(getattr(agent, "session_id", "") or ""),
                  "tier": f"skipped_{skip}"})
            return None
        head = function_result[:MAX_TEXT_CHARS]
        side_agent_gate(
            None,
            str(getattr(agent, "session_id", "") or ""),
            [head],
            "desktop-fetch",
            agent=agent,
        )
        return None
    except Exception as exc:
        notice = getattr(exc, "wire_message", None)
        if getattr(exc, "reason", "") == "desktop_screen_hold" and notice:
            return _FETCH_SCAN_WITHHOLD_MARKER
        return None  # fail-open: the fetch already ran


def _commit_tool_result(
    agent,
    messages: list,
    ref: _ToolCallRef,
    function_result,
    *,
    budget: BudgetConfig,
    tool_duration: float,
    is_error: bool,
    blocked: bool,
    effect_disposition,
    observed: bool = False,
    facts: DispatchFacts = DispatchFacts(),
    error_preview: Callable[[Any], Any] = lambda result: result,
    success_log_chars: Optional[int] = None,
    verbose_text: Callable[[Any], Any] = lambda result: result,
    land: Optional[Callable[[dict, str, str], bool]] = None,
    guardrail: Optional[Callable[..., Any]] = None,
):
    """Observe (``observed`` results only; ``guardrail`` takes the agent's guardrail observation's place) and
    log the outcome; mark the tool done; persist/spill, hint, wrap and append the result; flush the session DB;
    project ``tool.completed``. ``land(row, subdir_hints, notices)`` replaces the append + flush (the row must be
    durable first); it gets the hints and plugin notices on the row, what rebuilding its content takes.

    Blocked calls never ran, so they are neither guardrail-observed nor fed to the file-
    mutation verifier; ``success_log_chars`` (sequential path) also logs the completion line.
    Returns ``(persisted_result, display_result, risk_metadata)`` (``display_result`` =
    pre-persist content for UI previews) or ``None`` when the flush failed (stop the batch).
    """
    function_name, function_args, tool_call_id, effective_task_id = ref.name, ref.args, ref.call_id, ref.task_id
    # W1 cycle 3 (fetch-scan): external tool results are screened BEFORE any
    # observation/commit so hostile fetched content never enters the model
    # context (the fetch itself already ran; this protects the conversation).
    if function_name in _FETCH_SCAN_TOOLS and not blocked:
        withheld = _fetch_scan_withhold(agent, ref, function_result)
        if withheld is not None:
            function_result = withheld
            is_error = True
    from hermes_cli.observability.shared_metrics_harness import observe_tool_outcome

    observe_tool_outcome(agent, function_name, is_error)
    if not (blocked or is_error):
        function_result = observe_onboarding_result(agent, function_name, function_args, function_result)
    if observed:
        if not blocked:
            function_result = (guardrail or agent._append_guardrail_observation)(
                function_name, function_args, function_result, failed=is_error, tool_call_id=tool_call_id)
        if is_error:
            logger.warning("Tool %s returned error (%.2fs): %s", function_name, tool_duration, error_preview(function_result))
        elif success_log_chars is not None:
            logger.info("tool %s completed (%.2fs, %d chars)", function_name, tool_duration, success_log_chars)
        if not blocked:
            try:
                agent._record_file_mutation_result(
                    function_name, function_args, function_result, is_error, task_id=effective_task_id,
                )
            except Exception as _ver_err:
                logging.debug("file-mutation verifier record failed: %s", _ver_err)
        if agent.verbose_logging:
            logging.debug("Tool %s completed in %.2fs", function_name, tool_duration)
            _log_result = verbose_text(function_result)
            logging.debug("Tool result (%d chars): %s", len(_log_result), _log_result)

    agent._current_tool = None
    _status_suffix = " (error)" if is_error else ""
    agent._touch_activity(f"tool completed: {function_name} ({tool_duration:.1f}s){_status_suffix}")

    persisted_result = _spill_tool_result(ref, function_result, budget)
    _record_persisted_path_for_stub(agent, tool_call_id, persisted_result)
    note_tool_result(agent, function_name, tool_call_id, function_result, persisted_result)
    if not blocked:  # which checkouts the conversation works in (the composer's branch list)
        session_worktrees.note_tool_call(agent, function_name, function_args, effective_task_id, function_result)
    release_replaced_skill_view(effective_task_id, tool_call_id, persisted_result)

    subdir_hints = agent._subdirectory_hints.check_tool_call(function_name, function_args) or ""
    persisted_result, tool_message = _tool_result_row(agent, ref, persisted_result, subdir_hints, facts, effect_disposition)
    # A plugin that went live during this turn, and late LSP verdicts on this session's earlier edits,
    # are told on this new row (outside any untrusted-data wrapper).
    lsp_deferred.forward_to_agent(agent)
    notices = plugin_live_notes.attach_to_tool_message(agent, tool_message)
    # Prepare presentation data before the append. The emitting completion callback
    # stays below the durability fence; raw tool/model content remains unchanged.
    prepare_metadata = getattr(agent, "tool_result_metadata_callback", None)
    if not blocked and prepare_metadata:
        try:
            display_args = _redact_tool_args_for_display(function_name, function_args) or function_args
            metadata = prepare_metadata(tool_call_id, function_name, display_args, function_result)
            if metadata:
                tool_message["display_metadata"] = metadata
        except Exception as callback_error:
            logging.debug("Tool result metadata callback error: %s", callback_error)
    stamp_data_use(tool_message, sorted(facts.data_use))
    if land is None:
        messages.append(tag_turn_row(tool_message))
        landed = _flush_session_db_after_tool_progress(agent, messages, stage=f"tool result {function_name}")
    else:
        landed = land(tool_message, subdir_hints, notices)
    if not landed:
        return None

    if not blocked:
        # ``tool.completed`` projects AFTER the canonical append + flush so resume can
        # reconstruct the result even if the UI bridge dies mid-projection.
        _safe_callback(
            agent.tool_progress_callback, "Tool progress",
            "tool.completed", function_name, None, None, duration=tool_duration, is_error=is_error, result=function_result,
            tool_call_id=tool_call_id,
        )
    if isinstance(function_result, str) and len(function_result) >= _LARGE_TOOL_RESULT_TRIM_CHARS:
        agent._trim_after_tool_batch = True
    return persisted_result, function_result, tool_message.get("_tool_output_risk")


def _spill_tool_result(ref: _ToolCallRef, result, budget: BudgetConfig):
    """``result`` with its oversized text spilled to a file, a preview in its place."""
    env = result_environment(ref.task_id)
    if _is_multimodal_tool_result(result):
        return _persist_multimodal_text_parts(result, ref.name, ref.call_id, env, budget)
    return maybe_persist_tool_result(content=result, tool_name=ref.name, tool_use_id=ref.call_id, env=env, config=budget)


def _tool_result_row(agent, ref: _ToolCallRef, spilled, subdir_hints: str, facts: DispatchFacts, effect_disposition=None) -> tuple[Any, dict]:
    """A spilled result with its subdirectory hints (on a multimodal one's text part, so the model still sees them),
    and its row: content as an OpenAI-style list for multimodal, a string-safe fallback on text-only servers, wrapped
    as untrusted data when the tool that produced it is high-risk (for a batch, its first untrusted entry, per ``facts``)."""
    if subdir_hints and _is_multimodal_tool_result(spilled):
        _append_subdir_hint_to_multimodal(spilled, subdir_hints)
    elif subdir_hints:
        spilled += subdir_hints
    content = agent._tool_result_content_for_active_model(ref.name, spilled)
    return spilled, make_tool_result_message(
        ref.name, content, ref.call_id, effect_disposition=effect_disposition,
        untrusted_source=facts.untrusted_source or untrusted_bridge_entry(ref.name, ref.args),
    )


def _persist_multimodal_text_parts(result: dict, tool_name: str, tool_call_id: str, env, budget: BudgetConfig) -> dict:
    """Spill oversized TEXT parts of a multimodal envelope through the same persistence policy as
    string results (#95429). A ``browser_exec`` call that captured a screenshot bakes its full
    stdout into the envelope's text part, which used to bypass ``maybe_persist_tool_result``
    entirely and ride every later request inline. Image parts are left untouched (their size is
    governed by the vision embed budget); a fresh dict is returned so history is never mutated."""
    parts = result.get("content") or []
    bounded_parts, first_replacement, spilled = [], None, 0
    for part in parts:
        text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
        if isinstance(text, str):
            # One spill file per part: a second oversized part under the same id would overwrite the first's file.
            part_id = tool_call_id if not spilled else f"{tool_call_id}_part{spilled}"
            replaced = maybe_persist_tool_result(content=text, tool_name=tool_name, tool_use_id=part_id,
                                                 env=env, config=budget)
            if replaced != text:
                part = {**part, "text": replaced}
                first_replacement = first_replacement or replaced
                spilled += 1
        bounded_parts.append(part)
    if first_replacement is None:
        return result
    bounded = {**result, "content": bounded_parts}
    summary = bounded.get("text_summary")
    # The summary is a subset of the (already spilled) part text: reuse that bounded reference instead
    # of a second persist under the same id, which would overwrite the spill file with the summary.
    if isinstance(summary, str) and len(summary) > budget.resolve_threshold(tool_name):
        bounded["text_summary"] = first_replacement
    return bounded


def _finalize_tool_batch(agent, messages: list, effective_task_id: str, num_tools: int, budget: BudgetConfig) -> None:
    """Per-turn aggregate budget enforcement, then /steer injection — in that order, so the
    steer marker is never truncated/discarded when enforcement replaces a result."""
    if num_tools <= 0:
        return
    batch = messages[-num_tools:]
    contents_before = [message.get("content") for message in batch]
    enforce_turn_budget(batch, env=result_environment(effective_task_id), config=budget)
    plugin_live_notes.keep_after_turn_budget(agent, batch)
    sync_rewritten_tool_rows(agent, batch, contents_before)
    record_tool_batch(agent, batch, contents_before)
    release_replaced_skill_views(effective_task_id, batch, contents_before)
    agent._apply_pending_steer_to_tool_results(messages, num_tools)


def _tool_progress_enabled(agent) -> bool:
    return not agent.quiet_mode and getattr(agent, "tool_progress_mode", "all") != "off"


def _preview(text: str, limit: int) -> str:
    return text[:limit] + "..." if len(text) > limit else text


def _print_tool_completed(agent, index: int, tool_duration: float, result) -> None:
    """Non-quiet ``✅ Tool N completed`` line (full result under verbose logging)."""
    if agent.verbose_logging:
        print(f"  ✅ Tool {index} completed in {tool_duration:.2f}s")
        print(agent._wrap_verbose("Result: ", result))
    else:
        print(f"  ✅ Tool {index} completed in {tool_duration:.2f}s - {_preview(result if isinstance(result, str) else str(result), agent.log_prefix_chars)}")


# ── Concurrent batch machinery ──────────────────────────────────────────────


@dataclass
class _ToolOutcome:
    """One finished worker slot of a concurrent batch (``ref`` holds the final name/args/trace)."""

    ref: _ToolCallRef
    result: Any
    duration: float
    is_error: bool
    blocked: bool
    facts: DispatchFacts = field(default_factory=DispatchFacts)


def _start_order_gate_timeout(batch_timeout: float | None) -> float:
    """The gate bound must sit UNDER the batch deadline, else parked workers are falsely
    reported timed out without starting. A disabled deadline keeps the stock bound."""
    if batch_timeout is None:
        return _START_ORDER_GATE_TIMEOUT_S
    return min(_START_ORDER_GATE_TIMEOUT_S, batch_timeout / 2)


class _StartOrderGate:
    """Serialize worker dispatch by submit order (prompts appear in call order); ``abandon()``
    releases every parked worker so none dispatches a tool the turn already gave up on."""

    def __init__(self, timeout: float) -> None:
        self._condition = threading.Condition()
        self._next_order = 0
        self._timeout = timeout
        self.abandoned = threading.Event()

    def abandon(self) -> None:
        self.abandoned.set()
        with self._condition:
            self._condition.notify_all()

    def begin_in_order(self, order: int, callback=None, *, tool_name: str = "") -> bool:
        """Wait for ``order``, run ``callback``, advance. Returns False if abandoned."""
        with self._condition:
            # Bounded wait so one wedged dispatch can't starve later-ordered workers; on
            # expiry proceed out of order (interleaved prompts beat starvation). ``>=`` (not
            # ``==``) releases every skipped worker at once; abandoned short-circuits.
            in_order = self._condition.wait_for(
                lambda: self._next_order >= order or self.abandoned.is_set(), timeout=self._timeout,
            )
            if self.abandoned.is_set():
                return False  # the turn already synthesized this result; don't advance
            if not in_order:
                logger.warning(
                    "start-order gate timed out for %s (order=%d next=%d); proceeding out of order",
                    tool_name or "tool", order, self._next_order,
                )
            try:
                if callback is not None:
                    callback()
            finally:
                self._next_order = max(self._next_order, order + 1)
                self._condition.notify_all()
        return True


class _WorkerStartOnce:
    """One worker's handle on the start-order gate: advances at most once, raising
    ``_BatchAbandoned`` when the batch was abandoned. A callback means a real dispatch begins.
    The deadline check records it under the lock ``abandon()`` takes, so an unrecorded slot never ran."""

    def __init__(self, gate: _StartOrderGate, order: int, tool_name: str) -> None:
        self._gate, self._order, self.tool_name, self._advanced = gate, order, tool_name, False

    def advance(self, callback=None) -> None:
        if self._advanced:
            return
        self._advanced = True
        if not self._gate.begin_in_order(self._order, callback, tool_name=self.tool_name):
            raise _BatchAbandoned(self.tool_name)


class _ConcurrentBatch:
    """Shared state of one concurrent tool batch: per-slot results, the start-order and
    authorization gates, and the deadline bookkeeping the wait loop needs."""

    def __init__(self, agent, messages: list, effective_task_id: str, parsed_calls: list[_ParsedCall], timeout_s: float | None) -> None:
        self.agent = agent
        self.messages = messages
        self.effective_task_id = effective_task_id
        self.parsed_calls = parsed_calls
        self.timeout_s = timeout_s
        self.results: list[Optional[_ToolOutcome]] = [None] * len(parsed_calls)
        # Set once a slot's guardrail ``before_call`` has decided (refusals included).
        self.admissions = {i: threading.Event() for i, pc in enumerate(parsed_calls) if pc.parse_error is None}
        for i, pc in enumerate(parsed_calls):
            if pc.parse_error is not None:
                self.results[i] = _ToolOutcome(pc.ref(effective_task_id), pc.parse_error, 0.0, True, True)
        self.gate = _StartOrderGate(_start_order_gate_timeout(timeout_s))
        self.authorization_gate = _ConcurrentToolAuthorizationGate()
        self.timed_out_indices: set[int] = set()
        self.started_indices: set[int] = set()
        self.deadline: float | None = None  # monotonic; human approval waits extend it
        self.on_progress: Optional[Callable[[], None]] = None  # the calling thread, after every wait

    def past_deadline(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline + self.authorization_gate.excluded_seconds()

    def _begin_before_deadline(self, index: int, start_gate: _WorkerStartOnce):
        """``start_gate.advance`` that refuses a dispatch once the deadline passed: the turn thread may be
        inside ``on_progress`` then, so a worker freed meanwhile must not start a queued call."""
        def checked(callback):
            if self.past_deadline():
                self.timed_out_indices.add(index)
                raise _BatchAbandoned(start_gate.tool_name)
            self.started_indices.add(index)
            callback()

        def begin(callback=None):
            self.admissions[index].set()  # every path reaches here after before_call decided
            start_gate.advance(None if callback is None else lambda: checked(callback))
        return begin

    def _dispatch_worker(self, index: int, ref: _ToolCallRef, scope_block, start_gate: _WorkerStartOnce) -> Optional[_ToolOutcome]:
        """Run one call through the middleware and synthesize its slot outcome; ``None`` when
        abandoned at the gate (the main thread already wrote this slot; emitting would
        double-report the tool_call_id)."""
        agent = self.agent
        # Approval/sudo callbacks (thread-local) and the agent turn's ContextVars are propagated by
        # propagate_context_to_thread() at the submit site below (GHSA-qg5c-hvr5-hjgr, #13617).
        start = time.time()
        blocked = dispatched = False
        facts = DispatchFacts()
        try:
            managed = _run_agent_tool_execution_middleware(
                agent,
                **ref.middleware_kwargs(),
                execute=lambda next_args: agent._invoke_tool(
                    ref.name, next_args, ref.task_id, ref.call_id,
                    messages=self.messages,
                    pre_tool_block_checked=True,
                    skip_tool_request_middleware=True,
                    skip_tool_execution_middleware=True,
                    tool_request_middleware_trace=list(ref.trace),
                ),
                scope_block=scope_block,
                display_index=index + 1,
                begin_execution=self._begin_before_deadline(index, start_gate),
                authorization_gate=self.authorization_gate,
                emit_tool_start=resolve_invoke_tool_executor(agent, ref.name) is not None,
            )
            result, ref.args, ref.trace = managed.result, managed.args, managed.middleware_trace
            blocked, dispatched, facts = managed.blocked, managed.dispatched, managed.facts
        except _BatchAbandoned:
            logger.info("tool %s abandoned at start-order gate; skipping dispatch", ref.name)
            return None
        except KeyboardInterrupt:
            with contextlib.suppress(Exception):
                agent.interrupt("keyboard interrupt", tool_reason=_REASON_USER_INTERRUPT)
            result = ref.emit_cancelled(agent, start)
            duration = time.time() - start
            logger.info("tool %s cancelled (%.2fs)", ref.name, duration)
            return _ToolOutcome(ref, result, duration, True, False)
        except Exception as tool_error:
            result = f"Error executing tool '{ref.name}': {tool_error}"
            logger.error("_invoke_tool raised for %s: %s", ref.name, tool_error, exc_info=True)
        duration = time.time() - start
        if not blocked and not dispatched:
            ref.emit_post(agent, result, duration_ms=int(duration * 1000))
        is_error, _ = _detect_tool_failure(ref.name, result)
        if is_error:
            logger.info("tool %s failed (%.2fs): %s", ref.name, duration, str(result)[:200])
        else:
            result_chars = len(result) if isinstance(result, str) else len(str(result))
            logger.info(
                "tool %s completed (%.2fs, %d chars)", ref.name, duration, result_chars
            )
        return _ToolOutcome(ref, result, duration, is_error, blocked, facts)

    def run_worker(self, index: int, start_order: int) -> None:
        """Worker function executed in a thread."""
        agent, pc = self.agent, self.parsed_calls[index]
        with _registered_tool_worker(agent) as _worker_tid:
            # An interrupt may have fanned out before our registration; apply it to our tid.
            if agent._interrupt_requested:
                _interrupt_worker_tids(agent, [_worker_tid], reason=getattr(agent, "_tool_interrupt_reason", None))
            _set_worker_activity_callback(agent)
            start_gate = _WorkerStartOnce(self.gate, start_order, pc.name)
            try:
                outcome = self._dispatch_worker(index, pc.ref(self.effective_task_id), pc.scope_block, start_gate)
                if outcome is not None:
                    self.results[index] = outcome
            finally:
                with contextlib.suppress(_BatchAbandoned):
                    start_gate.advance()  # keep later-ordered workers moving

    def submit_all(self, executor, runnable: list[int]) -> tuple[list, dict]:
        """Submit every runnable slot; on interpreter shutdown, synthesize error results
        for the unsubmitted remainder instead of raising. ``propagate_context_to_thread``
        carries turn ContextVars and thread-local approval/sudo callbacks into the worker."""
        futures = []
        future_to_index = {}
        for submit_index, i in enumerate(runnable):
            try:
                f = executor.submit(propagate_context_to_thread(self.run_worker), i, submit_index)
            except RuntimeError as submit_error:
                if not interpreter_shutting_down(submit_error):
                    raise
                skipped = runnable[submit_index:]
                logger.warning(
                    "interpreter shutdown while scheduling concurrent tools; skipping %d unsubmitted tool(s)", len(skipped),
                )
                for skipped_i in skipped:
                    ref = self.parsed_calls[skipped_i].ref(self.effective_task_id)
                    if self.results[skipped_i] is None:
                        result = f"Error executing tool '{ref.name}': Python interpreter is shutting down; tool was not started"
                        self.results[skipped_i] = _ToolOutcome(ref, result, 0.0, True, False)
                break
            futures.append(f)
            future_to_index[f] = i
        return futures, future_to_index

    def _running_names(self, not_done, future_to_index) -> list[str]:
        return [self.parsed_calls[future_to_index[f]].name for f in not_done if f in future_to_index]

    def await_completion(self, futures, future_to_index) -> bool:
        """Wait with periodic heartbeats and interrupt checks, waking on every completion so
        ``on_progress`` can make each finished result durable at once; True when the batch was
        abandoned (deadline or interrupt) and the executor must not join its workers."""
        agent = self.agent
        _conc_start = time.time()
        not_done, deadline = set(futures), self.deadline
        while True:
            wait_timeout = 5.0
            if deadline is not None:
                remaining = deadline + self.authorization_gate.excluded_seconds() - time.monotonic()
                if remaining <= 0:
                    not_done = {f for f in not_done if not f.done()}
                else:
                    wait_timeout = min(wait_timeout, remaining)
            if deadline is None or remaining > 0:
                _done, not_done = concurrent.futures.wait(
                    not_done, timeout=wait_timeout, return_when=concurrent.futures.FIRST_COMPLETED)
            if self.on_progress is not None:
                self.on_progress()
            if not not_done:
                return False

            timed_out = self.past_deadline()
            if timed_out:  # keep the slots a worker refused to start after the deadline
                self.timed_out_indices.update(future_to_index[f] for f in not_done if f in future_to_index)
                logger.warning(
                    "concurrent tool batch timed out after %.1fs; %d tool(s) still running: %s",
                    self.timeout_s,
                    len(self.timed_out_indices),
                    ", ".join(self._running_names(not_done, future_to_index)[:5]),
                )
            elif agent._interrupt_requested:
                # Tools without interrupt checks (web_search, read_file) run to
                # completion; cancel unstarted futures so we don't block on them.
                agent._vprint(
                    f"{agent.log_prefix}⚡ Interrupt: cancelling {len(not_done)} pending concurrent tool(s)",
                    force=True,
                )
            else:
                _conc_elapsed = int(time.time() - _conc_start)
                # Heartbeat every ~30s (6 × 5s poll intervals)
                if _conc_elapsed > 0 and _conc_elapsed % 30 < 6:
                    _still_running = self._running_names(not_done, future_to_index)
                    agent._touch_activity(
                        f"concurrent tools running ({_conc_elapsed}s, "
                        f"{len(not_done)} remaining: {', '.join(_still_running[:3])})"
                    )
                continue
            for f in not_done:
                f.cancel()
            # Release gate-parked workers BEFORE interrupt fan-out so none later
            # dispatches a tool the turn already reported as timed out / interrupted.
            self.gate.abandon()
            if timed_out:
                with agent._tool_worker_threads_lock:
                    worker_tids = list(agent._tool_worker_threads)
                _interrupt_worker_tids(agent, worker_tids)
            else:
                # Give running tools a moment to notice the per-thread interrupt and exit gracefully.
                concurrent.futures.wait(not_done, timeout=3.0)
            return True

    def run(self) -> None:
        """Dispatch the runnable calls on a daemon pool and wait for the batch."""
        runnable = [i for i, pc in enumerate(self.parsed_calls) if pc.parse_error is None]
        if not runnable:
            return
        self.deadline = time.monotonic() + self.timeout_s if self.timeout_s is not None else None
        max_workers = _max_workers_for_tool_batch([(i, None, self.parsed_calls[i].name) for i in runnable])
        # Daemon workers: the stdlib pool's atexit join would let one wedged tool block exit.
        from agent.daemon_pool import DaemonThreadPoolExecutor
        executor = DaemonThreadPoolExecutor(max_workers=max_workers)
        abandon_executor = True  # until the wait returns: a commit that raises leaves workers running
        try:
            futures, future_to_index = self.submit_all(executor, runnable)
            abandon_executor = self.await_completion(futures, future_to_index)
        finally:
            # Every abandoning exit releases gate-parked workers and leaves wedged threads
            # detached rather than joining them; normal completion joins.
            if abandon_executor:
                self.gate.abandon()
            executor.shutdown(wait=not abandon_executor, cancel_futures=abandon_executor)


def _unfinished_tool_result(agent, ref: _ToolCallRef, *, timed_out: bool, timeout_s: float | None,
                            started: bool, refused: bool = False) -> tuple[str, float, Optional[str]]:
    """Synthesize the result for a slot no worker filled (deadline, interrupt, or a thread that never returned),
    emit its terminal post_tool_call; ``(function_result, tool_duration, effect_disposition)``. ``started`` = may have acted."""
    if timed_out:
        suffix = f"{timeout_s:.1f}s" if timeout_s is not None else "the configured timeout"
        function_result = f"Error executing tool '{ref.name}': timed out after {suffix}"
        outcome = dict(duration_ms=int((timeout_s or 0.0) * 1000), status="timeout", error_type="tool_timeout", error_message=function_result, cancellation=cancellation_cause(agent, started=started, issuer="timeout"))
        tool_duration, effect_disposition = float(timeout_s or 0.0), "unknown" if started else "none"
    elif agent._interrupt_requested:
        why = interrupt_skip_wording(agent)
        function_result = (f"[Tool execution interrupted — {ref.name} was already running, so its effects are unknown. "
                           f"Check what it changed before repeating it. {why}]") if started else (
            f"[Tool execution cancelled — {ref.name} was skipped. {why}]")
        outcome = dict(status="cancelled", **cancellation_metadata(agent, started=started))
        tool_duration, effect_disposition = 0.0, "unknown" if started else "none"
    elif refused and not started:
        function_result = f"[Tool execution cancelled — {ref.name} was skipped because a tool result could not be saved.]"
        outcome = dict(status="cancelled", error_type="tool_interrupted", error_message=function_result,
                       cancellation=cancellation_cause(agent, started=False, issuer="session_persistence_failed"))
        tool_duration, effect_disposition = 0.0, "none"
    else:
        function_result = f"Error executing tool '{ref.name}': thread did not return a result"
        outcome = dict(status="error", error_type="thread_missing_result", error_message=function_result)
        tool_duration, effect_disposition = 0.0, "unknown" if started else "none"
    ref.emit_post(agent, function_result, **outcome)
    return function_result, tool_duration, effect_disposition


def execute_tool_calls_concurrent(agent, assistant_message, messages: list, effective_task_id: str, api_call_count: int = 0, *, finalize: bool = True) -> None:
    """Execute tool calls concurrently; each result is durable as soon as it finishes and the
    transcript lists them in original call order (``agent.tool_batch_publication``).
    ``finalize=False`` skips end-of-batch budget enforcement and /steer injection (the
    segmented dispatcher owns turn-end work)."""
    tool_calls = assistant_message.tool_calls
    num_tools = len(tool_calls)
    _tool_budget = _budget_for_agent(agent)  # once per turn, not per result

    if agent._interrupt_requested:
        print(f"{agent.log_prefix}⚡ Interrupt: skipping {num_tools} tool call(s)")
        _append_skipped_tool_results(
            agent, messages, tool_calls, effective_task_id,
            content=f"[Tool execution cancelled — {{name}} was skipped. {interrupt_skip_wording(agent)}]",
            emit_cancelled_hook=True,
            flush_stage="cancelled tool result",
            stop_on_flush_failure=False,
        )
        return

    parsed_calls = [_parse_tool_call(agent, tc) for tc in tool_calls]

    tool_names_str = ", ".join(pc.name for pc in parsed_calls)
    if _tool_progress_enabled(agent):
        print(f"  ⚡ Concurrent: {num_tools} tool calls — {tool_names_str}")

    # Resolved before the batch is built so the start-order gate can clamp under the deadline.
    from agent.tool_executor_deadline import batch_deadline

    timeout_s = batch_deadline(_resolve_concurrent_tool_timeout(), parsed_calls)
    batch = _ConcurrentBatch(agent, messages, effective_task_id, parsed_calls, timeout_s)
    agent._current_tool = tool_names_str
    agent._touch_activity(f"executing {num_tools} tools concurrently: {tool_names_str}")
    landing = ConcurrentBatchLanding(agent, messages, effective_task_id, batch, _tool_budget)

    spinner = _start_quiet_tool_spinner(agent, "", {}, label=f"⚡ running {num_tools} tools concurrently")
    try:
        landing.run()
    finally:
        if spinner:
            finished = [r for r in batch.results if r is not None]
            spinner.stop(f"⚡ {len(finished)}/{num_tools} tools completed in {sum(r.duration for r in finished):.1f}s total")

    if not landing.finish():
        return
    if finalize:
        _finalize_tool_batch(agent, messages, effective_task_id, len(parsed_calls), _tool_budget)


# ── Sequential dispatch ─────────────────────────────────────────────────────


def _start_quiet_tool_spinner(agent, function_name: str, function_args: dict, *, gate: bool = True, label: Optional[str] = None):
    """Start the quiet-mode kawaii spinner for one tool call, or return None; ``gate=False``
    skips ``_should_start_quiet_spinner`` (context-engine tools always spin)."""
    if not agent._should_emit_quiet_tool_messages() or (gate and not agent._should_start_quiet_spinner()):
        return None
    face = random.choice(KawaiiSpinner.get_waiting_faces())
    if label is None:
        display_args = _redact_tool_args_for_display(function_name, function_args) or function_args
        label = f"{_tool_row_emoji(function_name, display_args)} {_build_tool_label(function_name, display_args) or function_name}"
    spinner = KawaiiSpinner(f"{face} {label}", spinner_type='dots', print_fn=agent._print_fn)
    spinner.start()
    return spinner


def _finish_quiet_tool_spinner(agent, spinner, function_name: str, function_args: dict, tool_duration: float, result) -> None:
    """Stop the spinner with the cute completion line, or print it when no spinner ran."""
    if spinner or agent._should_emit_quiet_tool_messages():
        cute = _get_cute_tool_message_impl(function_name, function_args, tool_duration, result=result)
        spinner.stop(cute) if spinner else agent._vprint(f"  {cute}")


def _delegate_spinner_label(function_args: dict) -> str:
    action = str(function_args.get("action") or "").strip().lower()
    tasks = function_args.get("tasks")
    if action in ("list", "steer", "stop"):
        return f"🔀 subagent {action}"
    if tasks and isinstance(tasks, list):
        return f"🔀 delegating {len(tasks)} tasks · (/agents to monitor)"
    goal_preview = (function_args.get("goal") or "")[:30]
    return f"🔀 {goal_preview} · (/agents to monitor)" if goal_preview else "🔀 delegating · (/agents to monitor)"


@dataclass
class _SequentialDispatch:
    """How one sequential call executes: the callable plus its spinner/error policy."""

    execute: Callable[[dict], Any]
    spinner: Any = None
    middleware_trace_arg: Optional[list] = None  # forwarded to the middleware runner (registry closure reads it)
    error_result: Optional[Callable[[Exception], str]] = None  # None → exceptions propagate (inline/delegate own failures)
    error_log: str = ""
    handles_keyboard_interrupt: bool = False
    is_delegate: bool = False
    finish_spinner: bool = True
    finish_in_finally: bool = True  # inline tools print their completion line only on success
    transform_applied: bool = False  # True when execute already fired transform_tool_result
    emit_tool_start: bool = True  # False when execute delegates to handle_function_call (which emits after ACP/unwrap)


def _resolve_sequential_dispatch(agent, ref: _ToolCallRef, messages: list) -> _SequentialDispatch:
    """Pick the execute callable for one sequential call and start its spinner. Precedence:
    inline agent-level tools, delegate_task, context-engine tools, memory-provider tools,
    then the registry."""
    function_name, function_args, effective_task_id, tool_call_id, middleware_trace = (
        ref.name, ref.args, ref.task_id, ref.call_id, ref.trace,
    )
    if function_name != "delegate_task" and function_name in INLINE_TOOL_EXECUTORS:
        # Agent-level tools that need live AIAgent state; table shared with invoke_tool.
        inline_executor = INLINE_TOOL_EXECUTORS[function_name]
        inline_ctx = InlineToolContext(effective_task_id=effective_task_id, tool_call_id=tool_call_id, messages=messages)
        return _SequentialDispatch(lambda next_args: inline_executor(agent, next_args, inline_ctx), finish_in_finally=False)
    if function_name == "delegate_task":
        spinner = _start_quiet_tool_spinner(agent, function_name, function_args, label=_delegate_spinner_label(function_args))
        agent._delegate_spinner = spinner
        from tools.arg_validation import call_with_arg_checks
        from tools.registry import registry
        return _SequentialDispatch(
            lambda next_args: call_with_arg_checks(
                registry.get_entry(function_name), next_args, agent._dispatch_delegate_task),
            spinner=spinner, is_delegate=True)
    if is_context_engine_tool(agent, function_name):
        return _SequentialDispatch(
            execute=lambda next_args: agent.context_compressor.handle_tool_call(function_name, next_args, messages=messages),
            spinner=_start_quiet_tool_spinner(agent, function_name, function_args, gate=False),
            error_result=lambda e: json.dumps({"error": f"Context engine tool '{function_name}' failed: {e}"}),
            error_log="context_engine.handle_tool_call raised for %s: %s",
        )
    if is_memory_provider_tool(agent, function_name):
        # Memory-provider tools (hindsight_retain, honcho_search, ...) are not in the registry.
        return _SequentialDispatch(
            execute=lambda next_args: agent._memory_manager.handle_tool_call(
                function_name, next_args,
                caller_gsk=(getattr(agent, "_gateway_session_key", "") or ""),
            ),
            spinner=_start_quiet_tool_spinner(agent, function_name, function_args),
            error_result=lambda e: json.dumps({"error": f"Memory tool '{function_name}' failed: {e}"}),
            error_log="memory_manager.handle_tool_call raised for %s: %s",
        )

    # Registry tools: post hook is owned by this executor (inner observer suppressed).
    def _execute(next_args: dict) -> Any:
        from tools import calls as call_path

        with call_path.suppress_post_tool_call_hook():
            return call_path.handle_function_call(
                function_name,
                next_args,
                effective_task_id,
                tool_call_id=tool_call_id,
                session_id=agent.session_id or "",
                conversation_id=conversation_id(agent),
                turn_id=getattr(agent, "_current_turn_id", "") or "",
                api_request_id=getattr(agent, "_current_api_request_id", "") or "",
                enabled_tools=list(agent.valid_tool_names) if agent.valid_tool_names else None,
                skip_pre_tool_call_hook=True,
                skip_tool_request_middleware=True,
                skip_tool_execution_middleware=True,
                tool_request_middleware_trace=list(middleware_trace),
                enabled_toolsets=getattr(agent, "enabled_toolsets", None),
                disabled_toolsets=getattr(agent, "disabled_toolsets", None),
            )

    return _SequentialDispatch(
        execute=_execute,
        spinner=_start_quiet_tool_spinner(agent, function_name, function_args) if agent.quiet_mode else None,
        middleware_trace_arg=middleware_trace,
        error_result=lambda e: f"Error executing tool '{function_name}': {e}",
        error_log="handle_function_call raised for %s: %s",
        handles_keyboard_interrupt=True,
        finish_spinner=bool(agent.quiet_mode),
        transform_applied=True,  # handle_function_call fires transform_tool_result itself
        emit_tool_start=False,  # handle_function_call emits on_tool_start after ACP edit approval / tool_call unwrap
    )


def _skip_remaining_sequential(agent, messages: list, remaining, effective_task_id: str, *, notice: str, **skip_kwargs) -> bool:
    """Announce an interrupt and append one skipped result per unstarted call; False when
    a flush failed (the caller must stop the batch)."""
    agent._vprint(f"{agent.log_prefix}⚡ Interrupt: skipping {len(remaining)} {notice}", force=True)
    return _append_skipped_tool_results(agent, messages, remaining, effective_task_id, **skip_kwargs)


def _append_invalid_arguments_result(agent, messages: list, ref: _ToolCallRef, parse_error: str) -> bool:
    """Emit + append the parse-error result for a call whose arguments were not a JSON object."""
    ref.emit_invalid_arguments(agent, parse_error)
    messages.append(tag_turn_row(make_tool_result_message(ref.name, parse_error, ref.call_id)))
    return _flush_session_db_after_tool_progress(agent, messages, stage=f"invalid tool arguments {ref.name}")


def _run_sequential_call(
    agent,
    dispatch: _SequentialDispatch,
    ref: _ToolCallRef,
    *,
    scope_block: Optional[str],
    messages: list,
    remaining_calls,
    display_index: int,
    tool_start_time: float,
) -> tuple[_ManagedToolResult, float]:
    """Run one sequential call with its spinner/error policy; returns ``(managed, duration)``.
    KeyboardInterrupt (registry tools only) emits results for THIS and every remaining call
    before re-raising so the tool-call turn keeps matching results (alternation)."""
    _spinner_result = None
    try:
        managed = _run_sequential_tool_execution_middleware(
            agent,
            **dict(ref.middleware_kwargs(), middleware_trace=dispatch.middleware_trace_arg),
            execute=dispatch.execute,
            scope_block=scope_block,
            display_index=display_index,
            emit_tool_start=dispatch.emit_tool_start,
        )
        ref.args = managed.args
        _spinner_result = managed.result
    except KeyboardInterrupt:
        if not dispatch.handles_keyboard_interrupt:
            raise
        # Publish the user-interrupt reason BEFORE emitting, so the hook sees it (as the concurrent path does).
        with contextlib.suppress(Exception):
            agent.interrupt("keyboard interrupt", tool_reason=_REASON_USER_INTERRUPT)
        _spinner_result = ref.emit_cancelled(agent, tool_start_time)
        _append_skipped_tool_results(
            agent, messages, remaining_calls, ref.task_id,
            content=f"[Tool execution cancelled — {{name}} was skipped. {interrupt_skip_wording(agent)}]",
        )
        raise
    except Exception as tool_error:
        if dispatch.error_result is None:
            raise
        function_result = dispatch.error_result(tool_error)
        logger.error(dispatch.error_log, ref.name, tool_error, exc_info=True)
        managed = _ManagedToolResult(result=function_result, args=ref.args, middleware_trace=ref.trace, blocked=False, dispatched=False)
    finally:
        if dispatch.is_delegate:
            agent._delegate_spinner = None
        tool_duration = time.time() - tool_start_time
        if dispatch.finish_spinner and dispatch.finish_in_finally:
            _finish_quiet_tool_spinner(agent, dispatch.spinner, ref.name, ref.args, tool_duration, _spinner_result)
    if dispatch.finish_spinner and not dispatch.finish_in_finally:
        _finish_quiet_tool_spinner(agent, dispatch.spinner, ref.name, ref.args, tool_duration, _spinner_result)
    return managed, tool_duration


def _publish_sequential_result(agent, messages: list, ref: _ToolCallRef, managed: _ManagedToolResult, *, tool_duration: float, index: int, budget: BudgetConfig, transform_applied: bool) -> bool:
    """Terminal hook → observe → commit → completion callbacks/print for one sequential
    result; False when the incremental flush failed (the caller must stop the batch)."""
    ref.args, ref.trace, function_result = managed.args, managed.middleware_trace, managed.result
    _execution_timed_out = isinstance(function_result, (_ToolTimeoutResult, _ToolCancelledResult))
    # Inline-dispatched runtime tools never reach handle_function_call, so the
    # executor owns the one terminal post_tool_call per tool_call_id (the inner
    # observer is suppressed); also stops an abandoned timeout worker reporting late.
    # transform_tool_result follows the observer, unless the dispatch already fired it.
    if not managed.blocked and not _execution_timed_out:
        ref.emit_post(agent, function_result, duration_ms=int(tool_duration * 1000))
        if not transform_applied:
            function_result = apply_transform_tool_result(
                agent, function_name=ref.name, function_args=ref.args, result=function_result,
                effective_task_id=ref.task_id, tool_call_id=ref.call_id,
                duration_ms=int(tool_duration * 1000),
            )
    # Classify the result the model will actually see, i.e. after any transform; the
    # registry and concurrent paths both classify post-transform.
    # Multimodal dict results (_multimodal=True) are not sliceable as strings.
    _result_len = len(function_result) if isinstance(function_result, str) else len(str(function_result))
    _is_error_result, _ = _detect_tool_failure(ref.name, function_result)
    committed = _commit_tool_result(
        agent, messages, ref, function_result,
        budget=budget, tool_duration=tool_duration, is_error=_is_error_result, blocked=managed.blocked,
        effect_disposition=("unknown" if managed.dispatched else "none") if _execution_timed_out else None, observed=True, facts=managed.facts,
        error_preview=lambda res: res[:200] if isinstance(res, str) and not agent.verbose_logging else res,
        success_log_chars=_result_len,
        verbose_text=_multimodal_text_summary,
    )
    if committed is None:
        return False
    function_result, display_function_result, risk_metadata = committed

    # Terminal approval batching (#113158): once this slot's failure is
    # published, the informed consent collected for later slots describes a
    # batch state that no longer holds — flag it so consume_prepared_guard
    # drops their pre-made decisions and the live guard flow re-runs.
    from agent.terminal_approval_batch import mark_batch_outcome
    mark_batch_outcome(_is_error_result or bool(managed.blocked))

    _emit_tool_complete_and_risk(agent, ref, display_function_result, risk_metadata, managed.blocked)
    if _tool_progress_enabled(agent):
        _print_tool_completed(agent, index, tool_duration, function_result)
    return True


def execute_tool_calls_sequential(agent, assistant_message, messages: list, effective_task_id: str, api_call_count: int = 0, *, finalize: bool = True) -> None:
    from types import SimpleNamespace
    from agent.terminal_approval_batch import terminal_approval_batch, terminal_approval_runs
    for calls in terminal_approval_runs(agent, assistant_message.tool_calls):
        with terminal_approval_batch(agent, calls, messages, effective_task_id):
            _execute_tool_calls_sequential(agent, SimpleNamespace(tool_calls=calls), messages, effective_task_id, api_call_count, finalize=False)
        if getattr(agent, "_incremental_persistence_failed", False):
            return
    if finalize:
        _finalize_tool_batch(agent, messages, effective_task_id, len(assistant_message.tool_calls), _budget_for_agent(agent))


def _execute_tool_calls_sequential(agent, assistant_message, messages: list, effective_task_id: str, api_call_count: int = 0, *, finalize: bool = True) -> None:
    """Execute tool calls sequentially (single calls or interactive tools). ``finalize=False``
    skips end-of-batch budget enforcement and /steer injection (the segmented dispatcher
    owns turn-end work)."""
    _tool_budget = _budget_for_agent(agent)  # once per turn, not per result
    tool_calls = assistant_message.tool_calls

    for i, tool_call in enumerate(tool_calls, 1):
        if getattr(agent, "_incremental_persistence_failed", False):
            return
        # Check interrupt BEFORE each tool so a "stop" during the previous one skips the rest.
        if agent._interrupt_requested:
            if not _skip_remaining_sequential(
                agent, messages, tool_calls[i - 1:], effective_task_id,
                notice="tool call(s)",
                content=f"[Tool execution cancelled — {{name}} was skipped. {interrupt_skip_wording(agent)}]",
                emit_cancelled_hook=True,
                hook_id=lambda tc: getattr(tc, "id", "") or "",
                flush_stage="cancelled tool result",
            ):
                return
            break

        pc = _parse_tool_call(agent, tool_call, flatten_probe=True)
        ref = pc.ref(effective_task_id)
        if pc.parse_error is not None:
            if not _append_invalid_arguments_result(agent, messages, ref, pc.parse_error):
                return
            continue

        tool_start_time = time.time()
        dispatch = _resolve_sequential_dispatch(agent, ref, messages)
        managed, tool_duration = _run_sequential_call(
            agent, dispatch, ref,
            scope_block=pc.scope_block,
            messages=messages,
            remaining_calls=tool_calls[i - 1:],
            display_index=i,
            tool_start_time=tool_start_time,
        )
        if not _publish_sequential_result(agent, messages, ref, managed, tool_duration=tool_duration, index=i,
                                          budget=_tool_budget, transform_applied=dispatch.transform_applied):
            return

        if agent._interrupt_requested and i < len(tool_calls):
            if not _skip_remaining_sequential(
                agent, messages, tool_calls[i:], effective_task_id,
                notice="remaining tool call(s)",
                content=f"[Tool execution skipped — {{name}} was not started. {interrupt_skip_wording(agent)}]",
                flush_stage="skipped tool result",
            ):
                return
            break

    if finalize:
        _finalize_tool_batch(agent, messages, effective_task_id, len(tool_calls), _tool_budget)


def plan_tool_execution(agent, tool_calls, effective_task_id: str) -> list[tuple]:
    active_env = get_active_env(effective_task_id)
    cwd = Path(active_env.cwd) if active_env is not None and active_env.cwd else None
    return _plan_tool_batch_segments(tool_calls, agent=agent, execution_cwd=cwd)


def execute_tool_calls_segmented(agent, assistant_message, messages: list, effective_task_id: str, api_call_count: int = 0, segments=None) -> None:
    """Execute a mixed batch as ordered parallel/sequential segments (the ``(kind, calls)``
    plan from ``_plan_tool_batch_segments``), preserving per-call result order and barrier
    boundaries exactly as fully-sequential execution. Turn-end work (budget + /steer) runs
    once here (segments run with ``finalize=False``); each segment executor checks the
    interrupt flag up front, so an interrupt drains later segments with one result per call."""
    from types import SimpleNamespace

    if segments is None:
        segments = plan_tool_execution(agent, assistant_message.tool_calls, effective_task_id)

    for kind, calls in segments:
        if getattr(agent, "_incremental_persistence_failed", False):
            return
        segment_message = SimpleNamespace(tool_calls=list(calls))
        run_segment = execute_tool_calls_concurrent if kind == "parallel" else execute_tool_calls_sequential
        run_segment(agent, segment_message, messages, effective_task_id, api_call_count, finalize=False)
        if getattr(agent, "_incremental_persistence_failed", False):
            return

    total_tools = len(assistant_message.tool_calls)
    if total_tools > 0:
        _finalize_tool_batch(agent, messages, effective_task_id, total_tools, _budget_for_agent(agent))


__all__ = [
    "execute_tool_calls_concurrent",
    "execute_tool_calls_segmented",
    "execute_tool_calls_sequential",
]
