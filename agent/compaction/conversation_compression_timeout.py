"""Host-side timeout orchestration for ``agent.conversation_compression``.

Runs a compression worker on the shared daemon pool under an idle + total-ceiling budget, fence-cancels it
on a stall, retries once on the pinned fallback route (then the deterministic summary), waits out an admitted
commit, and tracks the per-thread host-timeout outcome. Split from the facade (FILE_LINES cap), which
re-exports every name. Names tests and callers patch on ``agent.conversation_compression`` (``time``,
``resolve_context_compression_timeouts``, the pool getter/admission, ``_await_worker_within_budget``, the
fallback-route resolver and retry, ``run_compress_context_with_progress_timeout``) are read through
:func:`_facade` at call time, so a patch there still reaches this code.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import threading
from typing import Any, Callable, Optional

from agent.compaction.conversation_compression_deadline import _prior_timeout_failures
from agent.compaction.conversation_compression_fence import CompressionCommitFence
from agent.compaction.conversation_compression_telemetry import _emit_compression_attempt_telemetry

logger = logging.getLogger("agent.conversation_compression")


def _facade():
    """The facade module, imported lazily: it imports this module at load time."""
    import agent.conversation_compression as facade
    return facade


def _monotonic() -> float:
    """``time.monotonic()`` read through the facade, so a patched ``agent.conversation_compression.time`` drives it."""
    return _facade().time.monotonic()


# Unlike explicit_interrupt, a /stop after the stall window arms the durable backoff (no automatic re-entry).
# Distinct from ``explicit_interrupt``: a /stop that arrived after the summary stream had already crossed
# the no-progress stall window (#96775). Ordinary early /stop stays cooldown-neutral; this class arms the
# durable backoff so the next automatic turn does not re-enter the same stalled strategy.
STALL_INTERRUPTED_FAILURE_CLASS = "stall_interrupted"

# Daemon pool so a fence-cancelled hung worker cannot block interpreter exit; never shut down per call.
_compress_timeout_executor = None
_compress_timeout_executor_lock = threading.Lock()

# Overrun waits proceed in bounded slices so each window logs (escalating); clamped to ceiling for tiny values.
_COMMIT_OVERRUN_WAIT_SLICE_SECONDS = 30.0

# A worker exiting within the grace proves no provider call is in flight, so its lease may be released even
# on the total-ceiling path; one that doesn't exit is orphaned behind the poison fence and keeps its lease.
# Bounded grace given to a fence-cancelled compression worker to actually exit before the host moves on
# (#97488).
_CANCELLED_WORKER_TEARDOWN_GRACE_SECONDS = 5.0


def _join_cancelled_worker(future: Any, grace_seconds: float) -> bool:
    """Best-effort bounded join of a fence-cancelled compression worker.
    Returns True when the future settled within ``grace_seconds`` (thread provably exited); False for a
    still-running worker, which the caller must treat as an orphan behind the poison fence."""
    grace = 0.0
    with contextlib.suppress(TypeError, ValueError):
        grace = max(float(grace_seconds), 0.0)
    try:
        future.result(timeout=grace)
        return True
    except concurrent.futures.TimeoutError:
        # Aliases builtin TimeoutError (3.11+): also raised when the worker DIED with a timeout-class
        # error. That worker has exited, so report it settled or the caller orphans the lease (#63892).
        return future.done()
    except concurrent.futures.CancelledError:
        # Never started; nothing can be in flight.
        return True
    except Exception:
        # The host already chose the fallback result; the fence keeps the failed attempt from touching state.
        logger.debug("cancelled compression worker exited with an exception", exc_info=True)
        return True



# Pool size and admission cap (the facade's ``_try_admit_compression_job`` caps admissions at this count).
_COMPRESS_EXECUTOR_MAX_WORKERS = 4


def _get_compress_timeout_executor():
    """Return the process-wide compress-timeout DaemonThreadPoolExecutor."""
    global _compress_timeout_executor
    executor = _compress_timeout_executor
    if executor is not None:
        return executor
    from agent.daemon_pool import DaemonThreadPoolExecutor
    with _compress_timeout_executor_lock:
        if _compress_timeout_executor is None:
            # Small pool sized for live compress + cancelled workers winding down, not asyncio's min(32, cpu+4).
            _compress_timeout_executor = DaemonThreadPoolExecutor(
                max_workers=_COMPRESS_EXECUTOR_MAX_WORKERS, thread_name_prefix="compress-ctx-timeout"
            )
        return _compress_timeout_executor


def compression_attempt_stalled(
    *, commit_fence: Optional[CompressionCommitFence], started_at: float, idle_timeout_seconds: Optional[float] = None
) -> bool:
    """Return whether a pre-commit cancel landed after the stall window.
    An early ``/stop`` stays cooldown-neutral; an interrupt after the inactivity budget counts as a stall so
    the next automatic turn does not blindly retry.

    When the fence (or, without a fence, the attempt clock) has already sat idle for the configured
    compression inactivity budget, the interrupt is a stalled attempt — the same condition the host timeout
    uses — and the next automatic turn must not blindly retry that strategy (#96775).
    """
    idle = idle_timeout_seconds
    if idle is None:
        idle, _ceiling = _facade().resolve_context_compression_timeouts()
    try:
        idle = float(idle)
    except (TypeError, ValueError):
        return False
    if idle <= 0:
        return False
    if commit_fence is not None:
        try:
            return float(commit_fence.seconds_since_progress()) >= idle
        except Exception:
            return False
    try:
        return (_monotonic() - float(started_at)) >= idle
    except (TypeError, ValueError):
        return False


def _stall_source_fingerprint(agent: Any, messages: Any, approx_tokens: Optional[int]) -> str:
    """Identity of the stalled source context + summary strategy."""
    compressor = getattr(agent, "context_compressor", None)
    model = getattr(compressor, "summary_model", None) or getattr(agent, "model", None) or ""
    n_messages = len(messages) if isinstance(messages, list) else 0
    tokens = 0
    with contextlib.suppress(TypeError, ValueError):
        tokens = int(approx_tokens or 0)
    return f"msgs={n_messages}:tokens={tokens}:model={model}"


def _record_stall_interrupted_backoff(
    agent: Any, *, commit_fence: Optional[CompressionCommitFence], started_at: float, messages: Any,
    approx_tokens: Optional[int],
) -> bool:
    """Persist a stall-interrupted cooldown after snapshot restore.
    Must run *after* ``_restore_compressor_attempt_state`` so rollback cannot wipe the new row. Returns True
    when the backoff was recorded."""
    if not compression_attempt_stalled(commit_fence=commit_fence, started_at=started_at):
        return False
    compressor = getattr(agent, "context_compressor", None)
    # Same timeout cooldown ladder as summary-LLM timeouts (#62452): avoid re-burning the full idle budget
    # every turn.
    record = getattr(compressor, "record_timeout_failure", None)
    if not callable(record):
        return False
    error = f"{STALL_INTERRUPTED_FAILURE_CLASS}:{_stall_source_fingerprint(agent, messages, approx_tokens)}"
    try:
        record(error, failure_kind="stall_interrupted")
    except Exception:
        logger.debug("stall-interrupted compression cooldown persist failed", exc_info=True)
        return False
    logger.info(
        "Recorded stall-interrupted compression backoff (session=%s, %s)", getattr(agent, "session_id", None) or "none",
        error,
    )
    return True


def resolve_compression_fallback_route() -> Optional[dict]:
    """Return the first usable ``auxiliary.compression.fallback_chain`` entry.
    The aux client applies the chain only from its exception handler, so a silent stall never reaches it; this
    pins the route onto one bounded retry instead. Only the first complete entry: if it errors, the aux
    client's own exception path walks the rest. ``None`` when none is usable (skip compression)."""
    try:
        from agent.auxiliary_client import _fallback_entry_api_key, _get_auxiliary_task_config
        chain = _get_auxiliary_task_config("compression").get("fallback_chain")
    except Exception:
        logger.debug("compression fallback_chain lookup failed", exc_info=True)
        return None
    if not isinstance(chain, list):
        return None
    for index, entry in enumerate(chain):
        if not isinstance(entry, dict):
            continue
        provider = str(entry.get("provider") or "").strip()
        model = str(entry.get("model") or "").strip()
        # Both are required to name a route. _resolve_fallback_entry applies
        # the same rule when the aux client walks this chain itself.
        if not provider or not model:
            continue
        try:
            api_key = _fallback_entry_api_key(entry)
        except Exception:
            logger.debug("compression fallback_chain[%d] api key resolution failed", index, exc_info=True)
            api_key = None
        from agent.auxiliary_client import _coerce_positive_timeout
        timeout = _coerce_positive_timeout(entry.get("timeout"))
        return {
            "label": f"fallback_chain[{index}]({provider})",
            "provider": provider,
            "model": model,
            "base_url": str(entry.get("base_url") or "").strip() or None,
            "api_key": api_key or None,
            "api_mode": str(entry.get("api_mode") or entry.get("transport") or "").strip() or None,
            "timeout": timeout,
        }
    return None


def _stall_retry_routes(escalate_deterministic: bool) -> list:
    """Pinned routes for the stall retry, in order: the configured chain entry, then (only once a
    stall-class backoff has already burned a window in this session) the deterministic fallback summary."""
    routes = [route for route in (_facade().resolve_compression_fallback_route(),) if route is not None]
    if escalate_deterministic:
        from agent.context_compressor import DETERMINISTIC_SUMMARY_ROUTE
        routes.append(dict(DETERMINISTIC_SUMMARY_ROUTE))
    return routes


def _retry_compression_on_fallback_chain(
    *, worker: Callable[[CompressionCommitFence], tuple[list, str]], messages: list,
    system_prompt_fallback: Any, idle_timeout_seconds: float, total_ceiling_seconds: float,
    precommit_deadline_monotonic: float,
    on_commit_overrun: Optional[Callable[[float, float], None]] = None,
    on_timeout_cause: Optional[Callable[[bool, bool], None]] = None, telemetry_agent: Any = None,
    new_fence: Optional[Callable[[], CompressionCommitFence]] = None, escalate_deterministic: bool = False,
    hard_deadline_monotonic: Optional[float] = None,
) -> Optional[tuple[list, str]]:
    """Re-run an aborted compression with the summary route pinned: once on the configured chain entry,
    then — when ``escalate_deterministic`` (a stall backoff already burned one idle window this session,
    #112420) — once with the summary LLM skipped so compress() commits its deterministic fallback summary.
    Returns ``(messages, system_prompt)`` on real compression, else ``None`` and the caller degrades as
    before. The entry's ``timeout`` sets the idle window. Re-runs the whole worker, so pre-compression
    callbacks must be idempotent.

    A summary-model retry spends only the primary's REMAINING pre-commit budget
    (``precommit_deadline_monotonic``, shared with the primary attempt), so a stalled primary plus a
    stalled fallback cannot each burn a full ceiling; when the budget is spent the retry is skipped. The
    entry's own ``timeout`` (when declared) still sets the retry's idle window (#62452), clamped to that
    remaining budget. The deterministic route makes no provider call, so it keeps its own budget: it is
    the over-window last resort (#114594) and must not be starved by the routes that stalled before it.
    Known limitation (accepted, #96634 review): the retry re-runs the COMPLETE worker, which repeats
    memory/plugin pre-compression callbacks. Built-in callbacks are idempotent (re-reads and overwrites of
    attempt-scoped state); third-party plugin callbacks are advised to be. Splitting the worker to resume
    mid-pipeline would couple this path to every host's callback ordering — deliberately out of scope.
    """
    # An explicit stop is not a stalled route. The retry worker would abort on
    # the same event anyway, but starting one at all makes /stop look ignored.
    hard_cancel = getattr(telemetry_agent, "_hard_interrupt_requested", None)
    if callable(getattr(hard_cancel, "is_set", None)) and hard_cancel.is_set():
        return None
    for route in _stall_retry_routes(escalate_deterministic):
        recovered = _run_pinned_compression_retry(
            route, worker=worker, messages=messages, system_prompt_fallback=system_prompt_fallback,
            idle_timeout_seconds=idle_timeout_seconds, total_ceiling_seconds=total_ceiling_seconds,
            precommit_deadline_monotonic=precommit_deadline_monotonic,
            on_commit_overrun=on_commit_overrun, on_timeout_cause=on_timeout_cause, telemetry_agent=telemetry_agent,
            new_fence=new_fence, hard_deadline_monotonic=hard_deadline_monotonic,
        )
        if recovered is not None:
            return recovered
    return None


def _run_pinned_compression_retry(
    route: dict, *, worker: Callable[[CompressionCommitFence], tuple[list, str]], messages: list,
    system_prompt_fallback: Any, idle_timeout_seconds: float, total_ceiling_seconds: float,
    precommit_deadline_monotonic: float,
    on_commit_overrun: Optional[Callable[[float, float], None]], on_timeout_cause: Optional[Callable[[bool, bool], None]],
    telemetry_agent: Any, new_fence: Optional[Callable[[], CompressionCommitFence]],
    hard_deadline_monotonic: Optional[float] = None,
) -> Optional[tuple[list, str]]:
    """One bounded re-run of ``worker`` with ``route`` pinned; ``None`` when it produced no compression."""
    deterministic = route.get("deterministic") is True
    if not deterministic and _monotonic() >= precommit_deadline_monotonic:
        logger.info(
            "Skipping compression stall fallback on %s: the shared pre-commit ceiling is spent", route["label"],
        )
        return None
    # The aborted fence refuses all commits; mint a fresh one via the host factory
    # so a /stop during the retry serializes against THIS attempt's commit boundary.
    retry_fence = None
    if new_fence is not None:
        try:
            retry_fence = new_fence()
        except Exception:
            logger.warning(
                "compression stall-fallback fence factory failed; the retry "
                "will run on an unpublished fence (a /stop mid-retry cannot serialize against its commit boundary)",
                exc_info=True,
            )
    if not isinstance(retry_fence, CompressionCommitFence):
        logger.warning(
            "compression stall-fallback retry running on an unpublished fence; "
            "hard-interrupt admission will read the aborted attempt's fence rather than the retry's commit boundary"
        )
        retry_fence = CompressionCommitFence(monotonic=_monotonic)
    idle = float(route.get("timeout") or idle_timeout_seconds)
    if deterministic:
        # No provider call to stall on: its own budget, not the leftover the stalled routes left.
        ceiling, deadline = max(float(total_ceiling_seconds), idle), None
    else:
        ceiling, deadline = precommit_deadline_monotonic - _monotonic(), precommit_deadline_monotonic
        if ceiling <= 0:
            retry_fence.revoke_commit_admission()
            logger.info(
                "Skipping compression stall fallback on %s: its setup spent the shared pre-commit ceiling",
                route["label"],
            )
            return None
        idle = min(idle, ceiling)
    if deterministic:
        logger.warning(
            "Context compression stalled on every summary route — committing the %s (no summary model) "
            "before continuing without compression", route["label"],
        )
    else:
        logger.warning(
            "Context compression stalled on the configured summary route — "
            "retrying once on %s (%s) within %.1fs of the shared pre-commit budget before continuing "
            "without compression", route["label"], route["model"], ceiling,
        )
    compressor = getattr(telemetry_agent, "context_compressor", None)
    streak_before = getattr(compressor, "_fallback_compression_streak", 0)
    try:
        from agent.context_compressor import pin_summary_route
        with pin_summary_route(route):
            result_msgs, result_prompt = _facade().run_compress_context_with_progress_timeout(
                worker=worker, messages=messages, system_prompt_fallback=system_prompt_fallback,
                idle_timeout_seconds=idle, total_ceiling_seconds=ceiling, on_commit_overrun=on_commit_overrun,
                on_timeout_cause=on_timeout_cause, fence=retry_fence, telemetry_agent=telemetry_agent,
                stall_fallback=False, precommit_deadline_monotonic=deadline,
                hard_deadline_monotonic=None if deterministic else hard_deadline_monotonic,
            )
    except Exception:
        # The primary already failed; a failing fallback must degrade, never
        # turn "continue without compression" into a raised turn.
        logger.warning("Context compression fallback attempt on %s failed", route["label"], exc_info=True)
        return None
    if result_msgs is messages:
        # Aborted or no-op: the worker hands back the caller's own list.
        logger.warning(
            "Context compression fallback attempt on %s produced no compression; continuing without compression",
            route["label"],
        )
        return None
    # A pinned summary call that failed still commits (static fallback summary under the default
    # abort_on_summary_failure=false); the streak bump is the post-commit tell. Never call that "recovered".
    streak_after = getattr(compressor, "_fallback_compression_streak", 0)
    if deterministic or (isinstance(streak_after, int) and isinstance(streak_before, int) and streak_after > streak_before):
        logger.warning(
            "Context compression committed a deterministic fallback summary on %s after the primary summary route "
            "stalled (no summary model produced output)", route["label"],
        )
    else:
        logger.info("Context compression recovered on %s after the primary summary route stalled", route["label"])
    return result_msgs, result_prompt


def _await_worker_within_budget(
    future: Any, fence: CompressionCommitFence, *, idle: float, ceiling: float, wait_started: float
) -> tuple[bool, Any]:
    """Poll ``future`` under the idle budget + ceiling; ``(True, result)`` when it settled."""
    while True:
        # The fence deadline moves: prompt reading on llama-server pushes it back.
        remaining_ceiling = (fence.deadline_monotonic or wait_started + ceiling) - _monotonic()
        if remaining_ceiling <= 0:
            return False, None
        # Charge idle budget from LAST PROGRESS, not slice start, or silence could approach 2x the budget.
        since_progress = fence.seconds_since_progress()
        wait_slice = min(max(idle - since_progress, 0.005), remaining_ceiling)
        try:
            return True, future.result(timeout=wait_slice)
        except concurrent.futures.TimeoutError:
            # Aliases builtin TimeoutError (3.11+): also fires when the WORKER died with one (#63892).
            # A settled future never unsettles — re-waiting spun ~2k iter/s; take the stall path now.
            if future.done():
                exc = future.exception()
                if exc is None:
                    return True, future.result()
                logger.info("Context compression worker exited with %r — taking the stall path", exc)
                return False, None
            waited = _monotonic() - wait_started
            since_progress = fence.seconds_since_progress()
            if not fence.deadline_exceeded and since_progress < idle:
                logger.info(
                    "Context compression still streaming after %.0fs (last progress %.1fs ago) — extending wait (ceiling %.0fs)",
                    waited, since_progress, ceiling,
                )
                continue
            return False, None


def _await_in_flight_commit(
    future: Any, *, ceiling: float, wait_started: float, on_commit_overrun: Optional[Callable[[float, float], None]]
) -> Any:
    """begin_commit won the race: the SessionDB mutation cannot be fence-cancelled, so wait
    in bounded slices, logging (escalating) + surfacing once via ``on_commit_overrun``
    WHILE the commit hangs. Never silently hung or abandoned.
    """
    overrun_surfaced = False
    overrun_reports = 0
    while True:
        waited = _monotonic() - wait_started
        remaining = ceiling - waited
        if remaining <= 0:
            # Bounded increments so each overrun window is visible in logs rather than one silent unbounded block.
            remaining = min(_COMMIT_OVERRUN_WAIT_SLICE_SECONDS, max(ceiling, 0.05))
            overrun_reports += 1
            log = logger.warning if overrun_reports <= 2 else logger.error
            log(
                "Context compression SessionDB commit still running "
                "%.1fs past the total ceiling (waited %.1fs, ceiling %.1fs); commit cannot be abandoned mid-flight — "
                "continuing to wait (check SessionDB health if this persists)", waited - ceiling, waited,
                ceiling,
            )
            if not overrun_surfaced and on_commit_overrun is not None:
                overrun_surfaced = True
                with _facade()._swallow('compress_context commit-overrun callback failed', exc_info=True):
                    on_commit_overrun(waited, ceiling)
        try:
            return future.result(timeout=remaining)
        except concurrent.futures.TimeoutError:
            # Aliases builtin TimeoutError (3.11+): also fires when the commit worker died with one (#63892).
            # A settled future never unsettles — this ceiling-less loop spun forever; re-raise the worker's error.
            if future.done():
                return future.result()
            # Commit-phase progress is informative only — the commit must complete; loop
            # and re-report with the updated overrun window.
            continue


def _cancel_or_join_worker(fence: CompressionCommitFence) -> bool:
    """Cancel pre-commit; ``False`` when an admitted commit owns the fence (caller waits)."""
    while True:
        # begin_commit holds the fence lock until finish_commit, so try_cancel spins
        # forever on a hung commit; lock-free marker makes the overrun loop reachable.
        if fence.commit_in_flight:
            return False
        cancelled = fence.try_cancel_before_commit()
        if cancelled is not None:
            return cancelled
        # Fence is held only transiently here, but that window rides SessionDB write
        # patience (seconds). 25ms keeps sub-tick latency without a 1kHz spin.
        _facade().time.sleep(0.025)


def _release_cancelled_worker(
    future: Any, fence: CompressionCommitFence, *, total_exhausted: bool, ceiling: float
) -> None:
    """Idle-timeout unwind: free the worker's durable lease via the holder-qualified hook.
    Total-ceiling only: bounded grace for the worker to exit (it checks the fence between provider phases; an
    uninterruptible call is orphaned). Idle-stall skips the join: the worker is hung, the fallback needs a
    prompt return, the fence guards."""
    if total_exhausted:
        grace = min(_CANCELLED_WORKER_TEARDOWN_GRACE_SECONDS, ceiling)
        if _join_cancelled_worker(future, grace):
            # Worker provably exited: no provider call can outlive this attempt, so lease
            # retention is unneeded and a retry cannot overlap.
            fence.allow_cancelled_lock_release()
        else:
            logger.warning(
                "Cancelled compression worker did not exit within %.1fs "
                "grace — orphaning it behind the poison fence (late result will be discarded); retaining the session "
                "compression lease until it exits so no new attempt overlaps it", grace,
            )
    fence.release_cancelled_compression_lock()


def run_compress_context_with_progress_timeout(
    *, worker: Callable[[CompressionCommitFence], tuple[list, str]], messages: list,
    system_prompt_fallback: Any, idle_timeout_seconds: float, total_ceiling_seconds: float,
    on_timeout: Optional[Callable[[float, float, float], None]] = None,
    on_timeout_cause: Optional[Callable[[bool, bool], None]] = None,
    on_commit_overrun: Optional[Callable[[float, float], None]] = None,
    fence: Optional[CompressionCommitFence] = None, telemetry_agent: Any = None, stall_fallback: bool = True,
    new_fence: Optional[Callable[[], CompressionCommitFence]] = None,
    fallback_worker: Optional[Callable[[CompressionCommitFence], tuple[list, str]]] = None,
    request_exceeds_window: bool = False,
    precommit_deadline_monotonic: Optional[float] = None,
    hard_deadline_monotonic: Optional[float] = None,
) -> tuple[list, str]:
    """Run ``worker(fence)`` under a sync progress-aware (idle + ceiling) timeout.
    Budgets bound the PRE-commit phase only: an admitted commit always completes (overrun logged, surfaced
    once via ``on_commit_overrun``). A pre-commit cancel returns ``(messages, system_prompt_fallback)`` (lazy
    callable), detaching the worker; a stall first retries the chain once on ``new_fence``, then on_timeout.
    ``request_exceeds_window``: the request this compaction must shrink is above the model's context
    window, so "continue without compression" is not an option — a stall escalates to the deterministic
    fallback summary on the FIRST timeout instead of waiting for a prior stall in the session (#114594).
    ``precommit_deadline_monotonic``: an absolute deadline inherited from an earlier attempt (the stall
    retry passes the primary's), clamping this attempt's ceiling so the attempts share one budget.
    ``hard_deadline_monotonic``: an outer limit prompt reading cannot extend; the fallback retry inherits it."""
    if idle_timeout_seconds <= 0:
        raise ValueError(
            "run_compress_context_with_progress_timeout requires "
            "idle_timeout_seconds > 0; call compress_context directly to disable"
        )

    def _resolve_fallback_prompt() -> str:
        return system_prompt_fallback() if callable(system_prompt_fallback) else system_prompt_fallback

    ceiling = max(float(total_ceiling_seconds), float(idle_timeout_seconds))
    idle = float(idle_timeout_seconds)
    # An over-window request cannot be sent uncompressed, so a summary that keeps streaming while
    # reclaiming nothing must not hold the host (and the Desktop UI) to the full ceiling: bound the
    # pre-commit wait to one inactivity budget (``compression.context_timeout_seconds``) and let the
    # first-stall deterministic fallback below carry the compaction (#116472: a 600s trickle froze
    # the Desktop for 10 minutes per turn).
    if request_exceeds_window:
        ceiling = idle
    unclamped_ceiling, unclamped_idle = ceiling, idle
    wait_started = _monotonic()
    deadline = wait_started + ceiling if precommit_deadline_monotonic is None else precommit_deadline_monotonic
    precommit_deadline_monotonic = min(deadline, hard_deadline_monotonic or float("inf"))
    ceiling = min(ceiling, float(precommit_deadline_monotonic) - wait_started)
    if ceiling <= 0:
        if fence is not None:
            fence.revoke_commit_admission()
        return messages, _resolve_fallback_prompt()
    idle = min(idle, ceiling)
    fence = fence if fence is not None else CompressionCommitFence(monotonic=_monotonic)
    fence.cap_deadline_monotonic(hard_deadline_monotonic)
    fence.set_precommit_deadline_monotonic(precommit_deadline_monotonic)
    # Read BEFORE this attempt runs: the host's ``stalled`` record and the cancelled worker's
    # ``stall_interrupted`` record both land during the unwind below, and this stall must not count as
    # One prior timeout-class failure = the route already burned a full idle window. An over-window request
    # cannot be sent unchanged, so it earns the deterministic fallback on its first stall (#114594).
    escalate_deterministic = stall_fallback and (
        request_exceeds_window or _prior_timeout_failures(telemetry_agent) >= 1
    )
    # Sync mirror of gateway hygiene's run_in_executor + wait_for loop: offload,
    # poll idle budget + ceiling, fence-cancel on timeout so no late commit lands.
    from tools.context import propagate_context_to_thread
    executor = _facade()._get_compress_timeout_executor()
    # Refuse rather than queue when the pool is full: a queued job would wait out
    # its budget unstarted and run stale later. Skip compression this cycle.
    # A queued job would silently wait out its whole budget without starting and stay eligible to run as a
    # stale cancelled job when a worker recovers. Fail fast: continue without compression this cycle. See
    # #76354.
    if not _facade()._try_admit_compression_job():
        logger.warning(
            "Context compression pool saturated (%d workers busy) — refusing new compression this cycle and continuing without "
            "compression. Wedged workers are fence-cancelled and free their "
            "slot when they return; if this persists, check the summary provider health.",
            _COMPRESS_EXECUTOR_MAX_WORKERS,
        )
        # Saturation refusals must hit the same telemetry stream as other failures, or
        # a wedged pool looks like compression simply stopped being attempted.
        if telemetry_agent is not None:
            _emit_compression_attempt_telemetry(
                telemetry_agent, started_at=_monotonic(), commit_status="aborted", split_status="aborted",
                failure_class="pool_saturated", include_last_telemetry=False,
            )
        return messages, _resolve_fallback_prompt()

    def _fence_gated_worker(worker_fence: CompressionCommitFence):
        # An admitted job may start after the host stopped waiting; check the fence
        # BEFORE summary work so a stale job never burns an LLM call.
        if worker_fence.deadline_exceeded:
            raise concurrent.futures.TimeoutError("compression deadline expired before worker start")
        if worker_fence.is_cancelled:
            logger.info("Skipping stale compression job: fence cancelled before start")
            return messages, ""
        return worker(worker_fence)

    # Bare pool workers start with an empty ContextVar map; propagate the
    # parent conversation/approval context into the worker.
    try:
        future = executor.submit(propagate_context_to_thread(_fence_gated_worker), fence)
    except BaseException:
        _facade()._release_compression_admission()
        raise
    future.add_done_callback(_facade()._release_compression_admission)
    # EVERY host unwind must revoke commit admission or a detached worker could
    # later mutate durable state; handled_exit marks paths that settle it themselves
    handled_exit = False

    def _is_unchanged_snapshot(result: Any) -> bool:
        # A worker that observed the deadline/cancel returns the SAME messages object it was handed.
        return result[0] is messages

    def _recover_from_stall() -> tuple[list[dict[str, Any]], str]:
        """One stall-fallback ladder for every host-side stall exit (idle timeout, settled-at-deadline
        no-op, post-cancel unchanged commit): retry chain, then on_timeout, then the degraded prompt."""
        # Sample before the retry chain so the reported wait is the stall itself, not stall + retry.
        # #76354 S3 analogue: silence is charged from the LAST PROGRESS event, not from the start of
        # this wait slice, or progress early in a previous slice would let silence approach 2x idle.
        waited = _monotonic() - wait_started
        since_progress = fence.seconds_since_progress()
        # Lease is free, so run the fallback BEFORE on_timeout: that callback records
        # the summary-failure cooldown, which would no-op the retry's summary call.
        if stall_fallback:
            recovered = _facade()._retry_compression_on_fallback_chain(
                worker=fallback_worker or worker, messages=messages, system_prompt_fallback=system_prompt_fallback,
                idle_timeout_seconds=unclamped_idle, total_ceiling_seconds=unclamped_ceiling,
                # Prompt reading moves the fence deadline after the primary armed it.
                precommit_deadline_monotonic=fence.deadline_monotonic or precommit_deadline_monotonic,
                on_commit_overrun=on_commit_overrun,
                on_timeout_cause=on_timeout_cause, telemetry_agent=telemetry_agent, new_fence=new_fence,
                escalate_deterministic=escalate_deterministic, hard_deadline_monotonic=hard_deadline_monotonic,
            )
            if recovered is not None:
                return recovered
        if on_timeout is not None:
            with _facade()._swallow('compress_context timeout callback failed', exc_info=True):
                on_timeout(idle, waited, since_progress)
        else:
            logger.warning(
                "Context compression made no progress for %.1fs (total wait %.1fs, ceiling %.1fs); continuing without "
                "compression", since_progress, waited, ceiling,
            )
        return messages, _resolve_fallback_prompt()

    try:
        settled, result = _facade()._await_worker_within_budget(
            future, fence, idle=idle, ceiling=ceiling, wait_started=wait_started
        )
        if settled:
            handled_exit = True
            # The deadline is visible to the worker as well as the host. A cooperative summary call can
            # observe it, unwind, and return the unchanged snapshot just BEFORE future.result() times out.
            # Treat that settled no-op exactly like the host-side stall path; otherwise whether the
            # deterministic fallback runs depends on a thread-scheduling race at the deadline.
            if stall_fallback and fence.deadline_exceeded and _is_unchanged_snapshot(result):
                if on_timeout_cause is not None:
                    with _facade()._swallow('compress_context timeout-cause callback failed', exc_info=True):
                        on_timeout_cause(True, fence.progress_observed)
                return _recover_from_stall()
            return result

        # F6: a not-yet-started future must not linger as a stale queued job.
        # cancel() is a no-op for a running worker (fence handles that path).
        future.cancel()
        total_exhausted = fence.deadline_exceeded
        # #97488 teardown (total-ceiling path only): give the cancelled worker a bounded grace to actually
        # exit before this host moves on. The worker checks the poison fence between provider phases, so a
        # cooperative worker exits quickly; an uninterruptible provider call is orphaned behind the fence
        # after the grace elapses (its late result is discarded and cannot touch session state). The
        # idle-stall path intentionally skips the join: its worker is by definition silent/hung, the
        # stall-fallback retry below needs a prompt host return (pinned by the #76354 S3 latency contract),
        # and the fence poison + attempt-generation supersession already protect state against its late
        # unwind.
        if total_exhausted:
            # A total-ceiling candidate may be unwinding a healthy provider call; keep its
            # lease until it exits so no other attempt overlaps the unchanged source.
            fence.retain_compression_lock_until_worker_done()
        if on_timeout_cause is not None:
            with _facade()._swallow('compress_context timeout-cause callback failed', exc_info=True):
                on_timeout_cause(total_exhausted, fence.progress_observed)
        if not _cancel_or_join_worker(fence):
            result = _await_in_flight_commit(
                future, ceiling=max(ceiling, fence.deadline_monotonic - wait_started) if fence.deadline_monotonic is not None else ceiling, wait_started=wait_started,
                on_commit_overrun=on_commit_overrun)
            handled_exit = True
            # The cancelled worker can race the host into its commit section while unwinding a stalled
            # summary.  When that commit is only the unchanged snapshot, returning it here skips the
            # stall-fallback ladder entirely (the over-window first-stall test then flakes).  The worker is
            # settled and its lease is free at this point, so retry exactly as the pre-commit cancel path
            # does.  A real compression result remains authoritative and returns immediately.
            if stall_fallback and _is_unchanged_snapshot(result):
                return _recover_from_stall()
            return result

        # Idle-timeout: cancel won pre-commit. Also free the worker's durable lease via
        # the holder-qualified hook so a NEW compressor can acquire at once (no ABA).
        handled_exit = True
        _release_cancelled_worker(future, fence, total_exhausted=total_exhausted, ceiling=ceiling)
        # Leave the future on the shared pool: fence cancel won, so a late
        # commit cannot land (same detachment model as gateway hygiene).
        return _recover_from_stall()
    finally:
        if not handled_exit:
            # Any unwind while waiting: revoke commit admission and release the worker's
            # lease before the host unwinds, so the detached worker can never publish.
            fence.revoke_commit_admission()


def _get_context_compression_timeout_state(
    agent: Any, *, create: bool
) -> Optional[tuple[Any, Optional[threading.local]]]:
    """Return the stable lock and thread-local timeout state for an agent."""
    try:
        attributes = vars(agent)
    except TypeError:
        return None
    lock = attributes.setdefault("_context_compression_timeout_state_lock", threading.Lock())
    with lock:
        state = attributes.get("_context_compression_timeout_state")
        if create and not isinstance(state, threading.local):
            state = threading.local()
            attributes["_context_compression_timeout_state"] = state
        return lock, state if isinstance(state, threading.local) else None


def _set_context_compression_timeout_outcome(agent: Any, timed_out: bool) -> None:
    """Write this thread's owned-compression timeout outcome.
    The ``agent._last_compression_timed_out`` mirror stays authoritative for minimal agent doubles that do not
    support ``vars()``."""
    lock, state = _get_context_compression_timeout_state(agent, create=True) or (None, None)
    if state is None:
        agent._last_compression_timed_out = timed_out
        return
    with lock:
        state.timed_out = timed_out
        agent._last_compression_timed_out = timed_out


def reset_context_compression_timeout_outcome(agent: Any) -> None:
    """Clear the current thread's owned-compression timeout outcome."""
    _set_context_compression_timeout_outcome(agent, False)


def mark_context_compression_timed_out(agent: Any) -> None:
    """Mark the current owned compression as host-timed-out."""
    _set_context_compression_timeout_outcome(agent, True)


def context_compression_timed_out(agent: Any) -> bool:
    """Return whether this thread's owned compression hit its host timeout.
    Thread-local so overlapping automatic/manual entrypoints cannot hide each other's timeout; attribute
    fallback for minimal doubles; reads type-pinned."""
    locked_state = _get_context_compression_timeout_state(agent, create=False)
    if locked_state is not None:
        lock, state = locked_state
        with lock:
            if isinstance(state, threading.local):
                return getattr(state, "timed_out", None) is True
    return getattr(agent, "_last_compression_timed_out", None) is True
