"""Compaction locking: lock attestation, deadlines, commit fence, durable lease and timeout guard.

One module that no release or canary shipped, so a process that outlived ``hermes update`` never gets
a stale copy of it through an old path's shim. Importing it loads only the standard library: every
first-party dependency is imported inside the function that uses it. Process-wide state (context
variables, the attestation table, the timeout executor) and classes checked with ``isinstance`` are
taken over from the old module when a process that started before the update already loaded it.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import math
import sys
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from agent.context_engine.host import CompactionLifecycle

_T = TypeVar("_T")

# Every path that owned each piece of state before the collapse, newest first.
_ATTESTATION_PATHS = ("agent.compaction.compression_lock_attestation", "agent.compression_lock_attestation")
_DEADLINE_PATHS = ("agent.compaction.conversation_compression_deadline", "agent.conversation_compression_deadline")
_FENCE_PATHS = ("agent.compaction.conversation_compression_fence",)
_TIMEOUT_PATHS = ("agent.compaction.conversation_compression_timeout",)


def _prior_state(name: str, kind: type | tuple[type, ...], paths: tuple[str, ...], default: _T) -> _T:
    """``name`` from the first old module in ``sys.modules`` that really holds it as a ``kind``, else ``default``.

    A forwarding shim still executing (its import is what loads this module) sits in ``sys.modules``
    without the attribute, so it is skipped instead of shadowing the real old module behind it.
    """
    for path in paths:
        module = sys.modules.get(path)
        value: Any = module.__dict__.get(name) if module is not None else None
        if isinstance(value, kind):
            return value
    return default


# --- compression_lock_attestation -----------------------------------------------------------------
# Compression lock holders in this process that are proven safe for a concurrent append.
#
# A turn may start while another attempt still holds the session's compression lock only when the
# attempt cannot lose that turn's rows. An in-place attempt with a captured lease watermark is the one
# such case: its commit archives up to the watermark and keeps every later row live. A rotating
# attempt falls back to a pre-flush tail ceiling only for older owners, so it is not attested for
# zero-wait credit. An attempt whose watermark capture failed
# archives everything. A holder from another process cannot be identified at all. Each attempt attests
# here itself, after it captures the watermark for its own fixed mode, and withdraws when it releases
# the lock. Configuration is never read.
#
# An attestation also lapses at the attempt's initial lease expiry, read before the lock claim, so it
# never outlives the row's first ``expires_at``: past that instant a successor may reclaim the row by
# TTL while this attempt has not released (a failed refresher never withdraws). Refreshes never extend
# it. The wall clock is the one lock expiry is compared against; the monotonic bound also ends it when
# the wall clock is stepped back.

@dataclass(frozen=True)
class DeferredSession:
    """The snapshot stays detached for queue routing, but only a live holder can block a send."""

    session_id: str
    holder: str
    active: Callable[[], bool]


class LeaseBound(NamedTuple):
    """The instant an attestation lapses, on both clocks."""

    wall: float
    monotonic: float


# A process that loaded the old module before ``hermes update`` keeps its context variable, table and
# classes: a holder attested (or a deferred send published) through the old module stays visible here.
DeferredSession = _prior_state("DeferredSession", type, _ATTESTATION_PATHS, DeferredSession)  # type: ignore[misc]
LeaseBound = _prior_state("LeaseBound", type, _ATTESTATION_PATHS, LeaseBound)  # type: ignore[misc]
deferred_session: ContextVar[DeferredSession | None] = _prior_state(
    "deferred_session", ContextVar, _ATTESTATION_PATHS, ContextVar("deferred_session", default=None),
)
_IN_PLACE_FENCED: dict[str, LeaseBound] = _prior_state("_IN_PLACE_FENCED", dict, _ATTESTATION_PATHS, {})


def lease_bound(ttl_seconds: float) -> LeaseBound:
    """Read before the lock claim: no later than the claimed row's first expiry."""
    return LeaseBound(time.time() + ttl_seconds, time.monotonic() + ttl_seconds)


def attest_in_place_fenced(holder: str, bound: LeaseBound) -> None:
    """``holder`` is a watermark-fenced in-place attempt until :func:`withdraw` or ``bound``."""
    _IN_PLACE_FENCED[holder] = bound


def withdraw(holder: str) -> None:
    _IN_PLACE_FENCED.pop(holder, None)


def is_in_place_fenced(holder: object) -> bool:
    """True only for a live, unlapsed attestation of this exact holder string."""
    bound = _IN_PLACE_FENCED.get(holder) if isinstance(holder, str) else None
    return bound is not None and time.time() < bound.wall and time.monotonic() < bound.monotonic


# --- conversation_compression_deadline ------------------------------------------------------------
# Compression time limits: the configured idle and total limits, and the fence deadline shared live
# with the summary stream (sibling of ``conversation_compression``).
#
# Compression waits a total time limit for its summary. That limit stops a summary that trickles
# out a token at a time; on a laptop GPU, reading a 150K-token conversation alone can take longer
# than the whole limit. Time llama-server spends reading the prompt therefore pushes the fence
# deadline back (``CompressionCommitFence.extend_deadline``), and hosts read the deadline from the
# fence instead of adding the configured limit to the time they started waiting.

# Defaults for the in-agent progress-aware wrap; mirror hermes_cli.config.DEFAULT_CONFIG["compression"] keys.
DEFAULT_CONTEXT_TIMEOUT_SECONDS = 120.0
DEFAULT_CONTEXT_TOTAL_CEILING_SECONDS = 600.0


def resolve_context_compression_timeouts(compression_cfg: Optional[dict] = None) -> tuple[float, float]:
    """Return ``(idle_timeout_seconds, total_ceiling_seconds)``.
    ``idle_timeout_seconds <= 0`` disables the progress-aware wrapper. The ceiling is clamped to at least one
    idle window when the idle budget is positive."""
    idle = DEFAULT_CONTEXT_TIMEOUT_SECONDS
    ceiling = DEFAULT_CONTEXT_TOTAL_CEILING_SECONDS
    cfg = compression_cfg
    if cfg is None:
        cfg = {}
        with contextlib.suppress(Exception):
            from hermes_cli.config import load_config
            raw = load_config()
            maybe = raw.get("compression", {}) if isinstance(raw, dict) else {}
            cfg = maybe if isinstance(maybe, dict) else {}
    if isinstance(cfg, dict):
        # Explicit 0/negative idle disables; a non-positive ceiling is ignored.
        with contextlib.suppress(TypeError, ValueError):
            if cfg.get("context_timeout_seconds") is not None:
                idle = float(cfg["context_timeout_seconds"])
        with contextlib.suppress(TypeError, ValueError):
            if cfg.get("context_total_ceiling_seconds") is not None and float(cfg["context_total_ceiling_seconds"]) > 0:
                ceiling = float(cfg["context_total_ceiling_seconds"])
    if idle > 0:
        ceiling = max(ceiling, idle)
        # #114594: the aux summary attempt legitimately needs up to its own budget (floor 300s), while the
        # host idle watchdog defaults to 120s. Clamp the idle window up to at least the effective aux
        # compression timeout so prep/chunking work with no streamed tokens yet is not cut off. Only raises:
        # an explicit cfg value above the aux budget is kept, and idle never exceeds the ceiling.
        from agent.auxiliary_client import _effective_aux_timeout
        _aux_budget = float(_effective_aux_timeout("compression", None))
        if _aux_budget > 0:
            ceiling = max(ceiling, _aux_budget)
            idle = max(idle, min(_aux_budget, ceiling))
    return idle, ceiling


@runtime_checkable
class _TimeoutStrikeCounter(Protocol):
    """The one ``CooldownEngine`` member the stall ladder reads: an engine that counts summary timeouts
    without implementing the rest of the cooldown role still escalates on its own count."""

    _consecutive_timeout_failures: int


@runtime_checkable
class _TimeoutRecorder(Protocol):
    """The ``CooldownEngine`` call that puts a stalled attempt on the summary-timeout cooldown ladder."""

    def record_timeout_failure(self, error: str, failure_kind: str = "timeout") -> None: ...


@runtime_checkable
class _FallbackStreakCounter(Protocol):
    """The ``CooldownEngine`` count of consecutive deterministic fallback summaries."""

    _fallback_compression_streak: int


def _prior_timeout_failures(agent: Any) -> int:
    """Timeout-class failures this session that no healthy summary has cleared yet (type-pinned)."""
    compressor = agent.context_compressor if agent is not None else None
    count = compressor._consecutive_timeout_failures if isinstance(compressor, _TimeoutStrikeCounter) else 0
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def request_exceeds_model_window(agent: Any, request_tokens: Any) -> Optional[bool]:
    """Whether a ~``request_tokens`` request cannot be sent at all (above the model's context window).
    ``None`` when either side is unknown (no compressor / unresolvable window / no estimate), so callers
    keep their conservative default instead of treating "unknown" as "fits"."""
    # ``context_length`` is declared on the ``ContextEngine`` base every agent engine derives from.
    compressor = agent.context_compressor if agent is not None else None
    window = compressor.context_length if compressor is not None else None
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        return None
    if isinstance(request_tokens, bool) or not isinstance(request_tokens, int):
        return None
    return request_tokens > window


def configured_output_reserve(agent: Any) -> int:
    """Output tokens the agent's configured cap reserves in the window (``0`` when uncapped)."""
    raw_max = agent.max_tokens
    if not isinstance(raw_max, int) or isinstance(raw_max, bool) or raw_max <= 0:
        return 0
    return raw_max


def request_fits_with_output_reserve(agent: Any, request_tokens: Any) -> bool:
    """Whether a ~``request_tokens`` request plus the configured output cap fits the model window.
    The admission test for sending without an elective compaction; unknown or negative is not a fit."""
    if isinstance(request_tokens, bool) or not isinstance(request_tokens, int) or request_tokens < 0:
        return False
    return request_exceeds_model_window(agent, request_tokens + configured_output_reserve(agent)) is False


def resolve_context_compression_hard_ceiling(compression_cfg: Optional[dict] = None) -> float:
    """``compression.context_hard_ceiling_seconds``: an opt-in outer limit, counted from the moment
    compaction is requested, that prompt reading cannot push back. ``0`` (default) = off."""
    cfg = compression_cfg
    if cfg is None:
        cfg = {}
        with contextlib.suppress(Exception):
            from hermes_cli.config import load_config
            raw = load_config()
            maybe = raw.get("compression", {}) if isinstance(raw, dict) else {}
            cfg = maybe if isinstance(maybe, dict) else {}
    raw_val = cfg.get("context_hard_ceiling_seconds") if isinstance(cfg, dict) else None
    if isinstance(raw_val, bool):
        return 0.0
    with contextlib.suppress(TypeError, ValueError, OverflowError):
        value = float(raw_val or 0)
        return value if math.isfinite(value) and value > 0 else 0.0
    return 0.0


def effective_ceiling(fence: CompressionCommitFence, ceiling: float, wait_started: float) -> float:
    """The total limit for a host that started waiting at *wait_started*: the configured
    *ceiling*, or longer once prompt reading pushed the fence deadline back."""
    deadline = fence.deadline_monotonic
    return ceiling if deadline is None else max(ceiling, deadline - wait_started)


class CompressionClock:
    """Keep absolute host deadlines monotonic, discounting sleep only during loopback calls."""

    def __init__(self, monotonic):
        self.monotonic = monotonic
        # Publish one snapshot to concurrent host polls, including during silent prefill.
        self._state: tuple[float, Callable[[], float] | None, float] = (0.0, None, 0.0)

    def credit(self) -> float:
        saved, sample, start = self._state
        if sample is None:
            return saved
        gap = sample() - start
        # Ignore sampling jitter between the two clock reads.
        return saved + (gap if gap >= 0.1 else 0.0)

    def local_call(self):
        from agent import sleep_clock
        return self._track(lambda: self.monotonic() - sleep_clock.awake_seconds())

    def share_with_waiter(self):
        """Follow this pass's live credit only from the moment the host joins."""
        waiter = _fence_clock.get()
        return waiter._track(self.credit) if waiter is not None else contextlib.nullcontext()

    @contextlib.contextmanager
    def _track(self, sample: Callable[[], float]):
        self._state = (self.credit(), sample, sample())
        try:
            yield
        finally:
            self._state = (self.credit(), None, 0.0)

    @contextlib.contextmanager
    def bind(self):
        token = _fence_clock.set(self)
        try:
            yield
        finally:
            _fence_clock.reset(token)


# The protected provider daemon inherits the caller's copied context.
# A process started before ``hermes update`` already loaded an old module path; reuse its
# ContextVar key (and clock class) so a prepared worker loaded afterward stays on the waiting host's clock.
CompressionClock = _prior_state("CompressionClock", type, _DEADLINE_PATHS, CompressionClock)  # type: ignore[misc]
_fence_clock: ContextVar[CompressionClock | None] = _prior_state(
    "_fence_clock", ContextVar, _DEADLINE_PATHS, ContextVar("compression_clock", default=None),
)


@contextlib.contextmanager
def compression_call_clock(base_url: str, task: str | None, monotonic):
    from agent import sleep_clock
    from agent.proxy_bypass import is_loopback_host, split_host_port

    if task != "compression" or not is_loopback_host(split_host_port(base_url)[0]):
        yield monotonic
        return
    clock = _fence_clock.get() or CompressionClock(monotonic)
    with clock.local_call():
        yield sleep_clock.awake_seconds


@contextlib.contextmanager
def compression_deadline_scope(fence: Optional[CompressionCommitFence]):
    """Share *fence*'s deadline with the summary stream, live, and push it back while the
    server reads the prompt. A stream checks the deadline as it reads, so a later summary
    call in the same attempt sees the extended deadline too."""
    from agent.auxiliary_client import aux_stream_deadline
    from agent.local_prompt_progress import prompt_reading_hook

    if fence is None:
        yield
        return
    with (
        fence.clock.bind(), aux_stream_deadline(lambda: fence.deadline_monotonic),
        prompt_reading_hook(fence.extend_deadline),
    ):
        yield


# --- conversation_compression_fence ---------------------------------------------------------------
# Deterministic commit-boundary fence for ``agent/compaction/``.
#
# Fences timeout cancellation and host unwinds against post-summary session mutation: cancellation
# either wins before mutation starts or waits for an already-started commit to finish completely.

class CompressionCommitFence:
    """Fence timeout cancellation against post-summary session mutation.

    The sync worker thread cannot be killed; the fence makes the commit boundary deterministic:
    cancellation wins before mutation starts, or waits for an already-started commit to finish
    completely.
    """

    def __init__(
        self,
        total_ceiling_seconds: float | None = None,
        *,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._monotonic = monotonic or (lambda: time.monotonic())
        self._lock = threading.Lock()
        self._cancelled = False
        self._commit_started = False
        # Lock-free commit-phase marker: readable without self._lock so hosts can observe a hung commit.
        self._commit_phase = threading.Event()
        # Lock-free admission revocation on any host unwind so future commits are refused without blocking.
        self._admission_revoked = False
        # Holder-qualified durable-lock release hook (no ABA on a replacement holder).
        self._lock_release_guard = threading.Lock()
        self._cancelled_lock_release: Optional[Callable[[], None]] = None
        self._cancelled_lock_release_requested = False
        self._probe_release_guard = threading.Lock()
        self._cancelled_probe_release: Optional[Callable[[], None]] = None
        self._cancelled_probe_release_requested = False
        self.clock = CompressionClock(self._monotonic)
        self._last_progress = self._monotonic()
        self._progress_observed = False
        self._deadline: float | None = None
        self._hard_deadline: float | None = None
        self._retain_cancelled_lock_until_worker_done = False
        self._commit_watermark_fenced = False
        if total_ceiling_seconds is not None:
            self.set_total_ceiling_seconds(total_ceiling_seconds)

    def set_total_ceiling_seconds(self, seconds: float) -> None:
        """Arm the wall-clock deadline shared by the host and worker."""
        seconds = float(seconds)
        if seconds <= 0:
            raise ValueError("total compression ceiling must be positive")
        self._deadline = self._capped(self._monotonic() + seconds)

    def set_precommit_deadline_monotonic(self, deadline: float) -> None:
        """Arm one absolute pre-commit deadline shared across route attempts (primary + stall retry)."""
        deadline = float(deadline)
        if deadline <= 0:
            raise ValueError("compression deadline must be positive")
        self._deadline = self._capped(deadline)

    def cap_deadline_monotonic(self, hard_deadline: float | None) -> None:
        """Outer limit (``context_hard_ceiling_seconds``) that no arm or prompt-reading extension passes."""
        with self._lock:
            self._hard_deadline = hard_deadline
            self._deadline = None if self._deadline is None else self._capped(self._deadline)

    def _capped(self, deadline: float) -> float:
        return deadline if self._hard_deadline is None else min(deadline, self._hard_deadline)

    def extend_deadline(self, seconds: float) -> bool:
        """Push the armed deadline back by *seconds*. A cancelled attempt or passed deadline stays final."""
        if seconds <= 0 or not self._lock.acquire(blocking=False):
            return False
        try:
            alive = self._deadline is not None and not self.deadline_exceeded and not self.is_cancelled
            if alive:
                self._deadline = self._capped(self._deadline + seconds)
            return alive
        finally:
            self._lock.release()

    def touch_progress(self) -> None:
        """Record forward progress (a streamed token); a bare float store is atomic, so no lock."""
        self._last_progress = self._monotonic() - self.clock.credit()
        self._progress_observed = True

    @property
    def progress_observed(self) -> bool:
        """Whether semantic provider progress was reported for this attempt."""
        return self._progress_observed

    @property
    def deadline_exceeded(self) -> bool:
        deadline = self.deadline_monotonic
        return deadline is not None and self._monotonic() >= deadline

    @property
    def deadline_monotonic(self) -> float | None:
        """Live absolute deadline, including prompt reading and loopback suspend credit."""
        return None if self._deadline is None else self._deadline + self.clock.credit()

    def seconds_since_progress(self) -> float:
        """Seconds since the worker last reported forward progress."""
        return max(0.0, self._monotonic() - self.clock.credit() - self._last_progress)

    def cancel_before_commit(self, cancel_event: Any = None) -> bool:
        """Cancel a pending commit (``True``), or block until an active commit finishes (``False``)."""
        with self._lock:
            if not self._commit_started:
                self._cancelled = True
            if cancel_event is not None:
                cancel_event.set()
            return not self._commit_started

    def try_cancel_before_commit(self) -> Optional[bool]:
        """Non-blocking :meth:`cancel_before_commit`; ``None`` while an active commit owns the fence."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if not self._commit_started:
                self._cancelled = True
            return not self._commit_started
        finally:
            self._lock.release()

    def begin_commit(self, cancel_event: Any = None) -> bool:
        """Atomically admit commit unless a hard cancellation already won."""
        self._lock.acquire()
        if self.is_cancelled or self._admission_revoked or (cancel_event is not None and bool(cancel_event.is_set())):
            self._cancelled = True
            self._lock.release()
            if self._admission_revoked:
                self.release_cancelled_compression_lock()
            return False
        self._commit_started = True
        self._commit_phase.set()
        return True

    def finish_commit(self) -> None:
        """Leave a commit boundary entered by :meth:`begin_commit`."""
        self._commit_phase.clear()
        self._lock.release()
        if self._admission_revoked:
            self.release_cancelled_compression_lock()

    @property
    def commit_in_flight(self) -> bool:
        """Lock-free read: an admitted commit is in progress."""
        return self._commit_phase.is_set()

    @property
    def is_cancelled(self) -> bool:
        """True after cancellation won before the commit boundary."""
        return self._cancelled or self._admission_revoked or self.deadline_exceeded

    def retain_compression_lock_until_worker_done(self) -> None:
        """Prevent a timed-out live worker from overlapping a retry."""
        self._retain_cancelled_lock_until_worker_done = True

    def mark_commit_watermark_fenced(self) -> None:
        """Record a watermark-bounded commit (later rows survive as tail)."""
        self._commit_watermark_fenced = True

    @property
    def commit_watermark_fenced(self) -> bool:
        """Lock-free read: the worker's commit is watermark-bounded."""
        return self._commit_watermark_fenced

    def allow_cancelled_lock_release(self) -> None:
        """Undo :meth:`retain_compression_lock_until_worker_done` once a bounded join proved the worker exited."""
        self._retain_cancelled_lock_until_worker_done = False

    def revoke_commit_admission(self) -> None:
        """Revoke FUTURE commit admission without blocking on the fence lock."""
        self._admission_revoked = True
        if self._lock.acquire(blocking=False):
            try:
                self.release_cancelled_compression_lock()
            finally:
                self._lock.release()

    def begin_lock_setup(self) -> bool:
        """Hold the fence across lock acquisition + release-hook publication so a timeout cannot win between."""
        self._lock.acquire()
        if self.is_cancelled or self._admission_revoked:
            self._lock.release()
            return False
        return True

    def finish_lock_setup(self) -> None:
        """Leave a lock setup boundary entered by :meth:`begin_lock_setup`."""
        self._lock.release()

    def register_cancelled_lock_release(self, release: Callable[[], None]) -> bool:
        """Publish the worker's holder-qualified release; if cleanup was already requested, run it and return True."""
        with self._lock_release_guard:
            self._cancelled_lock_release = release
            requested = self._cancelled_lock_release_requested
        if requested:
            release()
        return requested

    def clear_cancelled_lock_release(self, release: Callable[[], None]) -> None:
        """Forget ``release`` after the worker's normal cleanup finishes."""
        with self._lock_release_guard:
            if self._cancelled_lock_release is release:
                self._cancelled_lock_release = None

    def release_cancelled_compression_lock(self) -> None:
        """After cancellation won: release the worker's lock (a request ahead of hook publication is retained)."""
        self.release_cancelled_recovery_probe()
        if self._retain_cancelled_lock_until_worker_done:
            return
        with self._lock_release_guard:
            self._cancelled_lock_release_requested = True
            release = self._cancelled_lock_release
        if release is not None:
            release()

    def register_cancelled_recovery_probe_release(self, release: Callable[[], None]) -> bool:
        """Publish a token-qualified release, honoring cancellation before publication."""
        with self._probe_release_guard:
            requested = self._cancelled_probe_release_requested or self.is_cancelled
            self._cancelled_probe_release = None if requested else release
        if requested and not self._commit_started:
            release()
        return requested

    def clear_cancelled_recovery_probe_release(self, release: Callable[[], None]) -> None:
        """Unpublish this callback, releasing on a cancellation the worker observed first."""
        with self._probe_release_guard:
            if self._cancelled_probe_release is not release:
                return
            self._cancelled_probe_release = None
        if self.is_cancelled and not self._commit_started:
            release()

    def release_cancelled_recovery_probe(self) -> None:
        """Release the probe after cancellation won, independently of durable lease retention."""
        if self._commit_started:
            return
        with self._probe_release_guard:
            self._cancelled_probe_release_requested = True
            release = self._cancelled_probe_release
            self._cancelled_probe_release = None
        if release is not None:
            release()


# Fences built through the old module before ``hermes update`` still pass ``isinstance`` checks here.
CompressionCommitFence = _prior_state(  # type: ignore[misc]
    "CompressionCommitFence", type, _FENCE_PATHS, CompressionCommitFence,
)


# --- conversation_compression_lease ---------------------------------------------------------------
# Activity heartbeat, durable lock lease refresher, and lease coordination for ``agent/compaction/``.

# Same logger name as the origin module so log records / caplog filters are unchanged.
_lease_logger = logging.getLogger("agent.compaction.conversation_compression_lease")

COMPACTION_STATUS_MARKER = "Compacting context"


@contextlib.contextmanager
def _swallow(message: str, *, exc_info: bool = False):
    """Run a best-effort block; on Exception log ``message`` at DEBUG and continue."""
    try:
        yield
    except Exception as exc:  # health: allow BLE001 -- best-effort heartbeat/refresher boundary moved from conversation_compression.py
        _lease_logger.debug(message, exc_info=True) if exc_info else _lease_logger.debug(message, exc)


class _CompressionActivityHeartbeat:
    """Refresh the agent inactivity tracker while compression blocks in an aux call."""

    def __init__(
        self,
        agent: Any,
        interval_seconds: float | None = None,
        *,
        emit_client_status: bool = False,
        commit_fence: Optional[CompressionCommitFence] = None,
        persist_activity: bool = True,
    ) -> None:
        self._agent, self._commit_fence, self._persist_activity = agent, commit_fence, persist_activity
        self._suppressed = False
        if interval_seconds is None:
            interval_seconds = agent._compression_activity_heartbeat_interval
        try:
            interval_seconds = float(interval_seconds or 60.0)
            if not math.isfinite(interval_seconds):
                interval_seconds = 60.0
        except (TypeError, ValueError):
            interval_seconds = 60.0
        self._interval_seconds = max(0.1, interval_seconds)
        self._emit_client_status = emit_client_status
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="compression-activity-heartbeat", daemon=True)

    def start(self) -> _CompressionActivityHeartbeat:
        self._suppressed = False
        self._touch("context compression started", allow_terminal_overwrite=True)
        self._thread.start()
        return self

    def stop(self, desc: str = "context compression completed") -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)
        if self._should_suppress():
            return
        self._touch(desc, force_persist=True)

    def _should_suppress(self) -> bool:
        if not self._suppressed and self._commit_fence is not None and self._commit_fence.is_cancelled:
            self._suppressed = True
        return self._suppressed

    def _touch(self, desc: str, *, allow_terminal_overwrite: bool = False, force_persist: bool = False) -> None:
        from agent.session_activity import (
            ActivityProvenance,
            normalize_activity_provenance,
        )

        with _swallow("compression activity heartbeat touch failed", exc_info=True):
            if not allow_terminal_overwrite:
                if self._should_suppress():
                    return
                current = normalize_activity_provenance(self._agent._last_activity_provenance)
                if current in (ActivityProvenance.AGENT_COMPRESSION_TIMEOUT, ActivityProvenance.AGENT_COMPRESSION_COOLDOWN):
                    self._suppressed = True
                    return
            from agent.compaction.protocols import ActivitySink
            if isinstance(agent := self._agent, ActivitySink):
                if not allow_terminal_overwrite and self._should_suppress():
                    return
                agent._touch_activity(
                    desc,
                    provenance=ActivityProvenance.AGENT_COMPRESSION,
                    force_persist=force_persist,
                    **({} if self._persist_activity else {"persist": False}),
                )

    def _emit_progress_status(self) -> None:
        if not self._emit_client_status:
            return
        from agent.compaction.protocols import StatusSink
        if not isinstance(agent := self._agent, StatusSink):
            return
        from agent.context_engine import CompactionProgressText

        try:
            agent._emit_status(CompactionProgressText(
                f"🗜️ {COMPACTION_STATUS_MARKER} — still summarizing earlier conversation so I can continue..."
            ))
        except Exception:
            _lease_logger.debug("status emit error in compression heartbeat", exc_info=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval_seconds):
            if self._should_suppress():
                return
            self._touch("context compression in progress")
            self._emit_progress_status()


class _CompressionLockLeaseRefresher:
    def __init__(
        self,
        db: Any,
        session_id: str,
        holder: str,
        ttl_seconds: float,
        refresh_interval_seconds: float | None = None,
        store: Any = None,
    ) -> None:
        self._db = db
        self._store = store
        self._session_id = session_id
        self._holder = holder
        self._ttl_seconds = ttl_seconds
        if refresh_interval_seconds is None:
            refresh_interval_seconds = max(1.0, min(60.0, ttl_seconds / 2.0))
        self._refresh_interval_seconds = max(0.1, float(refresh_interval_seconds))
        self._max_consecutive_failures = max(1, int(self._ttl_seconds / self._refresh_interval_seconds))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="compression-lock-refresh", daemon=True)

    def start(self) -> _CompressionLockLeaseRefresher:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        consecutive_failures = 0
        first = True
        while first or not self._stop.wait(self._refresh_interval_seconds):
            if first:
                first = False
                if self._stop.is_set():
                    break
            refreshed = False
            with _swallow("compression lock refresh raised: %s"):
                if self._store is not None:
                    refreshed = self._store.coordination.refresh_compression_lock(
                        session_id=self._session_id, holder=self._holder, ttl_seconds=self._ttl_seconds
                    )
                else:
                    refreshed = self._db.refresh_compression_lock(
                        self._session_id, self._holder, ttl_seconds=self._ttl_seconds
                    )
            if refreshed:
                consecutive_failures = 0
                continue
            consecutive_failures += 1
            if consecutive_failures >= self._max_consecutive_failures:
                _lease_logger.debug(
                    "compression lock refresh failed %d times in a row; stopping lease refresher for session %s",
                    consecutive_failures,
                    self._session_id,
                )
                break


class _CompressionLease:
    """Durable lock (holder=None if unlocked). Watermark advances from initial MAX(id) to the adopted
    snapshot; None means archive everything, with no concurrent-tail protection."""

    def __init__(
        self,
        agent: Any,
        *,
        db: Any,
        sid: str,
        ttl: float,
        refresh_interval: Any,
        commit_fence: Optional[CompressionCommitFence],
        lifecycle: CompactionLifecycle,
        store: Any = None,
    ) -> None:
        self._agent = agent
        self.db = db
        self.store = store
        self.sid = sid
        self.ttl = ttl
        self._refresh_interval = refresh_interval
        self._commit_fence = commit_fence
        self._lifecycle = lifecycle
        self.holder: Optional[str] = None
        self.watermark: Optional[int] = None
        self.covered_ids: Optional[list[int]] = None
        self.attest_bound: Optional[LeaseBound] = None
        self._refresher: Optional[_CompressionLockLeaseRefresher] = None
        self._released = False
        self._release_guard = threading.Lock()
        self._lock_setup_entered = False

    @property
    def status_emitted(self) -> bool:
        return self._lifecycle.status_emitted

    def begin_lock_setup(self) -> bool:
        if self._commit_fence is None:
            return True
        self._lock_setup_entered = self._commit_fence.begin_lock_setup()
        return self._lock_setup_entered

    def finish_lock_setup(self) -> None:
        if not self._lock_setup_entered or self._commit_fence is None:
            return
        self._lock_setup_entered = False
        self._commit_fence.finish_lock_setup()

    def start_refresher(self) -> None:
        if self.holder is None:
            return
        candidate = _CompressionLockLeaseRefresher(
            self.db, self.sid, self.holder, self.ttl, self._refresh_interval, store=self.store
        )
        with self._release_guard:
            if not self._released:
                self._refresher = candidate.start()

    def attest_in_place_fenced(self) -> None:
        with self._release_guard:
            bound = self.attest_bound
            if not self._released and self.holder is not None and self.watermark is not None and bound is not None:
                attest_in_place_fenced(self.holder, bound)

    def release_holder_only(self) -> None:
        with self._release_guard:
            if self._released:
                return
            self._released = True
            if self.holder is not None:
                withdraw(self.holder)
            if self._agent._active_compression_lock_holder == self.holder:
                self._agent._active_compression_lock_holder = None
            if self._refresher is not None:
                with _swallow("compression lock refresher stop failed: %s"):
                    self._refresher.stop()
            if self.db is not None and self.sid and self.holder:
                with _swallow("compression lock release failed: %s"):
                    _release_compression_lock(self)

    def release(self) -> None:
        try:
            self._lifecycle.complete()
        finally:
            try:
                self.release_holder_only()
            finally:
                try:
                    if self._commit_fence is not None:
                        self._commit_fence.clear_cancelled_lock_release(self.release_holder_only)
                finally:
                    self.finish_lock_setup()


def _release_compression_lock(lease: _CompressionLease) -> None:
    """Release ``lease``'s holder-qualified durable lock, through the handle when it has one."""
    if lease.store is not None:
        lease.store.coordination.release_compression_lock(session_id=lease.sid, holder=lease.holder)
    else:
        lease.db.release_compression_lock(lease.sid, lease.holder)


def _resolve_lock_api(lock_db: Any, store: Any = None) -> tuple[Any, Optional[Exception]]:
    """Return ``(try_acquire_compression_lock, lookup_error)`` for ``lock_db``."""
    if lock_db is None:
        return None, None
    if store is not None:

        def try_acquire(sid: str, holder: str, *, ttl_seconds: float) -> bool:
            return store.coordination.try_acquire_compression_lock(
                session_id=sid, holder=holder, ttl_seconds=ttl_seconds
            )

        return try_acquire, None
    try:
        try_acquire = lock_db.try_acquire_compression_lock
    except Exception as exc:
        return None, exc
    if not callable(try_acquire):
        return None, TypeError("compression lock API is present but not callable")
    return try_acquire, None


# --- conversation_compression_timeout -------------------------------------------------------------
# Host-side timeout orchestration for ``agent.compaction.conversation_compression``.
#
# Runs a compression worker on the shared daemon pool under an idle + total-ceiling budget, fence-cancels it
# on a stall, retries once on the pinned fallback route (then the deterministic summary), waits out an admitted
# commit, and tracks the per-thread host-timeout outcome. Split from the facade (FILE_LINES cap), which
# re-exports every name. Names tests and callers patch on ``agent.compaction.conversation_compression`` (``time``,
# ``resolve_context_compression_timeouts``, the pool getter/admission, ``_await_worker_within_budget``, the
# fallback-route resolver and retry, ``run_compress_context_with_progress_timeout``) are read through
# :func:`_facade` at call time, so a patch there still reaches this code.

logger = logging.getLogger("agent.compaction.conversation_compression")


def _facade():
    """The facade module, imported lazily: it imports this module at load time."""
    import agent.compaction.conversation_compression as facade
    return facade


def _monotonic() -> float:
    """``time.monotonic()`` read through the facade, so a patched ``agent.compaction.conversation_compression.time`` drives it."""
    return _facade().time.monotonic()


# Unlike explicit_interrupt, a /stop after the stall window arms the durable backoff (no automatic re-entry).
# Distinct from ``explicit_interrupt``: a /stop that arrived after the summary stream had already crossed
# the no-progress stall window (#96775). Ordinary early /stop stays cooldown-neutral; this class arms the
# durable backoff so the next automatic turn does not re-enter the same stalled strategy.
STALL_INTERRUPTED_FAILURE_CLASS = "stall_interrupted"

# Daemon pool so a fence-cancelled hung worker cannot block interpreter exit; never shut down per call.
# A process that loaded the old module before ``hermes update`` keeps its one pool (and the lock guarding it).
_compress_timeout_executor = _prior_state(
    "_compress_timeout_executor", concurrent.futures.Executor, _TIMEOUT_PATHS, None,
)
_compress_timeout_executor_lock = _prior_state(
    "_compress_timeout_executor_lock", type(threading.Lock()), _TIMEOUT_PATHS, threading.Lock(),
)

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
    from agent.compaction.protocols import EngineSizing
    compressor = agent.context_compressor
    model = (compressor.summary_model if isinstance(compressor, EngineSizing) else None) or agent.model or ""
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
    compressor = agent.context_compressor
    # Same timeout cooldown ladder as summary-LLM timeouts (#62452): avoid re-burning the full idle budget
    # every turn.
    if not isinstance(compressor, _TimeoutRecorder):
        return False
    record = compressor.record_timeout_failure
    error = f"{STALL_INTERRUPTED_FAILURE_CLASS}:{_stall_source_fingerprint(agent, messages, approx_tokens)}"
    try:
        record(error, failure_kind="stall_interrupted")
    except Exception:
        logger.debug("stall-interrupted compression cooldown persist failed", exc_info=True)
        return False
    logger.info(
        "Recorded stall-interrupted compression backoff (session=%s, %s)", agent.session_id or "none",
        error,
    )
    return True


def resolve_compression_fallback_route() -> Optional[dict]:
    """Return the first usable ``auxiliary.compression.fallback_chain`` entry.
    The aux client applies the chain only from its exception handler, so a silent stall never reaches it; this
    pins the route onto one bounded retry instead. Only the first complete entry: if it errors, the aux
    client's own exception path walks the rest. ``None`` when none is usable (skip compression)."""
    try:
        from agent.auxiliary_client import (
            _fallback_entry_api_key,
            _get_auxiliary_task_config,
        )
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
        from agent.compaction.context_compressor import DETERMINISTIC_SUMMARY_ROUTE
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
    hard_cancel = telemetry_agent._hard_interrupt_requested if telemetry_agent is not None else None
    if isinstance(hard_cancel, threading.Event) and hard_cancel.is_set():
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
    compressor = telemetry_agent.context_compressor if telemetry_agent is not None else None
    streak_engine = compressor if isinstance(compressor, _FallbackStreakCounter) else None
    streak_before = streak_engine._fallback_compression_streak if streak_engine is not None else 0
    try:
        from agent.compaction.context_compressor import pin_summary_route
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
    streak_after = streak_engine._fallback_compression_streak if streak_engine is not None else 0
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
    from agent.compaction.ui.telemetry import (
        _emit_compression_attempt_telemetry,
    )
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


class _CompressionTimeoutState(threading.local):
    """One thread's owned-compression timeout outcome (``None`` until this thread writes one)."""

    timed_out: Optional[bool] = None


def _get_context_compression_timeout_state(
    agent: Any, *, create: bool
) -> Optional[tuple[Any, Optional[_CompressionTimeoutState]]]:
    """Return the stable lock and thread-local timeout state for an agent."""
    try:
        attributes = vars(agent)
    except TypeError:
        return None
    lock = attributes.setdefault("_context_compression_timeout_state_lock", threading.Lock())
    with lock:
        state = attributes.get("_context_compression_timeout_state")
        if create and not isinstance(state, _CompressionTimeoutState):
            state = _CompressionTimeoutState()
            attributes["_context_compression_timeout_state"] = state
        return lock, state if isinstance(state, _CompressionTimeoutState) else None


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
    from agent.compaction.host_defaults import compression_timeout_mirror

    locked_state = _get_context_compression_timeout_state(agent, create=False)
    if locked_state is not None:
        lock, state = locked_state
        with lock:
            if isinstance(state, _CompressionTimeoutState):
                return state.timed_out is True
    return compression_timeout_mirror(agent)
