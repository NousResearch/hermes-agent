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
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Protocol, TypeVar, assert_never, runtime_checkable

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


def _int(value: object) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# --- lock attestation -----------------------------------------------------------------------------
# Compression lock holders in this process that are proven safe for a concurrent append.
#
# A turn may start while another attempt still holds the session's compression lock only when the attempt cannot lose
# that turn's rows: an in-place attempt with a captured lease watermark archives up to it and keeps every later row
# live. A rotating attempt, one whose watermark capture failed, and a holder from another process never qualify. Each
# attempt attests here itself, after it captures the watermark for its own fixed mode, and withdraws when it releases
# the lock. Configuration is never read.
#
# An attestation also lapses at the attempt's initial lease expiry, read before the lock claim, so it never outlives
# the row's first ``expires_at``: past that instant a successor may reclaim the row by TTL while this attempt has not
# released (a failed refresher never withdraws). Refreshes never extend it. The wall clock is the one lock expiry is
# compared against; the monotonic bound also ends it when the wall clock is stepped back.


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


# --- configured limits and request fit ------------------------------------------------------------

# Defaults for the in-agent progress-aware wrap; mirror hermes_cli.config.DEFAULT_CONFIG["compression"] keys.
DEFAULT_CONTEXT_TIMEOUT_SECONDS = 120.0
DEFAULT_CONTEXT_TOTAL_CEILING_SECONDS = 600.0


def _compression_section(compression_cfg: Optional[dict]) -> dict:
    """The given ``compression`` config section, else the stored one; anything unreadable reads as empty."""
    if compression_cfg is None:
        with contextlib.suppress(Exception):
            from hermes_cli.config import load_config
            compression_cfg = load_config().get("compression")
    return compression_cfg if isinstance(compression_cfg, dict) else {}


def _seconds(section: dict, key: str, default: float) -> float:
    with contextlib.suppress(TypeError, ValueError):
        return default if section.get(key) is None else float(section[key])
    return default


def resolve_context_compression_timeouts(compression_cfg: Optional[dict] = None) -> tuple[float, float]:
    """Return ``(idle_timeout_seconds, total_ceiling_seconds)``.
    ``idle_timeout_seconds <= 0`` disables the progress-aware wrapper; a non-positive ceiling is ignored. The ceiling
    is clamped to at least one idle window when the idle budget is positive."""
    section = _compression_section(compression_cfg)
    idle = _seconds(section, "context_timeout_seconds", DEFAULT_CONTEXT_TIMEOUT_SECONDS)
    ceiling = _seconds(section, "context_total_ceiling_seconds", DEFAULT_CONTEXT_TOTAL_CEILING_SECONDS)
    if not ceiling > 0:
        ceiling = DEFAULT_CONTEXT_TOTAL_CEILING_SECONDS
    if idle > 0:
        # #114594: the aux summary attempt legitimately needs up to its own budget (floor 300s), so prep/chunking
        # with no streamed tokens yet must not be cut off at the 120s idle default. Only raises: an explicit cfg
        # value above the aux budget is kept, and idle never exceeds the ceiling.
        from agent.auxiliary_client import _effective_aux_timeout
        aux_budget = max(0.0, float(_effective_aux_timeout("compression", None)))
        ceiling = max(ceiling, idle, aux_budget)
        idle = max(idle, aux_budget)
    return idle, ceiling


def resolve_context_compression_hard_ceiling(compression_cfg: Optional[dict] = None) -> float:
    """``compression.context_hard_ceiling_seconds``: an opt-in outer limit, counted from the moment
    compaction is requested, that prompt reading cannot push back. ``0`` (default) = off."""
    raw = _compression_section(compression_cfg).get("context_hard_ceiling_seconds")
    with contextlib.suppress(TypeError, ValueError, OverflowError):
        value = float(raw or 0)
        if not isinstance(raw, bool) and math.isfinite(value) and value > 0:
            return value
    return 0.0


def request_exceeds_model_window(agent: Any, request_tokens: Any) -> Optional[bool]:
    """Whether a ~``request_tokens`` request cannot be sent at all (above the model's context window).
    ``None`` when either side is unknown (no compressor / unresolvable window / no estimate), so callers
    keep their conservative default instead of treating "unknown" as "fits"."""
    # ``context_length`` is declared on the ``ContextEngine`` base every agent engine derives from.
    compressor = agent.context_compressor if agent is not None else None
    window = _int(compressor.context_length) if compressor is not None else None
    tokens = _int(request_tokens)
    return None if window is None or window <= 0 or tokens is None else tokens > window


def configured_output_reserve(agent: Any) -> int:
    """Output tokens the agent's configured cap reserves in the window (``0`` when uncapped)."""
    return max(0, _int(agent.max_tokens) or 0)


def request_fits_with_output_reserve(agent: Any, request_tokens: Any) -> bool:
    """Whether a ~``request_tokens`` request plus the configured output cap fits the model window.
    The admission test for sending without an elective compaction; unknown or negative is not a fit."""
    tokens = _int(request_tokens)
    return (tokens is not None and tokens >= 0
            and request_exceeds_model_window(agent, tokens + configured_output_reserve(agent)) is False)


# --- fence deadline and clock ---------------------------------------------------------------------
# Compression waits a total time limit for its summary. That limit stops a summary that trickles out a token at a time;
# on a laptop GPU, reading a 150K-token conversation alone can take longer than the whole limit. Time llama-server
# spends reading the prompt therefore pushes the fence deadline back (``CompressionCommitFence.extend_deadline``), and
# hosts read the deadline from the fence instead of adding the configured limit to the time they started waiting.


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


# --- commit fence ---------------------------------------------------------------------------------


class CompressionCommitFence:
    """Fence timeout cancellation and host unwinds against post-summary session mutation.

    The sync worker thread cannot be killed; the fence makes the commit boundary deterministic: cancellation wins
    before mutation starts, or waits for an already-started commit to finish completely. ``_lock`` is held for the
    whole of a commit or a lock setup; everything a host must observe during a hung commit is readable without it."""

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
        self._commit_phase = threading.Event()
        # Set on any host unwind so future commits are refused without blocking.
        self._admission_revoked = False
        # Holder-qualified durable-lock release hook (no ABA on a replacement holder).
        self._lock_release_guard = threading.Lock()
        self._cancelled_lock_release: Optional[Callable[[], None]] = None
        self._cancelled_lock_release_requested = False
        self._retain_cancelled_lock_until_worker_done = False
        self._commit_watermark_fenced = False
        self.clock = CompressionClock(self._monotonic)
        self._last_progress = self._monotonic()
        self._progress_observed = False
        self._deadline: float | None = None
        self._hard_deadline: float | None = None
        if total_ceiling_seconds is not None:
            self.set_total_ceiling_seconds(total_ceiling_seconds)

    # Deadline and progress.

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
            if self._deadline is None or self.is_cancelled:
                return False
            self._deadline = self._capped(self._deadline + seconds)
            return True
        finally:
            self._lock.release()

    @property
    def deadline_monotonic(self) -> float | None:
        """Live absolute deadline, including prompt reading and loopback suspend credit."""
        return None if self._deadline is None else self._deadline + self.clock.credit()

    @property
    def deadline_exceeded(self) -> bool:
        deadline = self.deadline_monotonic
        return deadline is not None and self._monotonic() >= deadline

    def touch_progress(self) -> None:
        """Record forward progress (a streamed token); a bare float store is atomic, so no lock."""
        self._last_progress = self._monotonic() - self.clock.credit()
        self._progress_observed = True

    @property
    def progress_observed(self) -> bool:
        """Whether semantic provider progress was reported for this attempt."""
        return self._progress_observed

    def seconds_since_progress(self) -> float:
        """Seconds since the worker last reported forward progress."""
        return max(0.0, self._monotonic() - self.clock.credit() - self._last_progress)

    # Cancellation against commit.

    @property
    def is_cancelled(self) -> bool:
        """True after cancellation won before the commit boundary."""
        return self._cancelled or self._admission_revoked or self.deadline_exceeded

    @property
    def commit_in_flight(self) -> bool:
        """Lock-free read: an admitted commit is in progress."""
        return self._commit_phase.is_set()

    def _cancel_locked(self) -> bool:
        if not self._commit_started:
            self._cancelled = True
        return not self._commit_started

    def cancel_before_commit(self, cancel_event: Any = None) -> bool:
        """Cancel a pending commit (``True``), or block until an active commit finishes (``False``)."""
        with self._lock:
            won = self._cancel_locked()
            if cancel_event is not None:
                cancel_event.set()
            return won

    def try_cancel_before_commit(self) -> Optional[bool]:
        """Non-blocking :meth:`cancel_before_commit`; ``None`` while an active commit owns the fence."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            return self._cancel_locked()
        finally:
            self._lock.release()

    def begin_commit(self, cancel_event: Any = None) -> bool:
        """Atomically admit commit unless a hard cancellation already won."""
        self._lock.acquire()
        if self.is_cancelled or (cancel_event is not None and bool(cancel_event.is_set())):
            self._cancelled = True
            self._leave_commit()
            return False
        self._commit_started = True
        self._commit_phase.set()
        return True

    def finish_commit(self) -> None:
        """Leave a commit boundary entered by :meth:`begin_commit`."""
        self._commit_phase.clear()
        self._leave_commit()

    def _leave_commit(self) -> None:
        self._lock.release()
        if self._admission_revoked:
            self.release_cancelled_compression_lock()

    def revoke_commit_admission(self) -> None:
        """Revoke FUTURE commit admission without blocking on the fence lock."""
        self._admission_revoked = True
        if self._lock.acquire(blocking=False):
            try:
                self.release_cancelled_compression_lock()
            finally:
                self._lock.release()

    def mark_commit_watermark_fenced(self) -> None:
        """Record a watermark-bounded commit (later rows survive as tail)."""
        self._commit_watermark_fenced = True

    @property
    def commit_watermark_fenced(self) -> bool:
        """Lock-free read: the worker's commit is watermark-bounded."""
        return self._commit_watermark_fenced

    # The worker's durable lock.

    def begin_lock_setup(self) -> bool:
        """Hold the fence across lock acquisition + release-hook publication so a timeout cannot win between."""
        self._lock.acquire()
        if self.is_cancelled:
            self._lock.release()
            return False
        return True

    def finish_lock_setup(self) -> None:
        """Leave a lock setup boundary entered by :meth:`begin_lock_setup`."""
        self._lock.release()

    def retain_compression_lock_until_worker_done(self) -> None:
        """Prevent a timed-out live worker from overlapping a retry."""
        self._retain_cancelled_lock_until_worker_done = True

    def allow_cancelled_lock_release(self) -> None:
        """Undo :meth:`retain_compression_lock_until_worker_done` once a bounded join proved the worker exited."""
        self._retain_cancelled_lock_until_worker_done = False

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
        if self._retain_cancelled_lock_until_worker_done:
            return
        with self._lock_release_guard:
            self._cancelled_lock_release_requested = True
            release = self._cancelled_lock_release
        if release is not None:
            release()


# Fences built through the old module before ``hermes update`` still pass ``isinstance`` checks here.
CompressionCommitFence = _prior_state(  # type: ignore[misc]
    "CompressionCommitFence", type, _FENCE_PATHS, CompressionCommitFence,
)


# --- activity heartbeat and durable lease ---------------------------------------------------------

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


class _PeriodicThread:
    """A daemon thread that runs until :meth:`stop`."""

    def __init__(self, name: str) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def _run(self) -> None:
        raise NotImplementedError

    def _join(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.0)


class _CompressionActivityHeartbeat(_PeriodicThread):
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
        super().__init__("compression-activity-heartbeat")
        self._agent, self._commit_fence, self._persist_activity = agent, commit_fence, persist_activity
        self._emit_client_status = emit_client_status
        self._suppressed = False
        interval = 60.0
        with contextlib.suppress(TypeError, ValueError):
            interval = float((agent._compression_activity_heartbeat_interval if interval_seconds is None
                              else interval_seconds) or 60.0)
        self._interval_seconds = max(0.1, interval) if math.isfinite(interval) else 60.0

    def start(self) -> _CompressionActivityHeartbeat:
        self._suppressed = False
        self._touch("context compression started", allow_terminal_overwrite=True)
        self._thread.start()
        return self

    def stop(self, desc: str = "context compression completed") -> None:
        self._join()
        self._touch(desc, force_persist=True)

    def _should_suppress(self) -> bool:
        if not self._suppressed and self._commit_fence is not None and self._commit_fence.is_cancelled:
            self._suppressed = True
        return self._suppressed

    def _touch(self, desc: str, *, allow_terminal_overwrite: bool = False, force_persist: bool = False) -> None:
        from agent.compaction.protocols import ActivitySink
        from agent.session_activity import ActivityProvenance, normalize_activity_provenance

        with _swallow("compression activity heartbeat touch failed", exc_info=True):
            agent = self._agent
            if not allow_terminal_overwrite:
                # A terminal outcome from a host timeout or cooldown writer latches the heartbeat silent.
                if normalize_activity_provenance(agent._last_activity_provenance) in (
                        ActivityProvenance.AGENT_COMPRESSION_TIMEOUT, ActivityProvenance.AGENT_COMPRESSION_COOLDOWN):
                    self._suppressed = True
                if self._should_suppress():
                    return
            if isinstance(agent, ActivitySink):
                agent._touch_activity(
                    desc,
                    provenance=ActivityProvenance.AGENT_COMPRESSION,
                    force_persist=force_persist,
                    **({} if self._persist_activity else {"persist": False}),
                )

    def _emit_progress_status(self) -> None:
        from agent.compaction.protocols import StatusSink
        if not self._emit_client_status or not isinstance(agent := self._agent, StatusSink):
            return
        from agent.context_engine import CompactionProgressText
        with _swallow("status emit error in compression heartbeat", exc_info=True):
            agent._emit_status(CompactionProgressText(
                f"🗜️ {COMPACTION_STATUS_MARKER} — still summarizing earlier conversation so I can continue..."
            ))

    def _run(self) -> None:
        while not self._stop.wait(self._interval_seconds) and not self._should_suppress():
            self._touch("context compression in progress")
            self._emit_progress_status()


class _CompressionLockLeaseRefresher(_PeriodicThread):
    """Renew the durable lock at once and then every interval, until a whole TTL of renewals in a row failed."""

    def __init__(
        self,
        db: Any,
        session_id: str,
        holder: str,
        ttl_seconds: float,
        refresh_interval_seconds: float | None = None,
        store: Any = None,
    ) -> None:
        super().__init__("compression-lock-refresh")
        self._db, self._store = db, store
        self._session_id, self._holder, self._ttl_seconds = session_id, holder, ttl_seconds
        if refresh_interval_seconds is None:
            refresh_interval_seconds = max(1.0, min(60.0, ttl_seconds / 2.0))
        self._refresh_interval_seconds = max(0.1, float(refresh_interval_seconds))
        self._max_consecutive_failures = max(1, int(self._ttl_seconds / self._refresh_interval_seconds))

    def start(self) -> _CompressionLockLeaseRefresher:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._join()

    def _refresh(self) -> bool:
        with _swallow("compression lock refresh raised: %s"):
            if self._store is not None:
                return self._store.coordination.refresh_compression_lock(
                    session_id=self._session_id, holder=self._holder, ttl_seconds=self._ttl_seconds)
            return self._db.refresh_compression_lock(self._session_id, self._holder, ttl_seconds=self._ttl_seconds)
        return False

    def _run(self) -> None:
        failures, delay = 0, 0.0
        while failures < self._max_consecutive_failures:
            if self._stop.wait(delay):
                return
            delay = self._refresh_interval_seconds
            failures = 0 if self._refresh() else failures + 1
        _lease_logger.debug(
            "compression lock refresh failed %d times in a row; stopping lease refresher for session %s",
            failures, self._session_id,
        )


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
        self.db, self.store, self.sid, self.ttl = db, store, sid, ttl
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
        if self._commit_fence is not None and self._lock_setup_entered:
            self._lock_setup_entered = False
            self._commit_fence.finish_lock_setup()

    def start_refresher(self) -> None:
        with self._release_guard:
            if self.holder is not None and not self._released:
                self._refresher = _CompressionLockLeaseRefresher(
                    self.db, self.sid, self.holder, self.ttl, self._refresh_interval, store=self.store).start()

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
        """Every step runs even when an earlier one raises; the fence is left last."""
        with contextlib.ExitStack() as steps:
            steps.callback(self.finish_lock_setup)
            if self._commit_fence is not None:
                steps.callback(self._commit_fence.clear_cancelled_lock_release, self.release_holder_only)
            steps.callback(self.release_holder_only)
            self._lifecycle.complete()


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
        return lambda sid, holder, *, ttl_seconds: store.coordination.try_acquire_compression_lock(
            session_id=sid, holder=holder, ttl_seconds=ttl_seconds), None
    try:
        try_acquire = lock_db.try_acquire_compression_lock
    except Exception as exc:
        return None, exc
    if not callable(try_acquire):
        return None, TypeError("compression lock API is present but not callable")
    return try_acquire, None


# --- host timeout guard ---------------------------------------------------------------------------
# Runs a compression worker on the shared daemon pool under an idle + total-ceiling budget, fence-cancels it
# on a stall, retries once on the pinned fallback route (then the deterministic summary), waits out an admitted
# commit, and tracks the per-thread host-timeout outcome. ``agent.compaction.conversation_compression`` re-exports
# every name; those tests and callers patch there (``time``, ``resolve_context_compression_timeouts``, the pool
# getter/admission, ``_await_worker_within_budget``, the fallback-route resolver and retry,
# ``run_compress_context_with_progress_timeout``) are read through :func:`_facade` at call time.

logger = logging.getLogger("agent.compaction.conversation_compression")


def _facade():
    """The facade module, imported lazily: it imports this module at load time."""
    import agent.compaction.conversation_compression as facade
    return facade


def _monotonic() -> float:
    """``time.monotonic()`` read through the facade, so a patched ``agent.compaction.conversation_compression.time`` drives it."""
    return _facade().time.monotonic()


# A /stop that arrived after the summary stream had already crossed the no-progress stall window (#96775). An ordinary
# early /stop (``explicit_interrupt``) stays cooldown-neutral; this class arms the durable backoff so the next
# automatic turn does not re-enter the same stalled strategy.
STALL_INTERRUPTED_FAILURE_CLASS = "stall_interrupted"

# Pool size and admission cap (the facade's ``_try_admit_compression_job`` caps admissions at this count).
_COMPRESS_EXECUTOR_MAX_WORKERS = 4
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

# Bounded grace a fence-cancelled worker gets to exit before the host moves on (#97488). One that exits proves no
# provider call is in flight, so its lease may be released even on the total-ceiling path; one that doesn't is
# orphaned behind the poison fence and keeps its lease.
_CANCELLED_WORKER_TEARDOWN_GRACE_SECONDS = 5.0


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
    return _int(compressor._consecutive_timeout_failures) or 0 if isinstance(compressor, _TimeoutStrikeCounter) else 0


def _fallback_streak(agent: Any) -> int:
    compressor = agent.context_compressor if agent is not None else None
    return _int(compressor._fallback_compression_streak) or 0 if isinstance(compressor, _FallbackStreakCounter) else 0


def _join_cancelled_worker(future: Any, grace_seconds: float) -> bool:
    """Best-effort bounded join of a fence-cancelled compression worker.
    Returns True when the future settled within ``grace_seconds`` (thread provably exited); False for a
    still-running worker, which the caller must treat as an orphan behind the poison fence."""
    grace = 0.0
    with contextlib.suppress(TypeError, ValueError):
        grace = max(float(grace_seconds), 0.0)
    try:
        future.result(timeout=grace)
    except concurrent.futures.TimeoutError:
        # Aliases builtin TimeoutError (3.11+): also raised when the worker DIED with a timeout-class
        # error. That worker has exited, so report it settled or the caller orphans the lease (#63892).
        return future.done()
    except concurrent.futures.CancelledError:
        pass  # Never started; nothing can be in flight.
    except Exception:
        # The host already chose the fallback result; the fence keeps the failed attempt from touching state.
        logger.debug("cancelled compression worker exited with an exception", exc_info=True)
    return True


def _get_compress_timeout_executor():
    """Return the process-wide compress-timeout DaemonThreadPoolExecutor."""
    global _compress_timeout_executor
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
    """Return whether a pre-commit cancel landed after the stall window: the fence (or, without a fence, the attempt
    clock) had already sat idle for the configured inactivity budget, the condition the host timeout uses. The next
    automatic turn must not blindly retry that strategy (#96775); an early ``/stop`` stays cooldown-neutral."""
    if idle_timeout_seconds is None:
        idle_timeout_seconds, _ceiling = _facade().resolve_context_compression_timeouts()
    try:
        idle = float(idle_timeout_seconds)
        silent = commit_fence.seconds_since_progress() if commit_fence is not None else _monotonic() - float(started_at)
        return idle > 0 and float(silent) >= idle
    except Exception:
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
    approx_tokens: Optional[int], attempt_generation: Optional[int] = None,
) -> bool:
    """Persist a stall-interrupted cooldown after snapshot restore, on the same ladder as summary-LLM timeouts
    (#62452). Must run *after* ``_restore_compressor_attempt_state`` so rollback cannot wipe the new row. One stall
    adds one strike: when the host already recorded *attempt_generation*'s timeout (and the rollback replayed it), no
    second strike is added. Returns True when the stall's backoff is on record (here or by the host)."""
    compressor = agent.context_compressor
    if (not compression_attempt_stalled(commit_fence=commit_fence, started_at=started_at)
            or not isinstance(compressor, _TimeoutRecorder)):
        return False
    from agent.compaction.attempt import _record_worker_stall_failure
    error = f"{STALL_INTERRUPTED_FAILURE_CLASS}:{_stall_source_fingerprint(agent, messages, approx_tokens)}"
    try:
        recorded = _record_worker_stall_failure(compressor, error, "stall_interrupted", attempt_generation)
    except Exception:
        logger.debug("stall-interrupted compression cooldown persist failed", exc_info=True)
        return False
    if not recorded:
        logger.info(
            "Stall-interrupted compression backoff already recorded by the host (session=%s, generation=%s)",
            agent.session_id or "none", attempt_generation,
        )
        return True
    logger.info(
        "Recorded stall-interrupted compression backoff (session=%s, %s)", agent.session_id or "none", error)
    return True


def _entry_text(entry: dict, *keys: str) -> Optional[str]:
    """The first set one of ``keys`` as stripped text, or None when blank."""
    return str(next((entry[key] for key in keys if entry.get(key)), "")).strip() or None


def resolve_compression_fallback_route() -> Optional[dict]:
    """Return the first usable ``auxiliary.compression.fallback_chain`` entry.
    The aux client applies the chain only from its exception handler, so a silent stall never reaches it; this
    pins the route onto one bounded retry instead. Only the first complete entry (provider and model, the rule
    ``_resolve_fallback_entry`` applies too): if it errors, the aux client's own exception path walks the rest.
    ``None`` when none is usable (skip compression)."""
    try:
        from agent.auxiliary_client import _coerce_positive_timeout, _fallback_entry_api_key, _get_auxiliary_task_config
        chain = _get_auxiliary_task_config("compression").get("fallback_chain")
    except Exception:
        logger.debug("compression fallback_chain lookup failed", exc_info=True)
        return None
    for index, entry in enumerate(chain if isinstance(chain, list) else ()):
        if not isinstance(entry, dict):
            continue
        provider, model = _entry_text(entry, "provider"), _entry_text(entry, "model")
        if provider is None or model is None:
            continue
        try:
            api_key = _fallback_entry_api_key(entry)
        except Exception:
            logger.debug("compression fallback_chain[%d] api key resolution failed", index, exc_info=True)
            api_key = None
        return {
            "label": f"fallback_chain[{index}]({provider})",
            "provider": provider,
            "model": model,
            "base_url": _entry_text(entry, "base_url"),
            "api_key": api_key or None,
            "api_mode": _entry_text(entry, "api_mode", "transport"),
            "timeout": _coerce_positive_timeout(entry.get("timeout")),
        }
    return None


def _retry_compression_on_fallback_chain(
    *, telemetry_agent: Any = None, escalate_deterministic: bool = False, **attempt: Any,
) -> Optional[tuple[list, str]]:
    """Re-run an aborted compression with the summary route pinned: once on the configured chain entry,
    then — when ``escalate_deterministic`` (a stall backoff already burned one idle window this session,
    #112420) — once with the summary LLM skipped so compress() commits its deterministic fallback summary.
    ``attempt`` holds :func:`_run_pinned_compression_retry`'s other arguments. Returns ``(messages, system_prompt)``
    on real compression, else ``None`` and the caller degrades as before.

    A summary-model retry spends only the primary's REMAINING pre-commit budget
    (``precommit_deadline_monotonic``, shared with the primary attempt), so a stalled primary plus a
    stalled fallback cannot each burn a full ceiling; when the budget is spent the retry is skipped. The
    entry's own ``timeout`` (when declared) still sets the retry's idle window (#62452), clamped to that
    remaining budget. The deterministic route makes no provider call, so it keeps its own budget: it is
    the over-window last resort (#114594) and must not be starved by the routes that stalled before it.
    Known limitation (accepted, #96634 review): the retry re-runs the COMPLETE worker, which repeats
    memory/plugin pre-compression callbacks, so those must be idempotent (the built-in ones are)."""
    # An explicit stop is not a stalled route. The retry worker would abort on
    # the same event anyway, but starting one at all makes /stop look ignored.
    hard_cancel = telemetry_agent._hard_interrupt_requested if telemetry_agent is not None else None
    if isinstance(hard_cancel, threading.Event) and hard_cancel.is_set():
        return None
    routes = [_facade().resolve_compression_fallback_route()]
    if escalate_deterministic:
        from agent.compaction.context_compressor import DETERMINISTIC_SUMMARY_ROUTE
        routes.append(dict(DETERMINISTIC_SUMMARY_ROUTE))
    for route in routes:
        if route is None:
            continue
        recovered = _run_pinned_compression_retry(route, telemetry_agent=telemetry_agent, **attempt)
        if recovered is not None:
            return recovered
    return None


def _mint_retry_fence(new_fence: Optional[Callable[[], CompressionCommitFence]]) -> CompressionCommitFence:
    """The aborted fence refuses all commits; mint a fresh one via the host factory
    so a /stop during the retry serializes against THIS attempt's commit boundary."""
    try:
        fence = new_fence() if new_fence is not None else None
    except Exception:
        logger.warning("compression stall-fallback fence factory failed", exc_info=True)
        fence = None
    if isinstance(fence, CompressionCommitFence):
        return fence
    logger.warning(
        "compression stall-fallback retry running on an unpublished fence; "
        "hard-interrupt admission will read the aborted attempt's fence rather than the retry's commit boundary"
    )
    return CompressionCommitFence(monotonic=_monotonic)


def _run_pinned_compression_retry(
    route: dict, *, worker: Callable[[CompressionCommitFence], tuple[list, str]], messages: list,
    system_prompt_fallback: Any, idle_timeout_seconds: float, total_ceiling_seconds: float,
    precommit_deadline_monotonic: float,
    on_commit_overrun: Optional[Callable[[float, float], None]], on_timeout_cause: Optional[Callable[[bool, bool], None]],
    telemetry_agent: Any, new_fence: Optional[Callable[[], CompressionCommitFence]],
    hard_deadline_monotonic: Optional[float] = None,
) -> Optional[tuple[list, str]]:
    """One bounded re-run of ``worker`` with ``route`` pinned; ``None`` when it produced no compression."""
    from agent.compaction.context_compressor import pin_summary_route
    label, deterministic = route["label"], route.get("deterministic") is True
    if not deterministic and _monotonic() >= precommit_deadline_monotonic:
        logger.info("Skipping compression stall fallback on %s: the shared pre-commit ceiling is spent", label)
        return None
    fence = _mint_retry_fence(new_fence)
    idle = float(route.get("timeout") or idle_timeout_seconds)
    if deterministic:
        # No provider call to stall on: its own budget, not the leftover the stalled routes left.
        ceiling, deadline, hard_deadline = max(float(total_ceiling_seconds), idle), None, None
        logger.warning(
            "Context compression stalled on every summary route — committing the %s (no summary model) "
            "before continuing without compression", label,
        )
    else:
        ceiling, deadline = precommit_deadline_monotonic - _monotonic(), precommit_deadline_monotonic
        hard_deadline = hard_deadline_monotonic
        if ceiling <= 0:
            fence.revoke_commit_admission()
            logger.info("Skipping compression stall fallback on %s: its setup spent the shared pre-commit ceiling", label)
            return None
        logger.warning(
            "Context compression stalled on the configured summary route — "
            "retrying once on %s (%s) within %.1fs of the shared pre-commit budget before continuing "
            "without compression", label, route["model"], ceiling,
        )
    streak_before = _fallback_streak(telemetry_agent)
    try:
        with pin_summary_route(route):
            result = _facade().run_compress_context_with_progress_timeout(
                worker=worker, messages=messages, system_prompt_fallback=system_prompt_fallback,
                idle_timeout_seconds=idle, total_ceiling_seconds=ceiling, on_commit_overrun=on_commit_overrun,
                on_timeout_cause=on_timeout_cause, fence=fence, telemetry_agent=telemetry_agent,
                stall_fallback=False, precommit_deadline_monotonic=deadline, hard_deadline_monotonic=hard_deadline,
            )
    except Exception:
        # The primary already failed; a failing fallback must degrade, never
        # turn "continue without compression" into a raised turn.
        logger.warning("Context compression fallback attempt on %s failed", label, exc_info=True)
        return None
    if result[0] is messages:
        # Aborted or no-op: the worker hands back the caller's own list.
        logger.warning(
            "Context compression fallback attempt on %s produced no compression; continuing without compression", label)
        return None
    # A pinned summary call that failed still commits (static fallback summary under the default
    # abort_on_summary_failure=false); the streak bump is the post-commit tell. Never call that "recovered".
    if deterministic or _fallback_streak(telemetry_agent) > streak_before:
        logger.warning(
            "Context compression committed a deterministic fallback summary on %s after the primary summary route "
            "stalled (no summary model produced output)", label,
        )
    else:
        logger.info("Context compression recovered on %s after the primary summary route stalled", label)
    return result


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
        wait_slice = min(max(idle - fence.seconds_since_progress(), 0.005), remaining_ceiling)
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
            since_progress = fence.seconds_since_progress()
            if fence.deadline_exceeded or since_progress >= idle:
                return False, None
            logger.info(
                "Context compression still streaming after %.0fs (last progress %.1fs ago) — extending wait (ceiling %.0fs)",
                _monotonic() - wait_started, since_progress, ceiling,
            )


def _await_in_flight_commit(
    future: Any, *, ceiling: float, wait_started: float, on_commit_overrun: Optional[Callable[[float, float], None]]
) -> Any:
    """begin_commit won the race: the SessionDB mutation cannot be fence-cancelled, so wait
    in bounded slices, logging (escalating) + surfacing once via ``on_commit_overrun``
    WHILE the commit hangs. Never silently hung or abandoned.
    """
    overrun_reports = 0
    while True:
        waited = _monotonic() - wait_started
        remaining = ceiling - waited
        if remaining <= 0:
            # Bounded increments so each overrun window is visible in logs rather than one silent unbounded block.
            remaining = min(_COMMIT_OVERRUN_WAIT_SLICE_SECONDS, max(ceiling, 0.05))
            overrun_reports += 1
            logger.log(
                logging.WARNING if overrun_reports <= 2 else logging.ERROR,
                "Context compression SessionDB commit still running "
                "%.1fs past the total ceiling (waited %.1fs, ceiling %.1fs); commit cannot be abandoned mid-flight — "
                "continuing to wait (check SessionDB health if this persists)", waited - ceiling, waited, ceiling,
            )
            if overrun_reports == 1 and on_commit_overrun is not None:
                with _facade()._swallow('compress_context commit-overrun callback failed', exc_info=True):
                    on_commit_overrun(waited, ceiling)
        try:
            return future.result(timeout=remaining)
        except concurrent.futures.TimeoutError:
            # Aliases builtin TimeoutError (3.11+): also fires when the commit worker died with one (#63892).
            # A settled future never unsettles — this ceiling-less loop spun forever; re-raise the worker's error.
            if future.done():
                return future.result()


def _cancel_or_join_worker(fence: CompressionCommitFence) -> bool:
    """Cancel pre-commit; ``False`` when an admitted commit owns the fence (caller waits)."""
    # begin_commit holds the fence lock until finish_commit, so try_cancel spins
    # forever on a hung commit; lock-free marker makes the overrun loop reachable.
    while not fence.commit_in_flight:
        cancelled = fence.try_cancel_before_commit()
        if cancelled is not None:
            return cancelled
        # Fence is held only transiently here, but that window rides SessionDB write
        # patience (seconds). 25ms keeps sub-tick latency without a 1kHz spin.
        _facade().time.sleep(0.025)
    return False


def _release_cancelled_worker(
    future: Any, fence: CompressionCommitFence, *, total_exhausted: bool, ceiling: float
) -> None:
    """Free the cancelled worker's durable lease via the holder-qualified hook (no ABA), so a new compressor can
    acquire at once. Total-ceiling only: bounded grace for the worker to exit (#97488; it checks the fence between
    provider phases, an uninterruptible call is orphaned). An idle stall skips the join: the worker is hung, the
    fallback needs a prompt return (#76354 S3), and the fence guards (the host's timeout record survives its late
    rollback: see attempt.py)."""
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


@dataclass(frozen=True, slots=True)
class _Budget:
    """One host wait's limits, armed at ``started``: ``full_*`` as configured, the others clamped to ``deadline``."""

    full_idle: float
    full_ceiling: float
    started: float
    deadline: float

    @property
    def ceiling(self) -> float:
        return min(self.full_ceiling, self.deadline - self.started)

    @property
    def idle(self) -> float:
        return min(self.full_idle, self.ceiling)


@dataclass(frozen=True, slots=True)
class _Finished:
    """The worker's own result is authoritative."""

    result: tuple[list, str]


@dataclass(frozen=True, slots=True)
class _Stalled:
    """Nothing was compressed and nothing still can be: the worker is settled or cancelled, its lease free (or
    retained until an orphan exits), so the stall ladder may run."""


@dataclass(frozen=True, slots=True)
class _HostWait:
    """One armed host wait on a submitted worker."""

    future: concurrent.futures.Future
    fence: CompressionCommitFence
    messages: list
    budget: _Budget
    stall_fallback: bool
    on_timeout_cause: Optional[Callable[[bool, bool], None]]
    on_commit_overrun: Optional[Callable[[float, float], None]]

    def _report_cause(self, total_exhausted: bool) -> None:
        if self.on_timeout_cause is not None:
            with _facade()._swallow('compress_context timeout-cause callback failed', exc_info=True):
                self.on_timeout_cause(total_exhausted, self.fence.progress_observed)

    def _is_stalled_noop(self, result: tuple[list, str]) -> bool:
        """A worker that observed the deadline/cancel returns the SAME messages object it was handed."""
        return self.stall_fallback and result[0] is self.messages

    def settle(self) -> _Finished | _Stalled:
        """Wait out the budgets, then cancel before the commit or join the admitted one."""
        fence, ceiling, started = self.fence, self.budget.ceiling, self.budget.started
        settled, result = _facade()._await_worker_within_budget(
            self.future, fence, idle=self.budget.idle, ceiling=ceiling, wait_started=started)
        if settled:
            # A cooperative summary call can observe the deadline, unwind and return the unchanged snapshot just
            # BEFORE future.result() times out. Same as a host-side stall; otherwise whether the deterministic
            # fallback runs depends on a thread-scheduling race at the deadline.
            if not (fence.deadline_exceeded and self._is_stalled_noop(result)):
                return _Finished(result)
            self._report_cause(True)
            return _Stalled()
        # A not-yet-started future must not linger as a stale queued job (no-op for a running worker).
        self.future.cancel()
        total_exhausted = fence.deadline_exceeded
        if total_exhausted:
            # A total-ceiling candidate may be unwinding a healthy provider call; keep its
            # lease until it exits so no other attempt overlaps the unchanged source.
            fence.retain_compression_lock_until_worker_done()
        self._report_cause(total_exhausted)
        if _cancel_or_join_worker(fence):
            _release_cancelled_worker(self.future, fence, total_exhausted=total_exhausted, ceiling=ceiling)
            return _Stalled()
        result = _await_in_flight_commit(
            self.future, ceiling=effective_ceiling(fence, ceiling, started), wait_started=started,
            on_commit_overrun=self.on_commit_overrun)
        # The cancelled worker can race the host into its commit section while unwinding a stalled summary; a
        # commit that is only the unchanged snapshot is a stall too.
        return _Stalled() if self._is_stalled_noop(result) else _Finished(result)


def _submit_compression_job(
    worker: Callable[[CompressionCommitFence], tuple[list, str]], fence: CompressionCommitFence, messages: list,
    telemetry_agent: Any,
) -> Optional[concurrent.futures.Future]:
    """Offload ``worker(fence)`` to the shared pool; None when every slot is busy. A queued job would silently wait
    out its whole budget unstarted and could run stale later, so a full pool refuses instead (#76354)."""
    from agent.compaction.ui.telemetry import _emit_compression_attempt_telemetry
    from tools.context import propagate_context_to_thread
    facade = _facade()
    executor = facade._get_compress_timeout_executor()
    if not facade._try_admit_compression_job():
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
        return None

    def fence_gated_worker(worker_fence: CompressionCommitFence):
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
        future = executor.submit(propagate_context_to_thread(fence_gated_worker), fence)
    except BaseException:
        facade._release_compression_admission()
        raise
    future.add_done_callback(facade._release_compression_admission)
    return future


def _report_stall(
    on_timeout: Optional[Callable[[float, float, float], None]], budget: _Budget, waited: float, since_progress: float,
) -> None:
    if on_timeout is not None:
        with _facade()._swallow('compress_context timeout callback failed', exc_info=True):
            on_timeout(budget.idle, waited, since_progress)
        return
    logger.warning(
        "Context compression made no progress for %.1fs (total wait %.1fs, ceiling %.1fs); continuing without "
        "compression", since_progress, waited, budget.ceiling,
    )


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
    ``request_exceeds_window``: the request this compaction must shrink is above the model's context window, so
    "continue without compression" is not an option. A summary that keeps streaming while reclaiming nothing may then
    hold the host for one inactivity budget only (#116472), and the FIRST stall escalates to the deterministic
    fallback summary instead of waiting for a prior stall in the session (#114594).
    ``precommit_deadline_monotonic``: an absolute deadline inherited from an earlier attempt (the stall
    retry passes the primary's), clamping this attempt's ceiling so the attempts share one budget.
    ``hard_deadline_monotonic``: an outer limit prompt reading cannot extend; the fallback retry inherits it."""
    if idle_timeout_seconds <= 0:
        raise ValueError(
            "run_compress_context_with_progress_timeout requires "
            "idle_timeout_seconds > 0; call compress_context directly to disable"
        )

    def uncompressed() -> tuple[list, str]:
        return messages, system_prompt_fallback() if callable(system_prompt_fallback) else system_prompt_fallback

    full_idle, started = float(idle_timeout_seconds), _monotonic()
    full_ceiling = full_idle if request_exceeds_window else max(float(total_ceiling_seconds), full_idle)
    deadline = started + full_ceiling if precommit_deadline_monotonic is None else precommit_deadline_monotonic
    budget = _Budget(full_idle, full_ceiling, started, min(deadline, hard_deadline_monotonic or math.inf))
    if budget.ceiling <= 0:
        if fence is not None:
            fence.revoke_commit_admission()
        return uncompressed()
    fence = fence if fence is not None else CompressionCommitFence(monotonic=_monotonic)
    fence.cap_deadline_monotonic(hard_deadline_monotonic)
    fence.set_precommit_deadline_monotonic(budget.deadline)
    # Read BEFORE this attempt runs: its own stall, recorded during the unwind below, is not a prior failure.
    escalate_deterministic = request_exceeds_window or _prior_timeout_failures(telemetry_agent) >= 1
    future = _submit_compression_job(worker, fence, messages, telemetry_agent)
    if future is None:
        return uncompressed()
    try:
        outcome = _HostWait(
            future, fence, messages, budget, stall_fallback, on_timeout_cause, on_commit_overrun).settle()
    except BaseException:
        # Any unwind while waiting: revoke commit admission and release the worker's
        # lease before the host unwinds, so the detached worker can never publish.
        fence.revoke_commit_admission()
        raise
    match outcome:
        case _Finished(result):
            return result
        case _Stalled():
            pass
        case _:
            assert_never(outcome)
    # Sampled before the retry chain so the reported wait is the stall itself, not stall + retry.
    waited, since_progress = _monotonic() - started, fence.seconds_since_progress()
    # The retry runs BEFORE on_timeout: that callback records the summary-failure cooldown, which would
    # no-op the retry's summary call.
    recovered = _facade()._retry_compression_on_fallback_chain(
        worker=fallback_worker or worker, messages=messages, system_prompt_fallback=system_prompt_fallback,
        idle_timeout_seconds=full_idle, total_ceiling_seconds=full_ceiling,
        # Prompt reading moves the fence deadline after the primary armed it.
        precommit_deadline_monotonic=fence.deadline_monotonic or budget.deadline, on_commit_overrun=on_commit_overrun,
        on_timeout_cause=on_timeout_cause, telemetry_agent=telemetry_agent, new_fence=new_fence,
        escalate_deterministic=escalate_deterministic, hard_deadline_monotonic=hard_deadline_monotonic,
    ) if stall_fallback else None
    if recovered is not None:
        return recovered
    _report_stall(on_timeout, budget, waited, since_progress)
    return uncompressed()


# --- per-thread timeout outcome -------------------------------------------------------------------

_TIMEOUT_STATE_ATTR = "_context_compression_timeout_state"


class _CompressionTimeoutState(threading.local):
    """One thread's owned-compression timeout outcome (``None`` until this thread writes one)."""

    timed_out: Optional[bool] = None


def _set_context_compression_timeout_outcome(agent: Any, timed_out: bool) -> None:
    """Write this thread's owned-compression timeout outcome, and the ``agent._last_compression_timed_out`` mirror
    that stays authoritative for minimal agent doubles that do not support ``vars()``."""
    with contextlib.suppress(TypeError):
        # ``setdefault`` is atomic: two threads' first writes share one state object.
        state = vars(agent).setdefault(_TIMEOUT_STATE_ATTR, _CompressionTimeoutState())
        if not isinstance(state, _CompressionTimeoutState):
            state = vars(agent)[_TIMEOUT_STATE_ATTR] = _CompressionTimeoutState()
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
    with contextlib.suppress(TypeError):
        state = vars(agent).get(_TIMEOUT_STATE_ATTR)
        if isinstance(state, _CompressionTimeoutState):
            return state.timed_out is True
    return compression_timeout_mirror(agent)
