"""Activity heartbeat, durable lock lease refresher, and lease coordination for ``agent/compaction/``."""

from __future__ import annotations

import contextlib
import logging
import math
import threading
from typing import Any, Optional

from agent.compaction.persistence import lock_attestation as compression_lock_attestation
from agent.compaction.persistence.fence import CompressionCommitFence
from agent.context_engine import CompactionProgressText
from agent.context_engine.host import CompactionLifecycle
from agent.session_activity import ActivityProvenance, normalize_activity_provenance

logger = logging.getLogger(__name__)

_TERMINAL_COMPRESSION_PROVENANCES = frozenset(
    {ActivityProvenance.AGENT_COMPRESSION_TIMEOUT, ActivityProvenance.AGENT_COMPRESSION_COOLDOWN}
)

COMPACTION_STATUS_MARKER = "Compacting context"
COMPACTION_HEARTBEAT_STATUS = CompactionProgressText(
    f"🗜️ {COMPACTION_STATUS_MARKER} — still summarizing earlier conversation so I can continue..."
)


@contextlib.contextmanager
def _swallow(message: str, *, exc_info: bool = False):
    """Run a best-effort block; on Exception log ``message`` at DEBUG and continue."""
    try:
        yield
    except Exception as exc:  # health: allow BLE001 -- best-effort heartbeat/refresher boundary moved from conversation_compression.py
        logger.debug(message, exc_info=True) if exc_info else logger.debug(message, exc)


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
            interval_seconds = getattr(agent, "_compression_activity_heartbeat_interval", 60.0)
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
        with _swallow("compression activity heartbeat touch failed", exc_info=True):
            if not allow_terminal_overwrite:
                if self._should_suppress():
                    return
                current = normalize_activity_provenance(getattr(self._agent, "_last_activity_provenance", None))
                if current in _TERMINAL_COMPRESSION_PROVENANCES:
                    self._suppressed = True
                    return
            touch = getattr(self._agent, "_touch_activity", None)
            if callable(touch):
                if not allow_terminal_overwrite and self._should_suppress():
                    return
                touch(
                    desc,
                    provenance=ActivityProvenance.AGENT_COMPRESSION,
                    force_persist=force_persist,
                    **({} if self._persist_activity else {"persist": False}),
                )

    def _emit_progress_status(self) -> None:
        if not self._emit_client_status:
            return
        emit = getattr(self._agent, "_emit_status", None)
        if not callable(emit):
            return
        try:
            emit(COMPACTION_HEARTBEAT_STATUS)
        except Exception:
            logger.debug("status emit error in compression heartbeat", exc_info=True)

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
                logger.debug(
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
        self.attest_bound: Optional[compression_lock_attestation.LeaseBound] = None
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
                compression_lock_attestation.attest_in_place_fenced(self.holder, bound)

    def release_holder_only(self) -> None:
        with self._release_guard:
            if self._released:
                return
            self._released = True
            if self.holder is not None:
                compression_lock_attestation.withdraw(self.holder)
            if getattr(self._agent, "_active_compression_lock_holder", None) == self.holder:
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
