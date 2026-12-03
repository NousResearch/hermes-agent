"""Shared-backend resource manager: session token budgets, a cross-process prefill lock, backpressure.

One local inference server (Ollama, llama.cpp) is shared by every Hermes process on the machine: the
gateway, TUI sessions, cron runners. Its prefix cache and memory are global, and Ollama's MLX runner
serves one request at a time, so two large sessions that alternate evict each other's cache and pay a
full re-prefill on every switch. This module coordinates them through small files under the Hermes
root (``run/adaptive_compression/<backend>/``), so it works across processes and profiles:

- **Heartbeats** (``sessions/<owner>.json``): each active session writes its current prompt size. The
  per-session budget is ``session_token_budget`` or, when only ``global_token_budget`` is set, the
  global budget divided by the number of sessions seen within ``session_idle_seconds``.
- **Prefill lock** (``prefill.lock``, ``flock``): taken before a request is sent and released at the
  first streamed token (or when the call returns), so at most one prefill runs at a time. Waiting is
  bounded by ``prefill_lock_timeout_seconds`` and interruptible; on timeout the request proceeds
  without the lock (backpressure, never a deadlock).
- **Backpressure**: a request that had to wait for the lock marks the backend as contended for a short
  while; :meth:`ResourceManager.contended` lets the controller treat the session budget as binding.

Everything here is best-effort: any OS error degrades to "no coordination" and is logged at DEBUG.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import fcntl  # POSIX only; elsewhere the prefill lock is a no-op.
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

from agent.adaptive_compression.metrics import METRICS

logger = logging.getLogger("agent.adaptive_compression")

_CONTENTION_SECONDS = 120.0
_POLL_SECONDS = 0.25
_SAFE = re.compile(r"[^a-zA-Z0-9_.-]+")


def _default_root() -> Path:
    from hermes_constants import get_default_hermes_root

    return Path(get_default_hermes_root()) / "run" / "adaptive_compression"


def _backend_dir_name(backend: str) -> str:
    readable = _SAFE.sub("_", backend or "unknown")[:40]
    return f"{readable}-{hashlib.sha1((backend or '').encode()).hexdigest()[:8]}"


class PrefillSlot:
    """A held (or skipped) prefill lock; :meth:`release` is idempotent and thread-safe."""

    def __init__(self, fd: Optional[int], waited: float, acquired: bool) -> None:
        self._fd = fd
        self._mutex = threading.Lock()
        self.waited = waited
        self.acquired = acquired

    def release(self) -> None:
        with self._mutex:
            fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            logger.debug("adaptive_compression: prefill unlock failed", exc_info=True)
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> PrefillSlot:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class ResourceManager:
    """File-backed coordination for one Hermes root. Cheap to construct; holds no open files."""

    def __init__(self, root: Optional[Path] = None, *, clock: Callable[[], float] = time.time) -> None:
        self._root = Path(root) if root is not None else None
        self._clock = clock

    @property
    def root(self) -> Path:
        if self._root is None:
            self._root = _default_root()
        return self._root

    def _dir(self, backend: str, *parts: str) -> Path:
        path = self.root.joinpath(_backend_dir_name(backend), *parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ── session budgets ──────────────────────────────────────────────────

    def heartbeat(self, backend: str, owner: str, context_tokens: int) -> None:
        """Record that ``owner`` is active on ``backend`` with a prompt of ``context_tokens``."""
        try:
            path = self._dir(backend, "sessions") / f"{_SAFE.sub('_', owner)[:80]}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"tokens": int(context_tokens), "at": self._clock(), "pid": os.getpid()}))
            os.replace(tmp, path)
        except OSError:
            logger.debug("adaptive_compression: heartbeat failed", exc_info=True)

    def forget(self, backend: str, owner: str) -> None:
        try:
            (self._dir(backend, "sessions") / f"{_SAFE.sub('_', owner)[:80]}.json").unlink(missing_ok=True)
        except OSError:
            pass

    def active_sessions(self, backend: str, idle_seconds: float) -> dict[str, int]:
        """``{owner: tokens}`` for sessions whose heartbeat is younger than ``idle_seconds``."""
        now, found = self._clock(), {}
        try:
            for path in self._dir(backend, "sessions").glob("*.json"):
                try:
                    data = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                if now - float(data.get("at", 0)) <= idle_seconds:
                    found[path.stem] = int(data.get("tokens", 0))
                elif now - float(data.get("at", 0)) > 4 * idle_seconds:
                    path.unlink(missing_ok=True)  # stale heartbeat of a session that went away
        except OSError:
            logger.debug("adaptive_compression: session scan failed", exc_info=True)
        return found

    def session_budget(self, backend: str, owner: str, *, global_budget: int, session_budget: int,
                       idle_seconds: float, share: bool = True) -> Optional[int]:
        """The prompt-token budget for ``owner`` now, or None when budgeting is off.

        ``share=False`` (no contention) leaves the global budget undivided."""
        budgets = [session_budget] if session_budget > 0 else []
        if global_budget > 0 and not share:
            budgets.append(global_budget)
        elif global_budget > 0:
            active = self.active_sessions(backend, idle_seconds)
            active.setdefault(_SAFE.sub("_", owner)[:80], 0)
            budgets.append(global_budget // max(1, len(active)))
        return min(budgets) if budgets else None

    # ── prefill lock / backpressure ──────────────────────────────────────

    def acquire_prefill(self, backend: str, *, timeout: float,
                        interrupted: Callable[[], bool] = lambda: False) -> PrefillSlot:
        """Wait (bounded, interruptible) for the backend's prefill lock. Never raises."""
        if fcntl is None or not backend:
            return PrefillSlot(None, 0.0, False)
        start = time.monotonic()
        try:
            fd = os.open(self._dir(backend) / "prefill.lock", os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            logger.debug("adaptive_compression: prefill lock unavailable", exc_info=True)
            return PrefillSlot(None, 0.0, False)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                waited = time.monotonic() - start
                METRICS.observe("prefill_lock_wait_seconds", waited)
                if waited >= _POLL_SECONDS:
                    self._mark_contended(backend)
                    METRICS.count_event("prefill_lock_waited", "contended", "budget")
                return PrefillSlot(fd, waited, True)
            except BlockingIOError:
                pass
            except OSError:
                os.close(fd)
                return PrefillSlot(None, time.monotonic() - start, False)
            waited = time.monotonic() - start
            if waited >= timeout or interrupted():
                os.close(fd)
                self._mark_contended(backend)
                reason = "interrupted" if waited < timeout else "timeout"
                METRICS.count_event("prefill_lock_skipped", reason, "budget")
                logger.info("adaptive_compression.prefill_lock_skipped reason=%s waited=%.1f", reason, waited)
                return PrefillSlot(None, waited, False)
            time.sleep(_POLL_SECONDS)

    def _mark_contended(self, backend: str) -> None:
        try:
            (self._dir(backend) / "contended").write_text(str(self._clock()))
        except OSError:
            pass

    def contended(self, backend: str) -> bool:
        """True when a request on ``backend`` recently had to wait for the prefill lock."""
        try:
            stamp = float((self._dir(backend) / "contended").read_text() or 0)
        except (OSError, ValueError):
            return False
        return self._clock() - stamp <= _CONTENTION_SECONDS


MANAGER = ResourceManager()
