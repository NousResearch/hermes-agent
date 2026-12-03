"""Cross-profile provider cooldown shared through one SQLite file.

Each profile builds its own agent, so ``_rate_limited_until`` is per-agent and in-memory.
A 429 observed by one profile was therefore invisible to every other profile, which kept
retrying the same provider inside the same window. This module is the one shared record.

Scope note: this is NOT pacing. There is no RPM ceiling and no request reservation; the
only rate-limit mechanism is the persisted 429 cooldown (user decision 2026-12-01). This
module only makes an already-observed 429 visible across profiles.

The same store carries the organization circuit breaker: three rate-limit-class failures
(rate_limit, billing, upstream_rate_limit) for one provider inside ten minutes open a
five-minute window during which the provider's remaining breaker time is applied to every
profile's local cooldown. Other provider failures (5xx, timeouts) do not feed the breaker.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS provider_cooldown (
    provider TEXT PRIMARY KEY,
    until_epoch REAL NOT NULL,
    updated_at REAL NOT NULL
)
"""

_BREAKER_SCHEMA = """
CREATE TABLE IF NOT EXISTS provider_breaker (
    provider TEXT PRIMARY KEY,
    failures INTEGER NOT NULL,
    window_start REAL NOT NULL,
    open_until REAL NOT NULL
)
"""


def _db_path() -> Path:
    from hermes_constants import get_default_hermes_root

    return Path(get_default_hermes_root()) / "shared_cooldowns.db"


_BUSY_TIMEOUT_MS = 3000
_WRITE_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = (0.05, 0.15)

_wal_ready: set[str] = set()
_wal_lock = threading.Lock()


def _ensure_wal(con: sqlite3.Connection, path: Path) -> None:
    """Put the file in WAL once per process instead of racing on every connect.

    ``PRAGMA journal_mode=WAL`` takes a write lock on the file. Running it on every connect made
    two profiles arming a cooldown at the same moment fail with ``database is locked`` before
    ``busy_timeout`` even applied, and the dropped arm was silently swallowed.
    """
    key = str(path)
    if key in _wal_ready:
        return
    with _wal_lock:
        if key in _wal_ready:
            return
        try:
            current = con.execute("PRAGMA journal_mode").fetchone()
            if current is not None and str(current[0]).lower() == "wal":
                _wal_ready.add(key)
                return
            con.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError as exc:
            # Another writer holds the file right now: stay on the rollback journal and retry on
            # the next connect rather than losing the caller's write.
            logger.debug("shared cooldown WAL switch deferred for %s: %s", key, exc)
            return
        _wal_ready.add(key)


def _connect(path: Path) -> sqlite3.Connection:
    """Open the store with the busy timeout armed before any lock-taking pragma."""
    con = sqlite3.connect(path, timeout=_BUSY_TIMEOUT_MS / 1000)
    try:
        con.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        _ensure_wal(con, path)
        con.execute(_SCHEMA)
        con.execute(_BREAKER_SCHEMA)
    except BaseException:
        con.close()
        raise
    return con


def _is_lock_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "locked" in text or "busy" in text


def _log_write_failure(action: str, provider: str, exc: BaseException) -> None:
    """A dropped cooldown write is a real (if non-fatal) loss: warn, never hide it."""
    log = logger.warning if _is_lock_error(exc) else logger.debug
    log("shared cooldown %s failed for %s: %s", action, provider, exc)


def _open_with_retry(path: Path) -> sqlite3.Connection:
    """Connect, retrying the transient lock errors concurrent profiles produce."""
    for attempt in range(_WRITE_ATTEMPTS - 1):
        try:
            return _connect(path)
        except sqlite3.OperationalError as exc:
            if not _is_lock_error(exc):
                raise
            time.sleep(_RETRY_BACKOFF_SECONDS[min(attempt, len(_RETRY_BACKOFF_SECONDS) - 1)])
    return _connect(path)


def _attempt_write(path: Path, work):
    con = _connect(path)
    try:
        with con:
            con.execute("BEGIN IMMEDIATE")
            return work(con)
    finally:
        con.close()


def _write(path: Path, work):
    """Run ``work(con)`` inside one ``BEGIN IMMEDIATE``, retrying lock contention."""
    for attempt in range(_WRITE_ATTEMPTS - 1):
        try:
            return _attempt_write(path, work)
        except sqlite3.OperationalError as exc:
            if not _is_lock_error(exc):
                raise
            time.sleep(_RETRY_BACKOFF_SECONDS[min(attempt, len(_RETRY_BACKOFF_SECONDS) - 1)])
    return _attempt_write(path, work)


def arm_cooldown(provider: str, seconds: float) -> float | None:
    """Record a cooldown for *provider*, keeping the later expiry. Fail-open."""
    provider = (provider or "").strip().lower()
    if not provider or seconds is None or seconds <= 0:
        return None
    until = time.time() + float(seconds)
    try:
        _write(
            _db_path(),
            lambda con: con.execute(
                "INSERT INTO provider_cooldown (provider, until_epoch, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(provider) DO UPDATE SET "
                "until_epoch = MAX(provider_cooldown.until_epoch, excluded.until_epoch), "
                "updated_at = excluded.updated_at",
                (provider, until, time.time()),
            ),
        )
        return until
    except Exception as exc:  # cooldown state must never block a turn
        _log_write_failure("arm", provider, exc)
        return None


def remaining_cooldown(provider: str) -> int:
    """Seconds left on *provider*'s shared cooldown; 0 when absent, expired or unreadable."""
    provider = (provider or "").strip().lower()
    if not provider:
        return 0
    try:
        con = _open_with_retry(_db_path())
        try:
            row = con.execute(
                "SELECT until_epoch FROM provider_cooldown WHERE provider = ?", (provider,)
            ).fetchone()
            if row is None:
                return 0
            remaining = int(float(row[0]) - time.time())
            if remaining <= 0:
                with con:
                    con.execute("DELETE FROM provider_cooldown WHERE provider = ?", (provider,))
                return 0
            return remaining
        finally:
            con.close()
    except Exception as exc:
        logger.debug("shared cooldown read failed for %s: %s", provider, exc)
        return 0


def apply_to_agent(agent, provider: str) -> int:
    """Raise *agent*'s local cooldown to the shared remaining window. Returns seconds applied."""
    remaining = max(remaining_cooldown(provider), breaker_remaining(provider))
    if remaining <= 0:
        return 0
    try:
        current = getattr(agent, "_rate_limited_until", 0) or 0
        agent._rate_limited_until = max(current, time.monotonic() + remaining)
    except Exception as exc:
        logger.debug("shared cooldown apply failed for %s: %s", provider, exc)
        return 0
    return remaining


def _apply_breaker_failure(
    con: sqlite3.Connection,
    provider: str,
    now: float,
    threshold: int,
    window_seconds: float,
    open_seconds: float,
) -> float:
    """Count one failure inside the caller's transaction; return the resulting ``open_until``."""
    row = con.execute(
        "SELECT failures, window_start, open_until FROM provider_breaker WHERE provider = ?",
        (provider,),
    ).fetchone()
    failures, window_start, open_until = (row if row else (0, now, 0.0))
    if now - float(window_start) > window_seconds:
        failures, window_start = 0, now
    failures += 1
    if failures >= threshold:
        open_until = now + open_seconds
        failures = 0  # next window starts fresh after the breaker opens
        window_start = now
    con.execute(
        "INSERT INTO provider_breaker (provider, failures, window_start, open_until) "
        "VALUES (?, ?, ?, ?) ON CONFLICT(provider) DO UPDATE SET "
        "failures = excluded.failures, window_start = excluded.window_start, "
        "open_until = excluded.open_until",
        (provider, failures, window_start, open_until),
    )
    return float(open_until)


def record_failure(
    provider: str,
    threshold: int = 3,
    window_seconds: float = 600,
    open_seconds: float = 300,
) -> bool:
    """Count one rate-limit-class failure (rate_limit, billing, upstream_rate_limit).

    Opens the breaker once *threshold* such failures land inside the window; other provider
    failures (5xx, timeouts) are not counted. Returns True when the breaker is open after this
    failure. Fail-open on store errors.
    """
    provider = (provider or "").strip().lower()
    if not provider:
        return False
    now = time.time()
    try:
        open_until = _write(
            _db_path(),
            lambda con: _apply_breaker_failure(
                con, provider, now, threshold, window_seconds, open_seconds
            ),
        )
        return float(open_until) > now
    except Exception as exc:
        _log_write_failure("breaker record", provider, exc)
        return False


def arm_cooldown_and_record_failure(
    provider: str,
    seconds: float,
    *,
    threshold: int = 3,
    window_seconds: float = 600,
    open_seconds: float = 300,
) -> bool:
    """Arm the shared cooldown and count one rate-limit-class failure in a single transaction.

    Both writes happen on one connection inside one ``BEGIN IMMEDIATE`` so two profiles hitting
    429 at the same moment serialise instead of losing a write to a lock conflict. The failure
    count covers rate-limit-class failures only (rate_limit, billing, upstream_rate_limit);
    5xx/timeout failures are not counted. Returns True when the breaker is open after this
    failure. Lock contention is retried a few times, then swallowed fail-open (False): a turn is
    never blocked by the cooldown bookkeeping, and the surviving lock error is logged at warning
    level instead of disappearing.
    """
    provider = (provider or "").strip().lower()
    if not provider:
        return False
    now = time.time()
    until = now + float(seconds) if seconds is not None and seconds > 0 else 0.0

    def work(con: sqlite3.Connection) -> float:
        if until > 0:
            con.execute(
                "INSERT INTO provider_cooldown (provider, until_epoch, updated_at) "
                "VALUES (?, ?, ?) ON CONFLICT(provider) DO UPDATE SET "
                "until_epoch = MAX(provider_cooldown.until_epoch, excluded.until_epoch), "
                "updated_at = excluded.updated_at",
                (provider, until, now),
            )
        return _apply_breaker_failure(
            con, provider, now, threshold, window_seconds, open_seconds
        )

    try:
        open_until = _write(_db_path(), work)
        return float(open_until) > now
    except Exception as exc:
        _log_write_failure("cooldown/breaker write", provider, exc)
        return False


def breaker_remaining(provider: str) -> int:
    """Seconds the organization breaker is open for *provider*; 0 when closed/unreadable."""
    provider = (provider or "").strip().lower()
    if not provider:
        return 0
    try:
        con = _open_with_retry(_db_path())
        try:
            row = con.execute(
                "SELECT open_until FROM provider_breaker WHERE provider = ?", (provider,)
            ).fetchone()
            if row is None:
                return 0
            remaining = int(float(row[0]) - time.time())
            return max(0, remaining)
        finally:
            con.close()
    except Exception as exc:
        logger.debug("circuit breaker read failed for %s: %s", provider, exc)
        return 0
