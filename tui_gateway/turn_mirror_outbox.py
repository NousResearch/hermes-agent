"""Durable, ordered outbox for mirrored local turns.

Mirror sends are fire-and-forget by nature: the turn they mirror has already completed on the
local surface, so nothing may block it.  A plain daemon thread loses the message when the app
quits, the network drops, or the platform rate-limits the burst.  This outbox keeps each pending
mirror in the profile's own SQLite store and drains it strictly in order per chat:

* one row per ``(session, turn)`` — the primary key is the idempotency key;
* one worker per ``platform:chat_id``, so a slow/failed send never overtakes the next turn;
* attempts with exponential backoff (and the platform's own flood wait when it states one);
* rows left in ``sending`` by a crash become due again after a grace period;
* the worker is spawned through :func:`spawn_context_thread`, preserving the caller's profile
  context (HERMES_HOME / secret scope) instead of silently delivering as the default profile.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from typing import Optional

from hermes_constants import get_process_hermes_home

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 5
_BACKOFF_SECONDS = (30.0, 60.0, 120.0, 300.0)
_STALE_SENDING_SECONDS = 600.0
_FLOOD_RE = re.compile(r"flood_control:\s*(\d+(?:\.\d+)?)|retry in\s+(\d+(?:\.\d+)?)", re.IGNORECASE)

_DB_LOCK = threading.Lock()
_WORKERS: set[tuple[str, str]] = set()
_WORKERS_LOCK = threading.Lock()
_RESUMED = False


def _db_path() -> str:
    return os.path.join(str(get_process_hermes_home()), "turn_mirror_outbox.db")


def _connect() -> sqlite3.Connection:
    path = _db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS outbox (
               id TEXT PRIMARY KEY,
               platform TEXT NOT NULL,
               chat_id TEXT NOT NULL,
               thread_id TEXT,
               message TEXT NOT NULL,
               media_json TEXT NOT NULL DEFAULT '[]',
               silent INTEGER NOT NULL DEFAULT 1,
               chunk_indicators INTEGER NOT NULL DEFAULT 1,
               created_at REAL NOT NULL,
               next_at REAL NOT NULL,
               updated_at REAL NOT NULL,
               attempts INTEGER NOT NULL DEFAULT 0,
               state TEXT NOT NULL DEFAULT 'pending',
               last_error TEXT NOT NULL DEFAULT ''
           )"""
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS outbox_chat_order "
        "ON outbox(platform, chat_id, state, next_at, created_at)"
    )
    conn.commit()
    try:
        os.chmod(path, 0o600)  # mirror rows carry chat text; keep the outbox private
    except OSError:
        logger.debug("mirror outbox chmod failed", exc_info=True)
    return conn


def enqueue(plan, key: str) -> None:
    """Persist one mirror (idempotent by *key*) and make sure its chat worker is running."""
    now = time.time()
    with _DB_LOCK, contextlib.closing(_connect()) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO outbox "
            "(id, platform, chat_id, thread_id, message, media_json, silent, chunk_indicators, "
            " created_at, next_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                key, plan.platform, plan.chat_id, plan.thread_id, plan.message,
                json.dumps(list(plan.media_files or ()), ensure_ascii=False),
                int(bool(plan.silent)), int(bool(plan.chunk_indicators)),
                now, now, now,
            ),
        )
        conn.commit()
    _ensure_worker(plan.platform, plan.chat_id)


def resume_pending() -> None:
    """Start a worker for chats that still hold pending rows (crash / previous run)."""
    global _RESUMED
    if _RESUMED:
        return
    _RESUMED = True
    now = time.time()
    try:
        with _DB_LOCK, contextlib.closing(_connect()) as conn:
            conn.execute(
                "UPDATE outbox SET state='pending', updated_at=? "
                "WHERE state='sending' AND updated_at < ?",
                (now, now - _STALE_SENDING_SECONDS),
            )
            conn.commit()
            rows = conn.execute(
                "SELECT DISTINCT platform, chat_id FROM outbox WHERE state='pending'"
            ).fetchall()
    except Exception:
        logger.debug("mirror outbox resume failed", exc_info=True)
        return
    for row in rows:
        _ensure_worker(str(row["platform"]), str(row["chat_id"]))


def _ensure_worker(platform: str, chat_id: str) -> None:
    key = (platform, chat_id)
    with _WORKERS_LOCK:
        if key in _WORKERS:
            return
        _WORKERS.add(key)
    try:
        from agent.memory_provider import spawn_context_thread

        spawn_context_thread(
            target=_drain, args=(platform, chat_id), name=f"turn-mirror-{platform}", daemon=True,
        ).start()
    except Exception:
        with _WORKERS_LOCK:
            _WORKERS.discard(key)
        logger.debug("mirror worker spawn failed", exc_info=True)


def _drain(platform: str, chat_id: str) -> None:
    try:
        while True:
            row = _claim(platform, chat_id)
            if row is None:
                nxt = _next_due(platform, chat_id)
                if nxt is None:
                    return
                time.sleep(min(max(nxt - time.time(), 0.2), 30.0))
                continue
            ok, error, wait = _send(row)
            _finish(row, ok, error, wait)
    except Exception:
        logger.warning("mirror outbox worker failed (%s:%s)", platform, chat_id, exc_info=True)
    finally:
        with _WORKERS_LOCK:
            _WORKERS.discard((platform, chat_id))
        # A row may have arrived between the empty read and the worker exiting.
        try:
            if _next_due(platform, chat_id) is not None:
                _ensure_worker(platform, chat_id)
        except Exception:
            logger.debug("mirror outbox re-check failed", exc_info=True)


def _claim(platform: str, chat_id: str) -> Optional[sqlite3.Row]:
    now = time.time()
    with _DB_LOCK, contextlib.closing(_connect()) as conn:
        conn.execute(
            "UPDATE outbox SET state='pending', updated_at=? "
            "WHERE platform=? AND chat_id=? AND state='sending' AND updated_at < ?",
            (now, platform, chat_id, now - _STALE_SENDING_SECONDS),
        )
        row = conn.execute(
            "SELECT * FROM outbox WHERE platform=? AND chat_id=? AND state='pending' AND next_at<=? "
            "ORDER BY created_at, id LIMIT 1",
            (platform, chat_id, now),
        ).fetchone()
        if row is not None:
            claimed = conn.execute(
                "UPDATE outbox SET state='sending', updated_at=? WHERE id=? AND state='pending'",
                (now, row["id"]),
            )
            if claimed.rowcount == 0:  # another process claimed it first
                row = None
        conn.commit()
    return row


def _next_due(platform: str, chat_id: str) -> Optional[float]:
    with _DB_LOCK, contextlib.closing(_connect()) as conn:
        row = conn.execute(
            "SELECT MIN(next_at) AS due FROM outbox "
            "WHERE platform=? AND chat_id=? AND state='pending'",
            (platform, chat_id),
        ).fetchone()
    return None if row is None or row["due"] is None else float(row["due"])


def _finish(row: sqlite3.Row, ok: bool, error: str, wait: Optional[float]) -> None:
    now = time.time()
    with _DB_LOCK, contextlib.closing(_connect()) as conn:
        if ok:
            conn.execute("DELETE FROM outbox WHERE id=?", (row["id"],))
        else:
            attempts = int(row["attempts"]) + 1
            if attempts >= MAX_ATTEMPTS:
                conn.execute(
                    "UPDATE outbox SET state='failed', attempts=?, updated_at=?, last_error=? WHERE id=?",
                    (attempts, now, error[:1000], row["id"]),
                )
                logger.warning("mirror outbox gave up (%s:%s) after %d attempts: %s",
                               row["platform"], row["chat_id"], attempts, error[:300])
            else:
                delay = wait if wait is not None else _BACKOFF_SECONDS[min(attempts - 1, len(_BACKOFF_SECONDS) - 1)]
                conn.execute(
                    "UPDATE outbox SET state='pending', attempts=?, next_at=?, updated_at=?, last_error=? "
                    "WHERE id=?",
                    (attempts, now + delay, now, error[:1000], row["id"]),
                )
        conn.execute("DELETE FROM outbox WHERE state='failed' AND updated_at < ?", (now - 7 * 86400,))
        conn.commit()


def _send(row: sqlite3.Row) -> tuple[bool, str, Optional[float]]:
    try:
        from gateway.config import PlatformConfig
        from gateway.outbound.senders import _registry_standalone_send

        media = [(str(p), bool(voice)) for p, voice in json.loads(row["media_json"] or "[]")]
        result = asyncio.run(_registry_standalone_send(
            row["platform"], PlatformConfig(enabled=True), row["chat_id"], row["message"],
            thread_id=row["thread_id"], silent=bool(row["silent"]),
            chunk_indicators=bool(row["chunk_indicators"]), media_files=media or None,
        ))
    except Exception as exc:
        logger.debug("mirror send raised", exc_info=True)
        return False, f"{type(exc).__name__}: {exc}", None
    if isinstance(result, dict) and (result.get("error") or result.get("success") is False):
        error = str(result.get("error") or "send failed")
        return False, error, _flood_wait(error)
    return True, "", None


def _flood_wait(error: str) -> Optional[float]:
    match = _FLOOD_RE.search(error or "")
    if not match:
        return None
    try:
        return min(float(match.group(1) or match.group(2)), 900.0)
    except (TypeError, ValueError):
        return None
