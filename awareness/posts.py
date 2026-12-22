"""Messages for main Hermes's chat that its owner could not take yet, one durable row each.

A tick, the digest and the gateway's drain (``gateway.session_cron``) all post through ``flush``. Each
caller first CLAIMS the waiting rows in one immediate transaction (a lease in ``claimed_until``), so two
of them never post the same row, and a row one caller adds is never overwritten by another's list.
A posted row is deleted at once; the rest of a refused batch is released, in order, for the next caller. A
caller that dies mid-post leaves its claim to expire (``LEASE_SECONDS``), so the row is retried.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Optional

from awareness import queue
from hermes_time import now as hermes_now

logger = logging.getLogger(__name__)

__all__ = ["LEASE_SECONDS", "Post", "enqueue", "enqueue_in", "flush", "waiting_count"]

LEASE_SECONDS = 300.0


@dataclass(frozen=True)
class Post:
    """One message: its text, the Inbox row's headline and source line."""

    text: str
    headline: str = ""
    source: str = ""


def _adopt_legacy(conn) -> None:
    """The JSON list an earlier build kept under ``pending_posts`` becomes rows, once."""
    row = conn.execute("SELECT value FROM awareness_state WHERE key = ?", (queue.STATE_PENDING_POSTS,)).fetchone()
    if row is None:
        return
    try:
        legacy = [Post(**item) for item in json.loads(row[0])]
    except (TypeError, ValueError):
        logger.warning("awareness: unreadable pending posts dropped")
        legacy = []
    _insert(conn, legacy)
    conn.execute("DELETE FROM awareness_state WHERE key = ?", (queue.STATE_PENDING_POSTS,))


def _insert(conn, posts: Sequence[Post]) -> None:
    at = hermes_now().isoformat()
    conn.executemany(
        "INSERT INTO awareness_posts (post_id, text, headline, source, created_at) VALUES (?, ?, ?, ?, ?)",
        [(uuid.uuid4().hex, post.text, post.headline, post.source, at) for post in posts if post.text])


def enqueue(posts: Sequence[Post]) -> None:
    """Keep ``posts`` durably, after everything already waiting."""
    with queue.transaction() as conn:
        enqueue_in(conn, posts)


def enqueue_in(conn, posts: Sequence[Post]) -> None:
    """``enqueue`` inside the caller's transaction (``queue.transaction()``), so the post is kept in the
    same commit that consumes what it is about."""
    _adopt_legacy(conn)
    _insert(conn, posts)


def waiting_count() -> int:
    with queue.transaction() as conn:
        _adopt_legacy(conn)
        return int(conn.execute("SELECT COUNT(*) FROM awareness_posts").fetchone()[0])


def _claim() -> list[tuple[str, Post]]:
    """Every row nobody holds, in order, now leased to this caller. A row another caller holds stops
    the batch at it: what comes after it must not overtake it."""
    clock = time.time()
    with queue.transaction() as conn:
        _adopt_legacy(conn)
        rows = conn.execute("SELECT post_id, text, headline, source, claimed_until FROM awareness_posts "
                            "ORDER BY seq").fetchall()
        free = []
        for post_id, text, headline, source, claimed_until in rows:
            if claimed_until > clock:
                break
            free.append((post_id, Post(text, headline, source)))
        conn.executemany("UPDATE awareness_posts SET claimed_until = ? WHERE post_id = ?",
                         [(clock + LEASE_SECONDS, post_id) for post_id, _ in free])
    return free


def _settle(posted: Sequence[str], released: Sequence[str]) -> None:
    with queue.transaction() as conn:
        conn.executemany("DELETE FROM awareness_posts WHERE post_id = ?", [(i,) for i in posted])
        conn.executemany("UPDATE awareness_posts SET claimed_until = 0 WHERE post_id = ?", [(i,) for i in released])


def flush(post: Callable[[Post, str], Optional[str]], posts: Sequence[Post] = ()) -> int:
    """Add ``posts``, then post what this caller claims, in order, through ``post(item, post_id)``
    (None = admitted, else the refusal), stopping at the first refusal. Returns how many still wait.
    ``post_id`` is the row's own id, stable across retries: the delivery admits it under that identity,
    so a retry of a post whose admission landed but was not confirmed replays it, never doubles it.

    A refusal marked ``deferred`` (``gateway.session_cron.Deferred``: the post is held on a chat that no
    longer takes deliveries while an earlier attempt's outcome there is still unknown) keeps that row
    waiting without holding back the rows after it, which go to the chat as it is now (that row may
    then land after them, once its outcome is known)."""
    if posts:
        enqueue(posts)
    claimed = _claim()
    for index, (post_id, item) in enumerate(claimed):
        error = post(item, post_id)
        if error is not None and getattr(error, "deferred", False):
            logger.info("awareness: a message waits for its earlier attempt's outcome: %s", error)
            _settle([], [post_id])
            continue
        if error is not None:
            logger.info("awareness: %d message(s) wait for the chat: %s", len(claimed) - index, error)
            _settle([], [i for i, _ in claimed[index:]])
            break
        _settle([post_id], [])  # one at a time: a crash after this post never re-posts it
    return waiting_count()
