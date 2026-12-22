"""Messages for main Hermes's chat that its owner could not take yet, one durable row each.

A tick, the digest and the gateway's drain (``gateway.session_cron``) all post through ``flush``. Each
caller first CLAIMS the waiting rows in one immediate transaction (a lease in ``claimed_until``), so two
of them never post the same row, and a row one caller adds is never overwritten by another's list.
A posted row is deleted at once; the rest of a refused batch is released, in order, for the next caller. A
caller that dies mid-post leaves its claim to expire (``LEASE_SECONDS``), so the row is retried.

A post for a home channel is kept the same way (``home_output``), with the channel it was meant for:
it is handed to the scheduler as a run's output and stays until that send's outcome is known. Sent or
possibly sent, it is removed; provably not sent at all, a later run hands the same text to the same
chat again (no model turn is repeated): the next run at once, after that with a growing wait
(``retry_delay``), and at most ``HOME_BATCH`` posts per run. The chat's flush never takes these rows,
nor they its rows.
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

__all__ = ["LEASE_SECONDS", "Home", "Post", "enqueue", "enqueue_in", "flush", "home_output", "waiting_count"]

LEASE_SECONDS = 300.0


@dataclass(frozen=True)
class Post:
    """One message: its text, the Inbox row's headline and source line."""

    text: str
    headline: str = ""
    source: str = ""


@dataclass(frozen=True)
class Home:
    """A home channel as a post was meant for it: the job's ``deliver`` value then, and the exact chat
    it resolved to (``route``: platform, chat id and thread as JSON; '' when it resolved to none)."""

    deliver: str
    route: str = ""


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


def _insert(conn, posts: Sequence[Post], home: Optional[Home] = None) -> None:
    at = hermes_now().isoformat()
    deliver, route = (home.deliver, home.route) if home is not None else ("", "")
    conn.executemany(
        "INSERT INTO awareness_posts (post_id, text, headline, source, created_at, deliver, route) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(uuid.uuid4().hex, post.text, post.headline, post.source, at, deliver, route) for post in posts if post.text])


def enqueue(posts: Sequence[Post]) -> None:
    """Keep ``posts`` durably, after everything already waiting."""
    with queue.transaction() as conn:
        enqueue_in(conn, posts)


def enqueue_in(conn, posts: Sequence[Post], home: Optional[Home] = None) -> None:
    """``enqueue`` inside the caller's transaction (``queue.transaction()``), so the post is kept in the
    same commit that consumes what it is about: for main Hermes's chat, else (``home``) that channel."""
    _adopt_legacy(conn)
    _insert(conn, posts, home)


def waiting_count() -> int:
    """Posts waiting for main Hermes's chat (a home channel's are the scheduler's to send)."""
    with queue.transaction() as conn:
        _adopt_legacy(conn)
        return int(conn.execute("SELECT COUNT(*) FROM awareness_posts WHERE deliver = ''").fetchone()[0])


def _claim() -> list[tuple[str, Post]]:
    """Every row nobody holds, in order, now leased to this caller. A row another caller holds stops
    the batch at it: what comes after it must not overtake it."""
    clock = time.time()
    with queue.transaction() as conn:
        _adopt_legacy(conn)
        rows = conn.execute("SELECT post_id, text, headline, source, claimed_until FROM awareness_posts "
                            "WHERE deliver = '' ORDER BY seq").fetchall()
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


NOTHING_SENT = "last_delivery_nothing_sent_execution_id"  # cron.scheduler_delivery books it on a built-in job


def _attempt_outcome(attempt: str, job_id: str) -> str:
    """``free`` (never handed over, or provably not sent: hand it over again), ``pending`` (its run or
    the gateway's send of it has not finished) or ``done`` (sent, possibly sent, or nothing proves
    otherwise: never sent twice). A run that ended still holding its output (``cron.executions``
    ``hold_output``: cancelled, failed, stopped or suppressed before the scheduler started its
    delivery) or whose delivery confirmed nothing reached any target has ``output_unsent`` set.
    The job-level receipt remains a fallback for older runs."""
    if not attempt:
        return "free"
    from cron.executions import _TERMINAL_STATES, get_execution
    from cron.jobs import get_job

    run = get_execution(attempt)
    if run is not None and (run.get("status") not in _TERMINAL_STATES or run.get("delivery_outcome") == "queued"):
        return "pending"
    if run is not None and run.get("output_unsent") == 1:
        return "free"
    return "free" if (get_job(job_id) or {}).get(NOTHING_SENT) == attempt else "done"


HOME_BATCH = 5  # home posts one run hands over at most; the rest wait, in order, for later runs
RETRY_BASE_SECONDS = 600.0  # the wait before a post's second retry, doubled per further failure
RETRY_CAP_SECONDS = 6 * 3600.0


def retry_delay(failures: int) -> float:
    """Seconds a post whose send provably delivered nothing ``failures`` times in a row waits before it
    is handed over again: none after the first (the next run retries it), then 10 min doubling to 6 h."""
    if failures <= 1:
        return 0.0
    # Bound the exponent too: a permanently offline channel can accumulate arbitrarily many failures.
    doublings = min(failures - 2, int(RETRY_CAP_SECONDS / RETRY_BASE_SECONDS).bit_length())
    return min(RETRY_BASE_SECONDS * 2 ** doublings, RETRY_CAP_SECONDS)


@dataclass
class _HomeRow:
    post_id: str
    text: str
    home: Home
    attempt: str
    attempt_job: str
    failures: int
    retry_at: float

    @property
    def fresh(self) -> bool:
        return self.failures == 0


def _batch(rows: Sequence[_HomeRow]) -> list[_HomeRow]:
    """At most ``HOME_BATCH`` of ``rows`` (eligible, one channel, in order), oldest first, but never only
    posts already retried while a new one waits: then the newest slot goes to the oldest new post, so a
    run of retried posts cannot hold every new message back."""
    batch = list(rows[:HOME_BATCH])
    fresh = next((row for row in rows if row.fresh), None)
    if fresh is not None and batch and not any(row.fresh for row in batch):
        batch[-1] = fresh
    return batch


def _learn_outcomes(conn, rows: Sequence[_HomeRow], outcome: dict[str, str], clock: float) -> list[_HomeRow]:
    """Settle what the runs that last held ``rows`` taught, before this run defers or takes anything: a
    send that may have landed removes its post; one that provably delivered nothing frees it on the row
    itself (attempt cleared, failure counted, next retry time set), because the job's one record of that
    proof (``NOTHING_SENT``) moves on with its next failed send. Returns the rows still waiting, as now."""
    left = []
    for row in rows:
        if outcome[row.post_id] == "done":
            conn.execute("DELETE FROM awareness_posts WHERE post_id = ? AND attempt = ?", (row.post_id, row.attempt))
            continue
        if outcome[row.post_id] == "free" and row.attempt:
            failures = row.failures + 1
            retry_at = clock + retry_delay(failures)
            if not conn.execute("UPDATE awareness_posts SET attempt = '', attempt_job = '', failures = ?, retry_at = ? "
                                "WHERE post_id = ? AND attempt = ?",
                                (failures, retry_at, row.post_id, row.attempt)).rowcount:
                continue  # a concurrent run settled it first
            row = _HomeRow(row.post_id, row.text, row.home, "", "", failures, retry_at)
        left.append(row)
    return left


def home_output(job: Optional[dict], current: Optional[Home] = None) -> tuple[str, Optional[Home]]:
    """What this run hands the scheduler for a home channel, and that channel: the waiting home posts
    that are free (``_attempt_outcome``) and due (``retry_delay``), for one channel (``current`` first,
    else the oldest post's), at most ``HOME_BATCH`` of them (``_batch``), joined in order and now held by
    this run (``job``'s execution) until its send's outcome is known. Posts not taken keep waiting
    unchanged. Without an execution there is no outcome to learn: the posts are handed over and removed."""
    execution, job_id = str((job or {}).get("execution_id") or ""), str((job or {}).get("id") or "")
    with queue.transaction() as conn:
        rows = [_HomeRow(r[0], r[1], Home(r[2], r[3]), r[4], r[5], int(r[6] or 0), float(r[7] or 0))
                for r in conn.execute("SELECT post_id, text, deliver, route, attempt, attempt_job, failures, retry_at "
                                      "FROM awareness_posts WHERE deliver != '' ORDER BY seq").fetchall()]
    outcome = {row.post_id: _attempt_outcome(row.attempt, row.attempt_job) for row in rows}  # outside the write lock
    if execution and rows:
        # Booked before anything is held, so the run's end proves whether its delivery ever started.
        from cron.executions import hold_output

        hold_output(execution)
    clock = time.time()
    taken = []
    with queue.transaction() as conn:
        due = [row for row in _learn_outcomes(conn, rows, outcome, clock)
               if outcome[row.post_id] == "free" and row.retry_at <= clock]
        homes = [row.home for row in due]
        channel = current if current in homes else (homes[0] if homes else None)
        for row in _batch([row for row in due if row.home == channel]):
            if execution:  # compare-and-swap: a concurrent run that took it first keeps it
                held = conn.execute("UPDATE awareness_posts SET attempt = ?, attempt_job = ? WHERE post_id = ? "
                                    "AND attempt = ''", (execution, job_id, row.post_id)).rowcount
            else:
                held = conn.execute("DELETE FROM awareness_posts WHERE post_id = ? AND attempt = ''",
                                    (row.post_id,)).rowcount
            taken += [row.text] if held else []
    return "\n\n".join(taken), channel if taken else None
