"""Durable webhook delivery receipts: one row per authenticated delivery, kept across restarts.

The receipt log answers two questions the in-process idempotency cache could not:

* **Was this delivery already accepted?** ``deliver_only``, ``cron_job`` and coalesced routes act
  before (or without) the session admission ledger, so their only replay guard used to be a 1-hour
  in-memory set. A claim row here (``claim = 1``, unique per profile/route/delivery id) survives a
  gateway restart, so a provider retry after a restart is answered as a duplicate instead of
  re-running the job or re-sending the message. A failed delivery releases its claim, so the
  provider's retry is processed.
* **Has it actually started?** A claim is ``pending`` until its work is durably admitted or handed
  off, then ``handoff`` while an effect that must not run twice (a send, a cron fire, a coalesced
  batch's admission) may be under way, and only then its final outcome. A repeat of a delivery
  this process is still working on is told to retry (``in_progress``), never answered as done. A
  ``pending`` claim nothing holds any more (the request was cancelled, the buffer was lost with
  the process) is taken over by the retry; an abandoned ``handoff`` is ``quarantined`` instead,
  because its effect may have happened. Liveness is tracked per claim row id, so a stale holder
  can never settle or release a newer generation of the same delivery.
* **Did it fail, or was it only dropped?** A claim given back because its effect failed (a
  refused send, a batch that was not admitted) counts toward ``max_delivery_attempts``. One given
  back because its work was dropped before any effect was invoked (the request was cancelled
  mid-handoff, the store could not mark the handoff) is ``abandon``ed: no attempt was made, so the
  retry still runs even under a cap of one.
* **What happened to it?** Every authenticated delivery (accepted, duplicate, ignored by the route's
  ``events``/``filters``/``script``, or failed) gets a row with the reason and a link to what it
  started (cron job, delivery target). Payload bodies are never stored. ``hermes webhook history``
  reads this file.

The database lives beside ``webhook_subscriptions.json`` in the gateway's home. Rows older than
``platforms.webhook.extra.receipt_retention_days`` (default 7) are pruned, and the history rows are
capped at ``MAX_HISTORY_ROWS`` so an authenticated flood cannot grow the file without bound.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextvars import ContextVar
import sqlite3
import threading
import time
import weakref
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

RECEIPTS_FILENAME = "webhook_receipts.db"
DEFAULT_RETENTION_DAYS = 7.0
MAX_HISTORY_ROWS = 10_000
_PRUNE_INTERVAL_SECONDS = 600.0

ACCEPTED, DUPLICATE, IGNORED, FAILED = "accepted", "duplicate", "ignored", "failed"
# A ``cron_job`` delivery whose job is paused or disabled: refused retryably like a failure (the
# claim is given back), but filed as blocked so history never reads it as a run that failed.
BLOCKED = "blocked"
# A claim taken but not yet admitted or handed off: if its holder goes away, a retry may run it.
PENDING = "pending"
# A claim whose effect or admission may have started: if its holder goes away it is quarantined.
HANDOFF = "handoff"
# The public status of a repeat whose first copy is still in flight in this process: retry later.
IN_PROGRESS = "in_progress"
# A replay of a delivery whose ``cron_job`` run a previous gateway started and never finished: the job may
# or may not have run, so it is not fired again and its claim stays held.
QUARANTINED = "quarantined"
# ``reason`` of a claimed ``cron_job`` delivery while its run is in flight, then what the run did.
RUN_PENDING = "cron run started"
RUN_COMPLETED = "cron run completed"
RUN_FAILED = "cron run failed"
_QUARANTINE_REASON = "quarantined: the gateway stopped before the cron run finished; run the job by hand if needed"
_HANDOFF_QUARANTINE_REASON = ("quarantined: the gateway stopped while this delivery was being handed off; "
                              "it may have taken effect, so it is not repeated")
_ABANDONED_REASON = "abandoned before it was admitted; a retry is processed"
# ``ref`` of a terminal answer to an exhausted delivery: not an attempt, so it never counts as one.
GAVE_UP_REF = "gave_up"


@dataclass(frozen=True)
class Exhausted:
    """``claim``'s answer for a delivery that already failed ``max_attempts`` times: no claim was taken."""

    attempts: int

@dataclass
class DeliveryReceipt:
    """What one authenticated delivery did, filled in by the handlers as they decide and filed once
    its HTTP answer is built. ``reason`` is local history only, never part of the answer."""

    route: str
    profile: Optional[str]
    delivery_id: str
    event_type: str = ""
    # The profile ``profile_routes`` admits this delivery's run to (a bare route re-homed there), when
    # known. History follows it; claim, dedupe and retry counts stay keyed on ``profile`` (the URL label).
    owner: Optional[str] = None
    claim_row: Optional[int] = None  # the durable claim this delivery holds, settled by its answer
    reason: str = ""
    ref: str = ""  # what it started: ``cron_job:<ref>``, ``deliver:<target>``, ``admission:<id>``
    outcome_unknown: bool = False  # a send that may have landed: keep the claim even on a failure
    # The claim was handed to the coalescing buffer: the batch's admission settles it, not this answer.
    buffered: bool = False
    # The effect was invoked after a durable handoff: from here a cut-short request is ambiguous.
    effect_started: bool = False
    # The claim was given back uncounted (``abandon``) before any effect: filing the answer must not
    # settle it as a failed attempt too, even when that give-back is still waiting to land.
    abandoned: bool = False
    # The target cron job is paused/disabled: a refusal is filed as ``blocked``, not ``failed``.
    blocked: bool = False
    # Set once the answer is filed: a cron run that finishes first waits for it, so filing the 202
    # never overwrites the run's result on the claim row.
    filed: Optional[asyncio.Event] = None

    @property
    def identity(self):
        from gateway.platforms.webhook import _WebhookDeliveryIdentity
        return _WebhookDeliveryIdentity.from_parts(self.profile, self.route, self.delivery_id)


# The receipt of the delivery being handled, so the route handlers deep in the call chain can add what
# they started or why it failed. Unset outside a POST or an admission task: ``current()`` is a throwaway.
CURRENT: ContextVar[Optional[DeliveryReceipt]] = ContextVar("webhook_receipt", default=None)


def current() -> DeliveryReceipt:
    receipt = CURRENT.get()
    return receipt if receipt is not None else DeliveryReceipt("", None, "")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profile TEXT NOT NULL,
    route TEXT NOT NULL,
    delivery_id TEXT NOT NULL,
    event_type TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    ref TEXT NOT NULL DEFAULT '',
    received_at REAL NOT NULL,
    claim INTEGER NOT NULL DEFAULT 0,
    owner TEXT,
    execution_id TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS receipts_claim ON receipts(profile, route, delivery_id) WHERE claim = 1;
CREATE INDEX IF NOT EXISTS receipts_received ON receipts(received_at);
CREATE TABLE IF NOT EXISTS failed_attempts (
    profile TEXT NOT NULL,
    route TEXT NOT NULL,
    delivery_id TEXT NOT NULL,
    failed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS failed_attempts_delivery ON failed_attempts(profile, route, delivery_id, failed_at);
"""


def receipts_path(home: Path) -> Path:
    return Path(home) / RECEIPTS_FILENAME


@dataclass(eq=False)
class _ProcessHolds:
    """What THIS process holds on one receipts database, shared by every store opened on it.

    An adapter generation that replaces another (reconnect, profile reload) opens its own store on the
    same file while the old generation's requests and cron runs finish. Holds are facts about the
    process, not one store object: kept per store, the new generation read the old one's live claims
    as abandoned and quarantined them under it. A new process starts with none, so a crash's leftovers
    are still recovered; another database's holds are never consulted (row ids are per file)."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    # Claim rows (``pending`` / ``handoff``) a request, buffer or batch of this process still works on.
    # A row in one of those states that is not in here has no holder left.
    live: set[int] = field(default_factory=set)
    # Claim rows whose cron run this process started and has not finished. A row still marked
    # ``RUN_PENDING`` that is not in here was left by a gateway that stopped mid-run.
    running: set[int] = field(default_factory=set)
    # Claims a failed write could not give back, by claim row id. Kept until a later write lands
    # them: a claim that stays held answers the provider's retry as a duplicate although nothing ran.
    # The identity is set for a failed attempt (counted when it lands) and None for an abandonment.
    unreleased: dict[int, tuple[Any, str]] = field(default_factory=dict)
    # History (``claim = 0``) rows, counted once and then kept in step with every write, so the cap
    # holds after each write without a table scan per delivery. None = recount on the next write.
    history_rows: Optional[int] = None
    next_prune_at: float = 0.0


# Kept while any store on that database is alive; work still in flight references its adapter's store.
_PROCESS_HOLDS: weakref.WeakValueDictionary[str, _ProcessHolds] = weakref.WeakValueDictionary()
_PROCESS_HOLDS_LOCK = threading.Lock()


def _holds_for(path: Path) -> _ProcessHolds:
    key = str(Path(path).resolve())
    with _PROCESS_HOLDS_LOCK:
        holds = _PROCESS_HOLDS.get(key)
        if holds is None:
            holds = _PROCESS_HOLDS[key] = _ProcessHolds()
        return holds


class WebhookReceipts:
    """Synchronous SQLite store; the adapter calls it on a worker thread so commits never block the loop.
    Stores opened on the same file in one process share its holds (``_ProcessHolds``)."""

    def __init__(self, path: Path, retention_days: float = DEFAULT_RETENTION_DAYS):
        self.path = Path(path)
        self.retention_seconds = max(float(retention_days), 0.0) * 86400.0
        self._conn: Optional[sqlite3.Connection] = None
        self._holds = _holds_for(self.path)
        # One connection per store, opened on first use and shared by the worker threads that call in:
        # closing the last connection to a WAL database checkpoints and fsyncs, which per delivery cost
        # ~30 ms. The lock is the database's, so a claim and its hold land together for every store.
        self._lock = self._holds.lock
        self._unreleased = self._holds.unreleased
        self._live = self._holds.live
        self._running = self._holds.running

    def close(self) -> None:
        """Release the cached connection (adapter teardown); a later call reopens it."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    @contextmanager
    def _connect(self):
        with self._lock:
            if self._conn is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self.path), timeout=5.0, check_same_thread=False)
                # WAL + synchronous=NORMAL: a commit survives a process crash or restart (the case dedupe
                # is for) without an fsync per delivery; only an OS crash can lose the newest commits.
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA)
                for column in ("owner", "execution_id"):  # a store an earlier build created
                    if not _has_column(conn, column):
                        conn.execute(f"ALTER TABLE receipts ADD COLUMN {column} TEXT")
                self._conn = conn
            yield self._conn

    def claim(self, identity, event_type: str, now: float, max_attempts: int = 0,
              owner: Optional[str] = None) -> int | Exhausted | None:
        """Durably claim *identity* as ``pending``; the new row id, or None when a claim already holds
        it. A ``pending`` claim no holder in this process owns (a cancelled request, a buffer lost with
        the previous process) is closed and claimed afresh under a new row id."""
        with self._connect() as conn:
            with conn:
                self._prune(conn, now)
                self._drain_unreleased(conn)
                expired = conn.execute(
                    "UPDATE receipts SET claim = 0 WHERE profile = ? AND route = ? AND delivery_id = ? AND claim = 1"
                    " AND received_at < ?",
                    (identity.profile, identity.route, identity.delivery_id, now - self.retention_seconds)).rowcount
                self._note_history(conn, expired)
                held = conn.execute(
                    "SELECT id, outcome FROM receipts WHERE profile = ? AND route = ? AND delivery_id = ? AND claim = 1",
                    (identity.profile, identity.route, identity.delivery_id)).fetchone()
                if held is not None:
                    if held[1] != PENDING or held[0] in self._live:
                        return None
                    conn.execute("UPDATE receipts SET outcome = ?, reason = ?, claim = 0 WHERE id = ? AND claim = 1",
                                 (FAILED, _ABANDONED_REASON, held[0]))
                    self._note_history(conn, 1)
                if max_attempts > 0 and (attempts := self._count_failures(conn, identity, now)) >= max_attempts:
                    return Exhausted(attempts)
                try:
                    cursor = conn.execute(
                        "INSERT INTO receipts (profile, route, delivery_id, event_type, outcome, received_at, claim, owner)"
                        " VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                        (identity.profile, identity.route, identity.delivery_id, event_type, PENDING, now, owner))
                except sqlite3.IntegrityError:
                    return None
            # Committed, and still under the store lock: no replay can see this row without its holder.
            row_id = int(cursor.lastrowid)
            self._live.add(row_id)
            return row_id

    def replay(self, identity) -> Optional[dict[str, Any]]:
        """The live claim a duplicate delivery hit, as answered to the sender (no ``reason`` text).
        ``outcome`` is ``in_progress`` while the first copy is still being worked on (or its claim is
        ``pending`` and free to retake), so the sender retries instead of taking it as done. A
        ``handoff`` no holder owns, and a ``cron_job`` run another process started and never finished,
        are ambiguous: marked ``quarantined`` (claim kept, so never fired again automatically)."""
        with self._connect() as conn, conn:
            row = conn.execute(
                "SELECT id, outcome, reason, ref, received_at FROM receipts WHERE profile = ? AND route = ?"
                " AND delivery_id = ? AND claim = 1", (identity.profile, identity.route, identity.delivery_id),
            ).fetchone()
            if row is None:
                return None
            row_id, outcome, reason, ref, received_at = row
            if outcome == PENDING or (outcome == HANDOFF and row_id in self._live):
                return {"outcome": IN_PROGRESS, "ref": ref, "received_at": received_at}
            if outcome == HANDOFF:
                outcome, reason = QUARANTINED, _HANDOFF_QUARANTINE_REASON
            elif reason == RUN_PENDING and row_id not in self._running:
                outcome, reason = QUARANTINED, _QUARANTINE_REASON
            if outcome == QUARANTINED and row[1] != QUARANTINED:
                conn.execute("UPDATE receipts SET outcome = ?, reason = ? WHERE id = ?", (outcome, reason, row_id))
        run = {RUN_PENDING: "running", RUN_COMPLETED: "completed", _QUARANTINE_REASON: QUARANTINED}.get(
            reason, "failed" if reason.startswith(RUN_FAILED) else None)
        public = {"outcome": outcome, "ref": ref, "received_at": received_at}
        return {**public, "run": run} if run else public

    def handoff(self, row_ids, reason: str = "") -> bool:
        """Durably mark held ``pending`` claims as handed off, right before the effect that must not run
        twice. All or nothing: False (nothing changed) when any of them is no longer this generation's
        pending claim, and the caller must not start the effect."""
        rows = [int(r) for r in row_ids]
        if not rows:
            return True
        with self._connect() as conn:
            if not self._live.issuperset(rows):
                return False
            with conn:
                marks = ", ".join("?" * len(rows))
                changed = conn.execute(
                    f"UPDATE receipts SET outcome = ?, reason = ? WHERE id IN ({marks}) AND claim = 1 AND outcome = ?",
                    (HANDOFF, reason, *rows, PENDING)).rowcount
                if changed != len(rows):
                    conn.rollback()
                    return False
            return True

    def note(self, row_id: int, reason: str) -> None:
        """History text for a claim that stays ``pending`` (a buffered coalesced delivery)."""
        with self._connect() as conn, conn:
            conn.execute("UPDATE receipts SET reason = ? WHERE id = ? AND claim = 1 AND outcome = ?",
                         (reason, row_id, PENDING))

    def let_go(self, row_ids) -> None:
        """Drop this process's hold on claims whose holder is gone (settled, failed to file, or cut short
        after its effect may have started). No write: a ``pending`` one is retaken by the next retry, a
        ``handoff`` one is quarantined."""
        self._live.difference_update(int(r) for r in row_ids)

    def abandon(self, row_id: int, reason: str) -> None:
        """Give back the claim row *row_id* whose work was dropped before any effect was invoked (a
        request or batch cancelled mid-handoff, a handoff the store could not mark). Not an attempt: no
        failure is counted, so a cap of one still lets the retry run. Only that generation, and only
        while it is still ``pending``/``handoff`` (a settled row is never rewritten). The hold is kept
        until the write lands, so a repeat arriving meanwhile is told to retry, never quarantined."""
        try:
            with self._connect() as conn, conn:
                self._abandon(conn, row_id, reason)
        except sqlite3.Error:
            self._remember_unreleased(row_id, None, reason)
            raise
        finally:
            self._live.discard(row_id)

    def _abandon(self, conn: sqlite3.Connection, row_id: int, reason: str) -> None:
        dropped = conn.execute(
            "UPDATE receipts SET outcome = ?, reason = ?, claim = 0 WHERE id = ? AND claim = 1 AND outcome IN (?, ?)",
            (FAILED, reason, row_id, PENDING, HANDOFF)).rowcount
        self._note_history(conn, dropped)

    def recover_abandoned(self) -> int:
        """Close claims an earlier process left mid-flight (a gateway start): a ``pending`` one never
        reached admission or an effect, so its claim is given back and a resend is processed; a
        ``handoff`` one may have taken effect, so it is quarantined. Rows this store holds are kept."""
        with self._connect() as conn, conn:
            live = tuple(self._live) or (-1,)
            marks = ", ".join("?" * len(live))
            released = conn.execute(
                f"UPDATE receipts SET outcome = ?, reason = ?, claim = 0 WHERE claim = 1 AND outcome = ?"
                f" AND id NOT IN ({marks})", (FAILED, _ABANDONED_REASON, PENDING, *live)).rowcount
            conn.execute(
                f"UPDATE receipts SET outcome = ?, reason = ? WHERE claim = 1 AND outcome = ? AND id NOT IN ({marks})",
                (QUARANTINED, _HANDOFF_QUARANTINE_REASON, HANDOFF, *live))
        return released

    def start_run(self, row_id: int, ref: str) -> bool:
        """Durably mark a claimed delivery's cron run as started, naming what it fires, BEFORE anything
        may fire it. True only once the claim row reads ``RUN_PENDING`` with *ref*: from then on a
        restart quarantines it instead of firing it again. False or ``sqlite3.Error`` means nothing was
        marked, so the caller must not fire and answers retryably."""
        self._running.add(row_id)
        marked = False
        try:
            with self._connect() as conn, conn:
                marked = conn.execute("UPDATE receipts SET reason = ?, ref = ? WHERE id = ? AND claim = 1",
                                      (RUN_PENDING, ref, row_id)).rowcount == 1
        finally:
            if not marked:
                self._running.discard(row_id)
        return marked

    def bind_execution(self, row_id: int, execution_id: str) -> None:
        """Name the cron execution-ledger attempt this claimed delivery's run is, before it runs, so
        the receipt leads to that exact run (``hermes cron runs``, the dashboard's run history)."""
        with self._connect() as conn, conn:
            conn.execute("UPDATE receipts SET execution_id = ? WHERE id = ? AND claim = 1", (execution_id, row_id))

    def abandon_run(self, row_id: int) -> None:
        """The marked run was refused or cut short before it fired; a refusal's answer gives the claim
        back, an accepted one keeps it and reads as an unfinished run (quarantined)."""
        self._running.discard(row_id)

    def finish_run(self, row_id: int, error: Optional[str]) -> None:
        """Record what a claimed delivery's cron run did; an unrecorded run reads as an ambiguous handoff
        after a restart (quarantined), never as one to fire again."""
        reason = RUN_COMPLETED if error is None else f"{RUN_FAILED}: {error}"
        try:
            with self._connect() as conn, conn:
                if not conn.execute("UPDATE receipts SET reason = ? WHERE id = ? AND claim = 1 AND reason = ?",
                                    (reason, row_id, RUN_PENDING)).rowcount:
                    logger.warning("[webhook] Cron run of receipt %s finished but its run-started mark is gone",
                                   row_id)
        finally:
            self._running.discard(row_id)

    def failed_attempts(self, identity, now: float) -> int:
        """How many times this delivery was tried and failed inside the retention window. One row per
        failure in its own table, so each failure expires on its own and the history cap never lowers it."""
        with self._connect() as conn:
            return self._count_failures(conn, identity, now)

    def _count_failures(self, conn: sqlite3.Connection, identity, now: float) -> int:
        row = conn.execute(
            "SELECT COUNT(*) FROM failed_attempts WHERE profile = ? AND route = ? AND delivery_id = ?"
            " AND failed_at >= ?",
            (identity.profile, identity.route, identity.delivery_id, now - self.retention_seconds),
        ).fetchone()
        return int(row[0])

    @staticmethod
    def _count_failure(conn: sqlite3.Connection, profile: str, route: str, delivery_id: str, now: float) -> None:
        conn.execute("INSERT INTO failed_attempts (profile, route, delivery_id, failed_at) VALUES (?, ?, ?, ?)",
                     (profile, route, delivery_id, now))

    def is_claimed(self, identity) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM receipts WHERE profile = ? AND route = ? AND delivery_id = ? AND claim = 1"
                " AND received_at >= ?",
                (identity.profile, identity.route, identity.delivery_id, time.time() - self.retention_seconds),
            ).fetchone()
        return row is not None

    def settle(self, row_id: int, identity, outcome: str, reason: str, ref: str, *, keep_claim: bool) -> None:
        """Final outcome for a claimed row. A confirmed failure passes ``keep_claim=False`` so the provider's
        retry is processed; an unknown outcome (the send may have happened) keeps it. Only a row still
        holding its claim settles: a release that landed first (a coalesced batch refused before its
        request was filed) is never undone. A release that cannot be written is retried on the next claim."""
        try:
            with self._connect() as conn, conn:
                settled = conn.execute(
                    "UPDATE receipts SET outcome = ?, reason = ?, ref = ?, claim = ? WHERE id = ? AND claim = 1",
                    (outcome, reason, ref, int(keep_claim), row_id)).rowcount
                if settled and outcome in (FAILED, BLOCKED):
                    self._count_failure(conn, identity.profile, identity.route, identity.delivery_id, time.time())
                if settled and not keep_claim:
                    self._note_history(conn, 1)
        except sqlite3.Error:
            if not keep_claim:
                self._remember_unreleased(row_id, identity, reason)
            raise
        finally:
            self._live.discard(row_id)

    def accept_batch(self, row_ids, ref: str, reason: str = "coalesced") -> None:
        """Settle a coalesced batch's claims once its admission committed."""
        rows = [int(r) for r in row_ids]
        try:
            with self._connect() as conn, conn:
                conn.executemany("UPDATE receipts SET outcome = ?, reason = ?, ref = ? WHERE id = ? AND claim = 1",
                                 [(ACCEPTED, reason, ref, row) for row in rows])
        finally:
            self._live.difference_update(rows)

    def release(self, row_id: int, identity, reason: str) -> None:
        """Give back the claim row *row_id* whose effect failed without taking hold (a coalesced batch
        whose admission was refused), counting it as a failed attempt. A newer generation of the same
        delivery is never touched. Work dropped before any effect was invoked is ``abandon``ed instead."""
        try:
            with self._connect() as conn, conn:
                self._release(conn, row_id, identity, reason)
        except sqlite3.Error:
            self._remember_unreleased(row_id, identity, reason)
            raise
        finally:
            self._live.discard(row_id)

    def _release(self, conn: sqlite3.Connection, row_id: int, identity, reason: str) -> None:
        released = conn.execute(
            "UPDATE receipts SET outcome = ?, reason = ?, claim = 0 WHERE id = ? AND claim = 1",
            (FAILED, reason, row_id)).rowcount
        if released:
            self._count_failure(conn, identity.profile, identity.route, identity.delivery_id, time.time())
            self._note_history(conn, released)

    def _remember_unreleased(self, row_id: int, identity: Any, reason: str) -> None:
        with self._lock:
            self._unreleased[row_id] = (identity, reason)

    def _drain_unreleased(self, conn: sqlite3.Connection) -> None:
        """Land releases an earlier failed write dropped (caller holds ``_lock`` via ``_connect``)."""
        for row_id, (identity, reason) in list(self._unreleased.items()):
            if identity is None:
                self._abandon(conn, row_id, reason)
            else:
                self._release(conn, row_id, identity, reason)
        self._unreleased.clear()

    def record(self, identity, event_type: str, outcome: str, reason: str, ref: str, now: float,
               owner: Optional[str] = None) -> None:
        with self._connect() as conn, conn:
            self._prune(conn, now)
            conn.execute(
                "INSERT INTO receipts (profile, route, delivery_id, event_type, outcome, reason, ref, received_at, owner)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (identity.profile, identity.route, identity.delivery_id, event_type, outcome, reason, ref, now, owner))
            if outcome == FAILED and ref != GAVE_UP_REF:  # the terminal answer itself is not an attempt
                self._count_failure(conn, identity.profile, identity.route, identity.delivery_id, now)
            self._note_history(conn, 1)

    def _note_history(self, conn: sqlite3.Connection, added: int) -> None:
        """Account for *added* new history rows and trim the oldest past ``MAX_HISTORY_ROWS``. Live claims
        are never trimmed, so trimming never re-opens a delivery to a replay."""
        holds = self._holds
        if holds.history_rows is None:
            holds.history_rows = conn.execute("SELECT COUNT(*) FROM receipts WHERE claim = 0").fetchone()[0]
        else:
            holds.history_rows += added
        if (excess := holds.history_rows - MAX_HISTORY_ROWS) > 0:
            conn.execute("DELETE FROM receipts WHERE id IN"
                         " (SELECT id FROM receipts WHERE claim = 0 ORDER BY id LIMIT ?)", (excess,))
            holds.history_rows = MAX_HISTORY_ROWS

    def _prune(self, conn: sqlite3.Connection, now: float) -> None:
        if now < self._holds.next_prune_at:
            return
        self._holds.next_prune_at = now + _PRUNE_INTERVAL_SECONDS
        conn.execute("DELETE FROM receipts WHERE received_at < ?", (now - self.retention_seconds,))
        conn.execute("DELETE FROM failed_attempts WHERE failed_at < ?", (now - self.retention_seconds,))
        self._holds.history_rows = None  # recounted (and capped) by the next write's ``_note_history``


def _has_column(conn: sqlite3.Connection, name: str) -> bool:
    return any(column[1] == name for column in conn.execute("PRAGMA table_info(receipts)"))


def read_history(path: Path, route: Optional[str] = None, limit: int = 20, *, delivery_id: Optional[str] = None,
                 outcome: Optional[str] = None, profiles: Optional[tuple[str, ...]] = None) -> list[dict[str, Any]]:
    """Newest-first receipts of one store; read-only, empty when nothing was recorded. ``profiles``
    keeps only rows owned by those profiles: the profile the run was admitted to, else the row's label."""
    if not Path(path).exists() or profiles == ():
        return []
    filters: list[tuple[str, tuple[str, ...]]] = [(f"{column} = ?", (value,)) for column, value in
               (("route", route), ("delivery_id", delivery_id), ("outcome", outcome)) if value]
    with closing(sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)) as conn:
        if profiles is not None:
            owner = "COALESCE(owner, profile)" if _has_column(conn, "owner") else "profile"  # read-only: no migration
            filters.append((f"{owner} IN ({', '.join('?' * len(profiles))})", tuple(profiles)))
        where = " WHERE " + " AND ".join(clause for clause, _ in filters) if filters else ""
        execution = "execution_id" if _has_column(conn, "execution_id") else "NULL AS execution_id"
        query = ("SELECT profile, route, delivery_id, event_type, outcome, reason, ref, received_at, "
                 + execution + " FROM receipts" + where + " ORDER BY id DESC LIMIT ?")
        params = tuple(value for _, values in filters for value in values) + (max(int(limit), 1),)
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(query, params)]


def read_profile_history(home: Path, route: Optional[str] = None, limit: int = 20,
                         **filters: Any) -> list[dict[str, Any]]:
    """Newest-first receipts of the profile whose home is *home*, never another profile's.

    A gateway files receipts in its own home, labelling a bare-route delivery ``default`` (its launch
    profile) and a ``/p/<name>/`` delivery ``<name>``. So a profile's deliveries are its own home's
    store (bare routes) plus, for a named profile, the rows labelled with its name in the host
    gateway's store at the Hermes root. ``profile`` in each row is the owning profile's name."""
    from hermes_constants import get_default_hermes_root, profile_name_for_home

    name = profile_name_for_home(home) or "default"
    root = get_default_hermes_root(home=home)
    rows = read_history(receipts_path(home), route, limit, profiles=(name, "default"), **filters)
    if Path(root).resolve() != Path(home).resolve():
        rows += read_history(receipts_path(root), route, limit, profiles=(name,), **filters)
    rows.sort(key=lambda row: row["received_at"], reverse=True)
    return [{**row, "profile": name, "run": run_status(home, row.get("execution_id"))}
            for row in rows[:max(int(limit), 1)]]


# The run fields a receipt lookup may show: state and timing only, never the prompt or transcript.
_RUN_FIELDS = ("id", "job_id", "status", "error", "delivery_outcome", "claimed_at", "started_at", "finished_at")


def run_status(home: Path, execution_id: Optional[str]) -> Optional[dict[str, Any]]:
    """The cron execution-ledger attempt *execution_id* in *home*'s own ledger, or None. Read-only
    (a lookup never creates a ledger); another profile's attempt is never found here, because each
    profile's ledger is its own file."""
    path = Path(home) / "cron" / "executions.db"
    if not execution_id or not path.exists():
        return None
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM executions WHERE id = ?", (str(execution_id),)).fetchone()
    except sqlite3.Error:
        logger.warning("[webhook] Could not read cron run %s", execution_id, exc_info=True)
        return None
    if row is None:
        return None
    return {key: row[key] for key in _RUN_FIELDS if key in row.keys()}


async def file_receipt(store: WebhookReceipts, receipt: DeliveryReceipt, response) -> bool:
    """File the answer given to one authenticated delivery: settle its claim row, else add a history row.
    True when the claim is given back — also when the write failed, since the store retries that
    release on its next claim. A buffered (coalesced) claim stays ``pending``: its batch settles it.
    History is best effort: a failed write is logged and never changes the answer already decided;
    a claim it could not settle is dropped from this process's hold so a retry is never stuck in flight."""
    outcome, reason = outcome_for_response(response.status, getattr(response, "text", None) or "")
    reason = receipt.reason or reason
    if receipt.blocked and outcome == FAILED:
        outcome = BLOCKED
    keep_claim = outcome not in (FAILED, BLOCKED) or receipt.outcome_unknown
    if receipt.claim_row is not None and receipt.abandoned:
        return True  # ``abandon`` gives this generation back (now or on the next claim); never counted
    try:
        if receipt.claim_row is not None and receipt.buffered:
            await asyncio.to_thread(store.note, receipt.claim_row, "coalesced: waiting for its batch to be admitted")
            return False
        if receipt.claim_row is not None:
            await asyncio.to_thread(store.settle, receipt.claim_row, receipt.identity, outcome, reason,
                                    receipt.ref, keep_claim=keep_claim)
            return not keep_claim
        await asyncio.to_thread(store.record, receipt.identity, receipt.event_type, outcome, reason,
                                receipt.ref, time.time(), receipt.owner)
    except sqlite3.Error:
        logger.warning("[webhook] Could not record receipt for delivery %s on route %s", receipt.delivery_id,
                       receipt.route, exc_info=True)
    return receipt.claim_row is not None and not receipt.buffered and not keep_claim


def outcome_for_response(status: int, body_text: str) -> tuple[str, str]:
    """``(outcome, reason)`` for the HTTP answer the adapter gave an authenticated delivery."""
    try:
        body = json.loads(body_text or "{}")
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    state = body.get("status")
    if state == FAILED and body.get("terminal"):
        return FAILED, f"gave up after {body.get('attempts')} failed attempts"
    if state == QUARANTINED:
        prior = body.get("receipt")
        cron = isinstance(prior, dict) and prior.get("run") == QUARANTINED
        return state, _QUARANTINE_REASON if cron else _HANDOFF_QUARANTINE_REASON
    if state == DUPLICATE:
        return state, ""
    if state == IN_PROGRESS:  # a repeat told to retry: not an attempt of its own
        return DUPLICATE, "the first copy is still in flight; the sender was asked to retry"
    if state == IGNORED:
        if body.get("reason"):
            return IGNORED, str(body["reason"])
        return IGNORED, f"event type '{body.get('event', '')}' is not in the route's events"
    if 200 <= status < 300:
        return ACCEPTED, state if state in {"coalesced", "delivered"} else ""
    return FAILED, str(body.get("error") or f"HTTP {status}")
