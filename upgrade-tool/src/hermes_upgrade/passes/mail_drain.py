"""Inspect pending Bot Chat files without starting the scheduler.

Canonical admission receipts at runtime/bot_live_delivery start in 0.22.1
(v0.22.1:gateway/session_bot.py:557 and tools/bot_live_delivery.py:315-327;
no admission receipt in the preceding v0.22.2 data format).
"""

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache, partial

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.engine.versions import index_of
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Binding, Member, NoticePredicate
from hermes_upgrade.passes.executions_open_memory import UNREADABLE, damaged_store
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.mail_drain_memory import (
    EXEC,
    QUEUE,
    ROOT,
    Record,
    paths,
    queue_row,
    read_record,
)
from hermes_upgrade.passes.other_store_boundary import original_refusal
from hermes_upgrade.routines import cron_mail_disposition, cron_mail_settle_suppression

VARIANTS = (*cron_mail_disposition.VARIANTS, *cron_mail_settle_suppression.VARIANTS)


# Copied from hermes-agent v1.0.2 cron/bot_chat_legacy.py:37-54; changes: check directory ordering first.
def members(ctx: StepContext) -> Iterator[Member]:
    early = ctx.target in ("0.21.4", "0.21.5")
    old_lane = early or ctx.target in ("0.21.6", "0.21.7", "0.22.0", "0.22.2")
    queued, damaged = [], []
    for key in paths(ctx.home):
        item = read_record(ctx.home, key, bom=not early)
        if item.damaged:
            damaged.append(key)
        elif item.data is not None and (old_lane or item.data.get("status") == "queued"):
            sequence = item.data.get("sequence") if old_lane else item.data.get("sequence", 0)
            if old_lane and "sequence" not in item.data:
                yield Member(ctx.home, ROOT)
                return
            if item.data.get("status") == "queued":
                queued.append((sequence, key))
            elif old_lane:
                queued.append((sequence, None))
    try:
        queued.sort(key=lambda pair: pair[0])
    except TypeError:
        yield Member(ctx.home, ROOT)
        return
    # Successful inspection is not permission to dispose of a queued file.
    yield from (Member(ctx.home, key) for key in damaged)


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[Record, None]]:
    record = (
        Record(None, True)
        if member.key == ROOT
        else read_record(member.home, member.key, bom=ctx.target not in ("0.21.4", "0.21.5"))
    )
    yield record, None


def _present(home: HomeView, key: str) -> bool:
    """Whether a store is there to ask; an original that cannot be looked at is unavailable evidence."""
    try:
        info = home.info(key)
    except (OSError, ValueError) as exc:
        if home.own_failure(exc, key):
            raise
        return False
    return info is not None and info.kind == "file"


def _queue(home: HomeView) -> sqlite3.Connection | None:
    """A reader of the deliveries queue, or ``None`` (no receipt) without a queue that can be read.

    As for the ledger, SQLite opens only the tool's private copy: any other failure is the tool's own.
    """
    if not _present(home, QUEUE):
        return None
    try:
        return home.store_reader(QUEUE, private=True)
    except UNREADABLE:
        return None
    except sqlite3.DatabaseError as exc:
        if not _unusable(exc, 0):
            raise
        return None


def _unusable(exc: sqlite3.DatabaseError, uncoded: int) -> bool:
    """Whether the queue's content fails the question: damage, or a schema without the columns."""
    return damaged_store(exc) or getattr(exc, "sqlite_errorcode", uncoded) & 0xFF == sqlite3.SQLITE_ERROR


def _status(db: sqlite3.Connection | None, eid: str):
    if db is None:
        return None
    try:
        return queue_row(db, eid)
    except sqlite3.DatabaseError as exc:
        # Python's own error for text that is not UTF-8 has no code: the content again.
        if not _unusable(exc, sqlite3.SQLITE_ERROR):
            raise
        return None


def claimed(ctx: StepContext) -> Iterator[str]:
    queue = cache(partial(_queue, ctx.home))  # one private copy, made for the first record that needs it
    for key in paths(ctx.home):
        record = read_record(ctx.home, key, bom=ctx.target not in ("0.21.4", "0.21.5")).data or {}
        job = record.get("job")
        eid = job.get("execution_id") if isinstance(job, dict) else None
        if record.get("status") == "claimed":
            row = _status(queue(), str(eid)) if eid else None
            if not row or row[0] != "delivered":
                yield key


def missing_outcome(ctx: StepContext) -> Iterator[str]:
    candidates = []
    for key in paths(ctx.home):
        record = read_record(ctx.home, key, bom=True).data or {}
        job = record.get("job")
        eid = job.get("execution_id") if isinstance(job, dict) else None
        status = record.get("status")
        # A JSON list or object status is valid in the envelope but is no terminal status.
        if eid and isinstance(status, str) and status in {"suppressed", "transferred", "settled"}:
            candidates.append((key, str(eid)))
    if not candidates or not _present(ctx.home, EXEC) or original_refusal(ctx.home, EXEC):
        return  # a refused ledger is executions-open's single report
    try:
        db = ctx.home.store_reader(EXEC, private=True)
        if not sqlitex.has_column(db, "executions", "delivery_outcome"):
            return
        active = {
            eid
            for _, eid in candidates
            if db.execute(
                "SELECT 1 FROM executions WHERE id=? AND delivery_outcome='queued'", (eid,)
            ).fetchone()
        }
    except UNREADABLE:
        # Original: a ledger that cannot be read, or that is damaged, is executions-open's single report;
        # for this read-only notice it is only unavailable evidence. Other failures stay fatal, one on
        # the tool's private copy included.
        return
    except sqlite3.DatabaseError as exc:
        if not damaged_store(exc):
            raise
        return
    settled = {"delivered", "suppressed", "failed", "unknown"}
    queue = _queue(ctx.home) if active else None
    for key, eid in candidates:
        receipt = _status(queue, eid)
        if eid in active and (not receipt or receipt[0] not in settled):
            yield key


def retired_local_fallback(ctx: StepContext) -> Iterator[str]:
    """Find legacy queued candidates; the files cannot establish live owner absence."""
    for key in paths(ctx.home):
        record = read_record(ctx.home, key, bom=True).data or {}
        if record.get("status") != "queued":
            continue
        if not all(
            isinstance(record.get(field), str) and record[field] for field in ("id", "home", "content")
        ):
            continue
        if not isinstance(record.get("profile"), str):
            continue
        if (
            "sequence" in record
            and isinstance(record.get("job"), dict)
            and not _has_admission(ctx, record["id"])
        ):
            yield key


def _has_admission(ctx: StepContext, delivery_id: str) -> bool:
    # v1.0.2:bots/live_delivery.py:131-138,341-354 uses the validated ID as the receipt filename.
    if not re.fullmatch(r"[0-9a-f]{32,64}", delivery_id):
        return False
    home = ctx.home
    key = f"runtime/bot_live_delivery/{delivery_id}.json"
    try:
        for path, kind in (("runtime", "dir"), ("runtime/bot_live_delivery", "dir"), (key, "file")):
            info = home.info(path, follow_symlinks=False)
            if info is None or info.kind != kind:
                return False
        receipt = read_record(home, key, bom=True).data or {}
    except OSError:
        return False
    # v1.0.2:gateway/session_bot.py:27-67,745,983-984. The canonical writer can omit `id`.
    status = receipt.get("status")
    if (
        receipt.get("delivery_id") != delivery_id
        or receipt.get("id", delivery_id) != delivery_id
        or receipt.get("profile_home") != home.location()
        or not all(
            isinstance(receipt.get(field), str) and receipt[field] for field in ("session_id", "principal_id")
        )
        or not isinstance(receipt.get("message"), str)
        or status not in ("canonical", "queued", "claimed", "settled", "failed", "cancelled", "ambiguous")
    ):
        return False
    if "admission_id" in receipt:
        admission = receipt["admission_id"]
        return isinstance(admission, str) and bool(admission)
    # v0.22.3:gateway/session_bot.py:746-758,831-843 adds a definitive never-admitted answer.
    return (
        status == "failed"
        and receipt.get("refused") is True
        and all(isinstance(receipt.get(field), str) for field in ("reply", "error", "reason"))
        and index_of(ctx.target) >= index_of("0.22.3")
    )


BINDING = Binding(open_work, members=members)
NOTICES = {
    "cron-claimed-delivery": NoticePredicate(entries=claimed),
    "cron-missing-outcome": NoticePredicate(entries=missing_outcome),
    "cron-retired-local-fallback": NoticePredicate(entries=retired_local_fallback),
}
