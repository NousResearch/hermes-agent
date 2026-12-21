"""The Inbox's message index: one record per proactive message a profile posted into a chat.

A cron run is an Inbox item of its own (its session, ``cron.inbox``). A message Hermes posts into an
ongoing chat (an awareness wake or digest in main Hermes's Bot Chat, a bot's routine result in its own
Bot Chat) is not a session, so the Inbox indexes it here: which chat (the session it was posted in,
resolved to the live tip when listed; its canonical title only for a record saved without one), which message (its durable ``message_uid`` and turn timestamp, so a
compressed chat still finds it or knows it is gone), a headline like an email subject, a source line,
and whether the user has read it. Stored in the profile's ``cron/executions.db`` beside the other cron
records; every function takes the profile's home, so the gateway reads the owning profile's index.
"""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

__all__ = ["HEADLINE_CHARS", "InboxMessage", "deliver_routine_result", "headline_of", "list_messages", "locate",
           "mark_read", "record_message", "set_anchor"]

logger = logging.getLogger(__name__)

HEADLINE_CHARS = 60
_KEEP = 200  # records kept per profile: the Inbox is what is waiting, not an archive


@dataclass(frozen=True)
class InboxMessage:
    record_id: str
    chat_title: str
    session_id: str  # the chat's tip when the message was posted
    message_uid: str  # '' until the posted row is found
    message_ts: float  # the row's own timestamp (0 until found)
    anchor_text: str  # how to find the row before it is anchored (its text, or the turn's prompt)
    anchor_role: str  # 'assistant': the row itself; 'user': the reply after that prompt
    headline: str
    source: str
    delivered_at: float
    unread: bool
    reason: str = ""  # why it mattered, in triage's words, when it was about one recorded reason


def _initialize(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS inbox_messages (
             record_id    TEXT PRIMARY KEY,
             chat_title   TEXT NOT NULL,
             session_id   TEXT NOT NULL DEFAULT '',
             message_uid  TEXT NOT NULL DEFAULT '',
             message_ts   REAL NOT NULL DEFAULT 0,
             anchor_text  TEXT NOT NULL DEFAULT '',
             anchor_role  TEXT NOT NULL DEFAULT 'assistant',
             headline     TEXT NOT NULL,
             source       TEXT NOT NULL DEFAULT '',
             delivered_at REAL NOT NULL,
             unread       INTEGER NOT NULL DEFAULT 1
           )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_inbox_messages_at ON inbox_messages(delivered_at)")
    from hermes_cli.sqlite_util import add_column_if_missing

    add_column_if_missing(conn, "inbox_messages", "reason", "reason TEXT NOT NULL DEFAULT ''")


@contextmanager
def _db(home: Path) -> Iterator[sqlite3.Connection]:
    from hermes_cli.sqlite_util import open_db, transaction

    path = Path(home) / "cron" / "executions.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = open_db(path, db_label="cron/executions.db", synchronous_full=True, initialize=_initialize)
    with transaction(conn, immediate=True) as tx:
        yield tx


def headline_of(text: str) -> str:
    """``text`` as one line of at most ``HEADLINE_CHARS`` (cut at a word, with an ellipsis)."""
    line = " ".join(str(text or "").replace("*", "").replace("#", "").split())
    if len(line) <= HEADLINE_CHARS:
        return line
    cut = line[:HEADLINE_CHARS - 1].rsplit(" ", 1)[0] or line[:HEADLINE_CHARS - 1]
    return cut.rstrip(",.;:-") + "…"


def record_message(home: Path, *, chat_title: str, session_id: str, anchor_text: str, headline: str,
                   source: str, anchor_role: str = "assistant", message_uid: str = "",
                   message_ts: float = 0.0, delivery_id: str = "", reason: str = "") -> str:
    """Index one posted message as unread; returns its record id. The oldest past ``_KEEP`` go.

    ``delivery_id`` is the post's stable identity (an awareness post's row id): indexing the same
    delivery again (a replayed post whose first answer was lost) returns its existing record as it is,
    read state included, never a second record. ``reason`` is why it mattered, in triage's words."""
    record_id = uuid.uuid5(uuid.NAMESPACE_URL, f"hermes-inbox:{delivery_id}").hex if delivery_id else uuid.uuid4().hex
    with _db(home) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO inbox_messages (record_id, chat_title, session_id, message_uid, message_ts,"
            " anchor_text, anchor_role, headline, source, delivered_at, reason) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (record_id, chat_title, session_id, message_uid, float(message_ts), anchor_text, anchor_role,
             headline_of(headline), source, time.time(), reason))
        conn.execute("DELETE FROM inbox_messages WHERE record_id NOT IN (SELECT record_id FROM inbox_messages"
                     " ORDER BY delivered_at DESC LIMIT ?)", (_KEEP,))
    return record_id


def set_anchor(home: Path, record_id: str, *, message_uid: str, message_ts: float) -> None:
    """Pin the record to the row once found: the uid follows it across compression, the timestamp
    finds it again when only that survives."""
    with _db(home) as conn:
        conn.execute("UPDATE inbox_messages SET message_uid=?, message_ts=? WHERE record_id=?",
                     (message_uid, float(message_ts), record_id))


def list_messages(home: Path, *, limit: int = 50) -> list[InboxMessage]:
    """Newest first."""
    with _db(home) as conn:
        rows = conn.execute(
            "SELECT record_id, chat_title, session_id, message_uid, message_ts, anchor_text, anchor_role,"
            " headline, source, delivered_at, unread, reason FROM inbox_messages ORDER BY delivered_at DESC LIMIT ?",
            (max(1, int(limit)),)).fetchall()
    return [InboxMessage(*row[:10], unread=bool(row[10]), reason=row[11] or "") for row in rows]


def mark_read(home: Path, record_id: str, read: bool = True) -> Optional[InboxMessage]:
    """Set one record's read state; the record, or None when it is gone."""
    with _db(home) as conn:
        changed = conn.execute("UPDATE inbox_messages SET unread=? WHERE record_id=?",
                               (0 if read else 1, record_id)).rowcount
    if not changed:
        return None
    return next((m for m in list_messages(home, limit=_KEEP) if m.record_id == record_id), None)


_SCAN_ROWS = 800  # how far back in the live chat a message is looked for


def _visible_reply(row) -> bool:
    return (row.role == "assistant" and isinstance(row.content, str) and bool(row.content.strip())
            and not row.tool_calls and row.display_kind != "hidden")


def _find(rows, message: InboxMessage):
    if message.message_uid:
        found = next((r for r in rows if r.message_uid == message.message_uid), None)
        if found is not None or not message.message_ts:
            return found
    if message.message_ts:  # the uid did not survive (a rewrite): the turn's own time still names it
        return next((r for r in rows if r.role == "assistant" and abs(r.timestamp - message.message_ts) < 1e-3), None)
    # Not anchored yet: the text names it. Of identical texts (the same routine output twice) this
    # record's is the last one written before it was recorded (it is recorded once posted), else, for
    # a turn the chat admitted later, the first one after; never simply the newest.
    matches = [i for i, r in enumerate(rows) if r.role == message.anchor_role and r.content == message.anchor_text]
    if not matches:
        return None
    before = [i for i in matches if rows[i].timestamp <= message.delivered_at]
    nearest = before[-1] if before else matches[0]
    if message.anchor_role == "assistant":
        return rows[nearest]
    return next((r for r in rows[nearest + 1:] if _visible_reply(r)), None)


def locate(store, home: Path, message: InboxMessage) -> tuple[str, Optional[int]]:
    """``(chat_id, row_id)`` of the message now: the chat is the live tip of the session it was posted
    in (compression moved it onto a continuation; a rename never moves it, so an item never opens a new
    chat that took the old title), and only for a record saved without a session, of the session
    holding its title; the row is None when it is gone (deleted, or compressed away). A record not yet
    anchored is pinned to the row found, by its durable uid and turn time."""
    from persistence.conversation.messages import TranscriptRead

    root = message.session_id
    if not root and message.chat_title:
        row = store.sessions.get_by_title(message.chat_title)
        root = row.session_id if row is not None else ""
    if not root:
        return "", None
    chat_id = str(store.lineage.tip(root) or root)
    rows = store.messages.read_transcript(chat_id, TranscriptRead(latest=True, limit=_SCAN_ROWS))
    found = _find(list(rows), message)
    if found is None:
        return chat_id, None
    if not message.message_ts:
        set_anchor(home, message.record_id, message_uid=found.message_uid or "", message_ts=found.timestamp)
    return chat_id, int(found.id)


def deliver_routine_result(home: Path, owner: dict, message: str, job: dict, **kwargs):
    """Admit a routine's output as a turn in a profile's Bot Chat (``bots.live_delivery``) and index
    the result for that profile's Inbox: the bot's reply to that turn, headlined by the routine's
    name. A failure notice (``notification_category``) is not indexed; indexing never fails the
    delivery. Returns the admission receipt."""
    from bots.live_delivery import deliver_to_live_owner
    from cron.scheduler_delivery import _redact_cron_payload

    receipt = deliver_to_live_owner(home, owner, message, **kwargs)
    if "notification_category" not in kwargs:
        try:
            # The chat the owner admitted it into (its receipt), not the pin sent: a delivery that found
            # no chat yet sent none, and the item must still reopen that chat once it is renamed.
            record_message(home, chat_title="Bot Chat",
                           session_id=str(receipt.get("session_id") or owner.get("session_id") or ""),
                           anchor_text=message, anchor_role="user", source="Routine",
                           delivery_id=str(kwargs.get("delivery_id") or ""),
                           headline=_redact_cron_payload(job.get("name") or job.get("id") or "Routine", "job name"))
        except Exception:  # health: allow BLE001 -- the result reached the chat; only its Inbox row is missing
            logger.warning("Job '%s': Bot Chat result not indexed for the Inbox", job.get("id", "?"), exc_info=True)
    return receipt
