"""Rows of the legacy families carried column for column (subagents, worker executions and receipts, delivery
obligations, Telegram topic modes and bindings) and the display shapes behind F1b, planted with plain SQL in main's own
tables after ``legacy_fixture.build`` (``plant``).

``DISP`` is one session holding every display shape M7 names:

- an archived row and a later archived copy with the same cells and another uid in its slot (main's uid projection
  sends the copy back to its own slot, so both sides show both);
- a row a legacy in-place prune rewrote plus its archived pre-prune twin in its slot (both sides show the row's own
  body: main's projection shows a uid's first occurrence);
- a live summary carrier back-slotted into an earlier live row's slot (both sides show it at that slot: 036 port-n3);
- two rows equal by the recomputed display key in two stored slots (both shown on both sides).
"""

from __future__ import annotations

import json
import sqlite3

from persistence.sqlite.gateway._delivery_ledger import _ensure_obligations_table
from persistence.sqlite.gateway._routes import _TOPIC_TABLES
from persistence.sqlite_v2.conversation._parts import SPILL_BYTES

DISP = "disp"
#: ``(uid, role, content)`` of what both sides' display reads of ``DISP`` show, in order.
DISP_LEGACY = [("u-a1", "user", "dup hello"), ("u-a2", "assistant", "dup reply"), ("u-a3", "user", "dup hello"),
               ("u-p", "tool", "[pruned]"), ("u-c3", "user", "SUMMARY CARRIER"), ("u-c2", "assistant", "carrier answer"),
               ("u-k1", "user", "same words"), ("u-k2", "user", "same words")]

RUN_SPILLED = "wx-child"
OLD_EPOCH = 7
# The child execution a compression moved from its parent session (its first receipt names the parent).
MOVED_FROM, MOVED_TO = "c-root", "c-k2"
ADMISSION_WORKER = "admission-worker:"
TITLE_CANDIDATE = "A refused title"
# The compacted session and the number of compactions its row counts.
COMPACTED, COMPACTIONS = "cp", 3
BIG_RESULT = json.dumps({"messages": [{"role": "user", "content": "r" * (SPILL_BYTES + 50)}]})


def _display(conn: sqlite3.Connection, at: float) -> None:
    # (key, uid, role, content, ts, active, compacted, summary, slot key, identity)
    rows = [
        ("a1", "u-a1", "user", "dup hello", at, 0, 1, 0, "a1", b"I-a"),
        ("a2", "u-a2", "assistant", "dup reply", at + 1, 0, 1, 0, "a2", b"I-a2"),
        ("a3", "u-a3", "user", "dup hello", at, 0, 1, 0, "a1", b"I-a"),
        ("p1", "u-p", "tool", "[pruned]", at + 2, 0, 1, 0, "p1", b"I-p-after"),
        ("p2", "u-p", "tool", "FULL ORIGINAL BODY " * 20, at + 2, 0, 1, 0, "p1", b"I-p-before"),
        ("c1", "u-c1", "user", "carrier question", at + 3, 1, 0, 0, "c1", b"I-c"),
        ("c2", "u-c2", "assistant", "carrier answer", at + 4, 1, 0, 0, "c2", b"I-c2"),
        ("c3", "u-c3", "user", "SUMMARY CARRIER", at + 3, 1, 0, 1, "c1", b"I-c3"),
        ("k1", "u-k1", "user", "same words", at + 5, 0, 1, 0, "k1", b"I-k1"),
        ("k2", "u-k2", "user", "same words", at + 5, 1, 0, 0, "k2", b"I-k2"),
    ]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, compacted, summary, _slot, identity in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
            (DISP, role, content, ts, active, compacted, summary, uid, identity)).lastrowid
    for key, *_rest, slot, _identity in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[slot], ids[key]))


def plant(conn: sqlite3.Connection, at: float) -> None:
    """Plant the rows (``conn`` on the fixture's state.db, the session ``DISP`` already created)."""
    _display(conn, at)
    conn.executemany(
        "INSERT INTO resumable_subagents (subagent_id, state, pinned, stop_cause, owner_pid, owner_started_at,"
        " record_json, created_at, updated_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [("sa-done", "completed", 0, None, None, None, json.dumps({"goal": "g1", "unit_id": "d-1"}), at, at + 1,
          at + 86_400),
         ("sa-pinned", "resumable", 1, None, 4242, 1_700_000_000, json.dumps({"goal": "g2"}), at + 2, at + 3, None),
         ("sa-stopped", "stopped", 0, "gateway_shutdown", None, None, "{}", at + 4, at + 5, at + 6)])
    admission, target = conn.execute(
        "SELECT admission_id, target_session_id FROM session_admissions ORDER BY seq LIMIT 1").fetchone()
    conn.executemany(
        "INSERT INTO worker_executions (execution_id, session_id, kind, owner_epoch, generation, status,"
        " adoption_digest, last_sequence) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [("wx-cron", "us", "cron", 1, 0, "terminal", "dig-cron", 3),
         (RUN_SPILLED, MOVED_TO, "child", OLD_EPOCH, 3, "running", "dig-child", 2),
         ("wx-compute", "c-k1", "compute", 1, 0, "registered", "dig-compute", 0),
         (ADMISSION_WORKER + admission, target, "compute", 1, 0, "running", "dig-adm", 0)])
    row_id, uid = conn.execute("SELECT id, message_uid FROM messages WHERE session_id = 'us' ORDER BY id LIMIT 1"
                               ).fetchone()
    annotated = json.dumps({"count": 1, "annotations": [{"_row_id": row_id, "message_uid": uid,
                                                         "_absorbed_row_ids": [row_id]}]})
    conn.executemany(
        "INSERT INTO worker_receipts (execution_id, sequence, payload_digest, result_json) VALUES (?, ?, ?, ?)",
        [("wx-cron", 1, "pd-1", json.dumps({"ok": True})), ("wx-cron", 2, "pd-4", annotated),
         ("wx-cron", 3, "pd-5", json.dumps({"value": False, "error": "Title unavailable or invalid",
                                             "title_candidate": TITLE_CANDIDATE})),
         (RUN_SPILLED, 1, "pd-2", json.dumps({"value": None, "worker_assignment": {"parent": MOVED_FROM,
                                                                                   "session_id": MOVED_TO}})),
         (RUN_SPILLED, 2, "pd-3", BIG_RESULT)])
    conn.execute("UPDATE async_delegations SET owner_execution_id = ? WHERE rowid = (SELECT MIN(rowid) FROM"
                 " async_delegations)", (RUN_SPILLED,))
    _ensure_obligations_table(conn)
    conn.executemany(
        "INSERT INTO delivery_obligations (obligation_id, session_key, platform, chat_id, thread_id, content, state,"
        " attempts, created_at, updated_at, owner_pid, owner_started_at, last_error, adapter_profile)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [("ob-1", "sk-d", "telegram", "chat-1", None, "hello out", "pending", 0, at, at, None, None, None, None),
         ("ob-2", "sk-d", "telegram", "chat-1", "7", "second", "attempting", 1, at, at + 1, 99, 1_700_000_001,
          None, "default"),
         ("ob-3", "sk-d", "discord", "chan", None, "done", "delivered", 1, at, at + 2, None, None, "x", "work")])
    # Schema 102's fields: an obligation's routing metadata and a tool attempt on an assistant row (legacy's own claims
    # above already stamp turns' transcript marks).
    conn.execute("UPDATE delivery_obligations SET routing_metadata = '{\"relay\": \"r-1\"}' WHERE obligation_id = 'ob-2'")
    request = conn.execute("SELECT id FROM messages WHERE role = 'assistant' AND COALESCE(message_uid, '') != ''"
                           " ORDER BY id LIMIT 1").fetchone()[0]
    conn.execute("INSERT INTO tool_attempts (request_row, call_uid, attempt_uid) VALUES (?, 'cu-1', 'at-1')", (request,))
    # The turn clocks (main 6e15c2a9328): a claim's start on every claimed admission legacy's claims left unstamped,
    # and the heartbeat clock of a turn on an open session no claim times.
    conn.execute("UPDATE session_admissions SET started_at = ? + seq WHERE status != 'queued' AND started_at IS NULL",
                 (at,))
    conn.execute("UPDATE sessions SET turn_started_at = ? WHERE id = (SELECT id FROM sessions WHERE ended_at IS NULL"
                 " AND turn_started_at IS NULL ORDER BY id LIMIT 1)", (at + 0.5,))
    # The compaction count (main 974c0e8c83), on a session with no other compression state.
    conn.execute("UPDATE sessions SET compression_count = ? WHERE id = ?", (COMPACTIONS, COMPACTED))
    for table, _columns, ddl in _TOPIC_TABLES:
        conn.execute(f"CREATE TABLE IF NOT EXISTS {table} ({ddl})")
    conn.execute("INSERT INTO telegram_dm_topic_mode (profile_name, chat_id, user_id, enabled, activated_at,"
                 " updated_at, has_topics_enabled, allows_users_to_create_topics, capability_checked_at,"
                 " intro_message_id, pinned_message_id) VALUES ('default', 'chat-1', 'user-1', 1, ?, ?, 1, 0, ?,"
                 " '11', NULL)", (at, at, at))
    conn.executemany(
        "INSERT INTO telegram_dm_topic_bindings (profile_name, chat_id, thread_id, user_id, session_key, session_id,"
        " managed_mode, linked_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [("default", "chat-1", "99", "user-1", "sk-d", "d-root", "auto", at, at),
         ("default", "chat-1", "7", "user-1", "sk-gone", "gone-session", "restored", at, at)])
