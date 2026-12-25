"""pending_reply_holds() probes a session's messages through the hidden-row partial index.

``reconcile_local_replies`` calls ``pending_reply_holds`` for every session in a chat's compression
lineage on each local claim. Without ``idx_messages_pending_hold`` the planner reads every
active/compacted row of each segment (``idx_messages_display_page``), so a deep lineage scans tens
of thousands of rows per turn; the partial index is restricted to the rows the query filters on.
"""

import sqlite3

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_messages_batch
from persistence.sqlite.conversation._store.reply_delivery import pending_reply_holds
from persistence.sqlite.conversation._store.sessions import create_session

SESSION = "pending-hold-chat"


def _seed(path):
    db = StoreHolder(path)
    try:
        create_session(db, SESSION, "cli")
        append_messages_batch(
            db,
            SESSION,
            [
                {"role": "user", "content": "question"},
                {
                    "role": "assistant",
                    "content": "Chatter.",
                    "display_kind": "hidden",
                    "display_metadata": {
                        "pending_silence_turn": "turn-1",
                        "silence_admission_id": "adm-1",
                        "keep": "yes",
                    },
                },
                {"role": "assistant", "content": "Answer."},
                {
                    "role": "assistant",
                    "content": "Another hold.",
                    "display_kind": "hidden",
                    "display_metadata": {
                        "pending_silence_turn": "turn-2",
                        "silence_admission_id": "adm-2",
                    },
                },
            ],
        )
    finally:
        db.close()


def test_pending_reply_holds_uses_the_hidden_row_index(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    _seed(path)

    statements = []
    real_connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    db = StoreHolder(path)
    try:
        statements.clear()
        holds = pending_reply_holds(db, SESSION)
    finally:
        db.close()
        monkeypatch.undo()

    assert set(holds) == {("turn-1", "adm-1"), ("turn-2", "adm-2")}
    reads = [
        statement
        for statement in statements
        if statement.lstrip().upper().startswith("SELECT")
        and "pending_silence_turn" in statement
    ]
    assert reads

    plan_conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        plans = [
            [row[3] for row in plan_conn.execute("EXPLAIN QUERY PLAN " + sql)]
            for sql in reads
        ]
    finally:
        plan_conn.close()
    assert all(
        any("USING INDEX idx_messages_pending_hold" in detail for detail in plan)
        for plan in plans
    ), plans


def test_opening_an_existing_store_creates_the_pending_hold_index(tmp_path):
    path = tmp_path / "state.db"
    db = StoreHolder(path)
    db.close()

    raw = sqlite3.connect(path)
    try:
        raw.execute("DROP INDEX IF EXISTS idx_messages_pending_hold")
        raw.commit()
        indexes = {row[1] for row in raw.execute("PRAGMA index_list('messages')")}
    finally:
        raw.close()
    assert "idx_messages_pending_hold" not in indexes

    db = StoreHolder(path)
    db.close()

    raw = sqlite3.connect(path)
    try:
        indexes = {row[1] for row in raw.execute("PRAGMA index_list('messages')")}
    finally:
        raw.close()
    assert "idx_messages_pending_hold" in indexes
