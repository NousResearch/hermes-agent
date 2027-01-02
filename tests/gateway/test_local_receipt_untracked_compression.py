"""Shared fixture: a compaction by an older writer (0.22.2) that never advances the local receipt (#140060).

0.22.1 was cut from the gateway line, so its sessions carry a ``gateway.local_policy.v1`` receipt.
0.22.2 is the classic line again: it resumes such a session by id, and when it compacts it ends the
tip with ``compression`` and publishes the child with the parent's route columns
(``hermes_state_compression._publish_child_session_row`` at v0.22.2), but it never advances the
receipt. The catch-up behaviours are covered by
``tests/agent/compaction/test_compaction_r4_gateway_properties/test_local_receipt_and_resume_properties.py``;
this module only keeps the writer other gateway tests import.
"""
import time

from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages


def _compact_like_0_22_2(db, parent_id, child_id, *, route_columns=True):
    """0.22.2's compaction of a session it resumed by id: the parent ends with ``compression`` and the
    child copies the parent's route columns. No receipt, routing entry or epoch is touched."""
    def write(conn):
        parent = conn.execute('SELECT * FROM sessions WHERE id=?', (parent_id,)).fetchone()
        route = (parent['user_id'], parent['session_key'], parent['chat_id'], parent['chat_type'],
                 parent['origin_json']) if route_columns else (None,) * 5
        conn.execute("UPDATE sessions SET ended_at=?, end_reason='compression' WHERE id=?", (time.time(), parent_id))
        conn.execute('''INSERT INTO sessions(id,source,model,parent_session_id,cwd,profile_name,
            user_id,session_key,chat_id,chat_type,origin_json,started_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''',
            (child_id, 'tui', parent['model'], parent_id, parent['cwd'], parent['profile_name'], *route, time.time()))
    raw_holder(db)._execute_write(write)
    seed_messages(db, child_id, {'role': 'user', 'content': f'after compression into {child_id}'})
