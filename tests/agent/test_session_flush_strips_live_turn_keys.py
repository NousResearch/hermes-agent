"""The flush wire copy strips LIVE_TURN_KEYS before the owner validator sees them.

The wedge (t_e3ad33df regime B; gate replay t_37dde37d PASS): a turn-start row carrying
``_merged_turn_spans`` reaches the owner's ``transcript.append`` validator, is refused
``AuthorityRefusal: invalid_params`` (persistence/sqlite/workers/_receipt.py), and latches the
worker store — every later append is refused and ``DurableTurnLease.release()`` hotspots on a
retry that can never land. ``without_live_turn_keys`` at the flush call site
(agent/session_persistence.py) keeps the in-memory turn bookkeeping off the wire; the live dicts
keep their keys (the helper returns copies).

Wiring: the repo's own worker-store test seam (tests/persistence_sqlite/workers/_runtime_worker.py
``setup_store``, over ``worker_store`` — a RuntimeSessionStore whose RPC is the owner's receipt
transaction), so the append goes through the REAL owner validator on a scratch state.db, the same
shape as the gate's replay harness.
"""

import sqlite3
import time
import types

from agent.session_persistence import _db_flush_row, _db_flush_write
from persistence.sqlite import SQLiteBackend
from session_rules.results import LIVE_TURN_KEYS
from session_rules.turn_spans import span_texts
from session_rules.turns import MERGED_TURN_SPANS, TURN_TOKEN
from tests.contracts._scopes import profile_scope
from tests.persistence_sqlite.workers._runtime_worker import setup_store

CONTENT = "hello\n\nworld"
# The realistic [uid, len] span shape span_texts validates (the gate harness's shape).
SPANS = [["uid-a", 5], ["uid-b", 5]]
# A turn-attribution value for the test row (no credential shape anywhere near it).
TT = "turn-1"


def test_flush_wire_strips_live_turn_keys_and_owner_validator_accepts(tmp_path):
    assert span_texts({MERGED_TURN_SPANS: SPANS}, CONTENT) == ["hello", "world"]

    scope = profile_scope("t-c117a430-wire-strip")
    backend = SQLiteBackend({scope.hermes_home_key: tmp_path / "state.db"})
    _holder, store, _wscope = setup_store(backend.open(scope), tmp_path)
    try:
        store.try_acquire_session_turn_lease(
            "owned", "pid=43087:turn=owned:platform=kanban", ttl_seconds=300.0
        )

        # A real _db_flush_row row for a user-role turn-start message, with the drift keys riding it
        # exactly as the gate replay injected them (the keys live on the live message and ride the row).
        msg = {"role": "user", "content": CONTENT, "timestamp": time.time()}
        msg[MERGED_TURN_SPANS] = SPANS
        msg[TURN_TOKEN] = TT
        row = _db_flush_row(types.SimpleNamespace(), msg, False)
        row[MERGED_TURN_SPANS] = SPANS
        row[TURN_TOKEN] = TT

        # The managed-worker agent shape: _session_db is the worker store (agent/managed_worker.py
        # passes ``session_db=store``); persistence=None keeps agent_interface() None, so the flush
        # takes the _session_db.append_messages_batch branch the fix guards.
        agent = types.SimpleNamespace(
            session_id="owned", persistence=None, _session_db=store
        )

        # Capture the wire payload at the store's RPC seam, then let the real owner validator decide.
        real_apply = store._apply
        sent = []

        def spy(method, params, **kwargs):
            if method == "transcript.append":
                sent.append([dict(m) for m in params["messages"]])
            return real_apply(method, params, **kwargs)

        store._apply = spy
        try:
            # Pre-fix this raises (AuthorityRefusal/WorkerPersistenceError: invalid_params) — the wedge.
            _db_flush_write(agent, [row], [msg], [msg])
        finally:
            store._apply = real_apply

        # (i) The wire carried the row stripped of LIVE_TURN_KEYS.
        assert len(sent) == 1 and len(sent[0]) == 1
        wire_row = sent[0][0]
        carried = LIVE_TURN_KEYS & wire_row.keys()
        assert not carried, f"live turn keys rode the wire: {sorted(carried)}"
        assert wire_row["role"] == "user" and wire_row["content"] == CONTENT

        # (ii) The live row and message lists still carry the keys (the helper returned copies).
        assert row[MERGED_TURN_SPANS] == SPANS and row[TURN_TOKEN] == TT
        assert msg[MERGED_TURN_SPANS] == SPANS and msg[TURN_TOKEN] == TT

        # (iii) The append went through the real owner validator: nothing latched, one durable row.
        assert store.failure is None
        conn = sqlite3.connect(tmp_path / "state.db")
        try:
            durable = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE session_id='owned'"
            ).fetchone()[0]
        finally:
            conn.close()
        assert durable == 1
    finally:
        store.close()
