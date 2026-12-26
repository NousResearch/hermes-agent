"""Reads every turn makes before its model request never wait on the usage writer.

On a busy gateway the usage writer sits behind other sessions' writes, and a full-row read
(``sessions.get``) waits for it to drain (up to 5 s). The per-turn checks read only identity
columns no usage write touches, so they must answer while usage is still queued.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace


def test_turn_start_session_checks_do_not_wait_for_queued_usage(tmp_path, monkeypatch):
    from agent.compaction.conversation_compression_store import _session_was_rotated_by_compression
    from agent.system_prompt import is_bot_chat
    from gateway.session_execution import GatewaySessionAgentMixin
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "s1", "cli", model="m")
        holder = db.holder() if callable(getattr(db, "holder", None)) else db.sessions._store.holder()
        holding, release = threading.Event(), threading.Event()

        def write(conn):  # another session's long write: the usage writer queues behind it
            holding.set()
            release.wait(10)

        writer = threading.Thread(target=holder._execute_write, args=(write,), daemon=True)
        writer.start()
        assert holding.wait(5)
        holder.queue_token_counts("s1", input_tokens=7, model="m")
        agent = SimpleNamespace(session_id="s1", persistence=db, _session_db=db, _session_title_hint="")
        # The gateway's agent-build read, through its own method (not the store verb it uses).
        execution = SimpleNamespace(_ctx=SimpleNamespace(session_id="s1"), _runner=SimpleNamespace(persistence=db))
        took: list[float] = []

        def turn_start_reads():
            started = time.monotonic()
            assert is_bot_chat(agent) is False
            assert _session_was_rotated_by_compression(db, "s1", db) is False
            assert GatewaySessionAgentMixin._current_message_count(execution) == 0
            took.append(time.monotonic() - started)

        reader = threading.Thread(target=turn_start_reads, daemon=True)
        try:
            reader.start()
            reader.join(3)
        finally:
            release.set()
            writer.join(10)
            reader.join(10)
        assert took and took[0] < 2.0, f"turn-start reads waited on queued usage: {took}"
