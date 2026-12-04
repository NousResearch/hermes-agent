"""v35 re-binds a continued subagent's ``_delegate_from`` to the row's own parent.

A continue after the delegating chat rotated by compression wrote the chat's newer segment into the
child's marker (#162922). The row then read as the chat's own compression continuation: the child's
turns took the chat's turn lease, and the chat's lineage ran into the subagent instead of its real
continuation.
"""

from __future__ import annotations

import json

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import _session_turn_lease_key_on_conn, get_compression_lineage
from persistence.sqlite.conversation._store.sessions import create_session, end_session


def _lease_key(db: StoreHolder, session_id: str) -> str:
    with db._read_ctx() as conn:
        return _session_turn_lease_key_on_conn(db, conn, session_id)


def test_v35_gives_a_continued_subagent_its_own_turn_lease_and_the_chat_its_lineage_back(tmp_path):
    db_path = tmp_path / "state.db"
    old = StoreHolder(db_path=db_path)
    worker = {"_delegate_from": "chat", "_subagent_id": "sa-0-1a2b3c4d"}
    create_session(old, "chat", source="cli")
    create_session(old, "kid", source="subagent", parent_session_id="chat", model_config=worker)
    end_session(old, "chat", "compression")
    create_session(old, "chat-2", source="cli", parent_session_id="chat")
    # The shape the continue left behind: the marker names the chat's newer segment.
    old._conn.execute("UPDATE sessions SET model_config = json_set(model_config, '$._delegate_from', 'chat-2') WHERE id = 'kid'")
    # The same shape one level down: a subagent's own child, continued after that subagent rotated.
    create_session(old, "grandkid", source="subagent", parent_session_id="kid",
                   model_config={"_delegate_from": "kid-2", "_subagent_id": "sa-1-5e6f7a8b"})
    # The subagent's own compression continuation copies its config and must stay its continuation.
    end_session(old, "kid", "compression")
    create_session(old, "kid-2", source="subagent", parent_session_id="kid", model_config={**worker, "_delegate_from": "chat-2"})
    old._conn.commit()
    assert _lease_key(old, "kid-2") == _lease_key(old, "grandkid") == _lease_key(old, "chat-2") == "chat"
    assert get_compression_lineage(old, "chat-2") == ["chat-2"]
    old._conn.execute("UPDATE schema_version SET version = 34")
    old._conn.commit()
    old.close()

    migrated = StoreHolder(db_path=db_path)
    try:
        assert json.loads(migrated._conn.execute("SELECT model_config FROM sessions WHERE id = 'kid'").fetchone()[0]) == worker
        assert [_lease_key(migrated, sid) for sid in ("kid-2", "grandkid", "chat-2")] == ["kid", "grandkid", "chat"]
        assert get_compression_lineage(migrated, "chat-2") == ["chat", "chat-2"]
    finally:
        migrated.close()
