"""v35 re-binds a continued subagent's ``_delegate_from`` to the row's own parent.

A continue after the delegating chat rotated by compression wrote the chat's newer segment into the
child's marker (#162922). The row then read as the chat's own compression continuation: the child's
turns took the chat's turn lease, and the chat's lineage ran into the subagent instead of its real
continuation.
"""

from __future__ import annotations

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import _session_turn_lease_key_on_conn, get_compression_lineage
from persistence.sqlite.conversation._store.sessions import create_session, end_session


def _lease_key(db: StoreHolder, session_id: str) -> str:
    with db._read_ctx() as conn:
        return _session_turn_lease_key_on_conn(db, conn, session_id)


def _markers(db: StoreHolder) -> dict[str, str]:
    return {row[0]: row[1] for row in db._conn.execute(
        "SELECT id, json_extract(model_config, '$._delegate_from') FROM sessions WHERE source != 'cli'")}


def test_v35_rebinds_only_a_marker_naming_a_later_segment_of_the_rows_own_parent(tmp_path):
    db_path = tmp_path / "state.db"
    old = StoreHolder(db_path=db_path)

    def worker(session_id: str, parent: str, marker: str, subagent_id: str | None = None, **extra):
        config = {"_delegate_from": marker, **({"_subagent_id": subagent_id} if subagent_id else {}), **extra}
        create_session(old, session_id, source="subagent", parent_session_id=parent, model_config=config)

    create_session(old, "chat", source="cli")
    worker("kid", "chat", "chat-3", "sa-0-1a2b3c4d")  # continued after its chat rotated twice
    end_session(old, "chat", "compression")
    create_session(old, "chat-2", source="cli", parent_session_id="chat")
    end_session(old, "chat-2", "compression")
    create_session(old, "chat-3", source="cli", parent_session_id="chat-2")
    # A chat was switched onto this one (the peer stamp relabels ``source``), then its delegator continued it.
    worker("adopted", "chat", "chat-2", "sa-2-9c0d1e2f", _chat_adopted=True)
    old._conn.execute("UPDATE sessions SET source = 'telegram' WHERE id = 'adopted'")
    # The same shape one level down: a subagent's own child, continued after that subagent rotated.
    worker("grandkid", "kid", "kid-2", "sa-1-5e6f7a8b")
    # A worker's own continuation copies its config and must stay its continuation ...
    end_session(old, "kid", "compression")
    worker("kid-2", "kid", "chat-3", "sa-0-1a2b3c4d")
    # ... also when its first segment never stored the subagent id (a row v33 re-tagged).
    worker("legacy", "chat-3", "chat-3")
    end_session(old, "legacy", "compression")
    worker("legacy-2", "legacy", "chat-3", "sa-3-3a4b5c6d")
    old._conn.commit()
    assert {_lease_key(old, sid) for sid in ("kid-2", "grandkid", "adopted", "chat-3")} == {"chat"}
    old._conn.execute("UPDATE schema_version SET version = 34")
    old._conn.commit()
    old.close()

    migrated = StoreHolder(db_path=db_path)
    try:
        assert _markers(migrated) == {"kid": "chat", "adopted": "chat", "grandkid": "kid",
                                      "kid-2": "chat-3", "legacy": "chat-3", "legacy-2": "chat-3"}
        assert {sid: _lease_key(migrated, sid) for sid in ("kid-2", "grandkid", "adopted", "legacy-2", "chat-3")} == {
            "kid-2": "kid", "grandkid": "grandkid", "adopted": "adopted", "legacy-2": "legacy", "chat-3": "chat"}
        assert get_compression_lineage(migrated, "chat-3") == ["chat", "chat-2", "chat-3"]
        assert get_compression_lineage(migrated, "legacy-2") == ["legacy", "legacy-2"]
    finally:
        migrated.close()
