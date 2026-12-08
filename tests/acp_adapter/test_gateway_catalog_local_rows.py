"""A local source label alone does not prove a restorable gateway conversation."""
from acp_adapter.catalog import catalog_sessions
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


def test_catalog_does_not_offer_unbound_local_rows(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        for sid, created in (('editor-thread', 'acp'), ('cli-chat', 'cli')):
            from gateway.owner_identity import host_owner_subject
            seed_session(db, sid, 'local', cwd=str(tmp_path), user_id=host_owner_subject())
            raw_holder(db)._execute_write(lambda conn, sid=sid, created=created: conn.execute(
                'UPDATE sessions SET created_source = ? WHERE id = ?', (created, sid)))
            seed_messages(db, sid, {'role': 'user', 'content': 'saved turn'})
    assert catalog_sessions(tmp_path, str(tmp_path)) == []
