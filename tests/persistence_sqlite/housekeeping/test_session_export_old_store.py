"""Export through a read-only handle, which never migrates, on a store from before the newest ``sessions`` columns."""

from persistence.sqlite.conversation._store.messages import append_messages_batch
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.housekeeping._portability import _EXPORT_DEFAULTS
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder

# A counter, a flag and nullable columns, so both kinds of default are covered.
_NEWER_COLUMNS = ("compression_overload_streak", "auto_archived", "created_source", "prompt_cache_clock", "project_id")


def test_unmigrated_store_exports_the_rows_its_migration_would_give(tmp_path):
    def downgrade(conn):
        # SQLite refuses to drop a column that a trigger or index names; the migration recreates them.
        for kind, name in conn.execute(
                "SELECT type, name FROM sqlite_master WHERE sql IS NOT NULL"
                " AND (type = 'trigger' OR (type = 'index' AND tbl_name = 'sessions'))").fetchall():
            conn.execute(f"DROP {kind} {name}")
        for column in _NEWER_COLUMNS:
            conn.execute(f"ALTER TABLE sessions DROP COLUMN {column}")

    with open_persistence(profile_scope(home=tmp_path)) as writer:
        db = raw_holder(writer)
        create_session(db, session_id="old-chat", source="cli")
        append_messages_batch(db, "old-chat", [{"role": "user", "content": "hi"}])
        db._execute_write(downgrade)

    with open_persistence_reader(tmp_path / "state.db") as reader:
        every, one = reader.maintenance.export_all(), reader.maintenance.export_session("old-chat")
    with open_persistence(profile_scope(home=tmp_path)) as migrated:
        assert every == migrated.maintenance.export_all()
        assert one == migrated.maintenance.export_session("old-chat")
    assert [message.content for message in one.messages] == ["hi"]


def test_export_defaults_are_the_ones_the_schema_declares(tmp_path):
    """The defaults come from the export record's types; a column declared with any other default must not drift."""
    with open_persistence(profile_scope(home=tmp_path)) as writer, raw_holder(writer)._read_ctx() as conn:
        declared = {
            name: conn.execute(f"SELECT {default or 'NULL'}").fetchone()[0]
            for _, name, _, not_null, default, primary_key in conn.execute("PRAGMA table_info(sessions)").fetchall()
            if not primary_key and not (not_null and default is None)
        }
    assert _EXPORT_DEFAULTS == declared
