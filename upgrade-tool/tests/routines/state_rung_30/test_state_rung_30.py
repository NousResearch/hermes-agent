"""Writable-open contract: state-rung-30."""

from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State
from hermes_upgrade.routines.state_rung_30 import since_0_21_2 as rung
from hermes_upgrade.routines.state_version_advance import since_0_23_1 as advance


def test_state_rung_30(db: Connection, state: State, search) -> None:
    db.executescript("""
        INSERT INTO schema_version VALUES(29);
        INSERT INTO sessions(id,source,started_at) VALUES('cron','cron',1);
        DROP VIEW messages_fts_trigram_src;
        CREATE VIEW messages_fts_trigram_src AS SELECT id,content,tool_name FROM messages;
        INSERT INTO messages(session_id,role,content,timestamp)
            VALUES('cron','user','common text',1),('s','user','common text',2);
        """)
    assert db.execute("SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'common' "
                      "ORDER BY rowid").fetchall() == [(1,), (2,)]
    rung.run(db, state)
    assert db.execute(
        "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH 'common'"
    ).fetchall() == [(2,)]
    advance.run(db, state)
    assert db.execute("SELECT version FROM schema_version").fetchall() == [(33,)]
    assert not rung.pending(db, state)
