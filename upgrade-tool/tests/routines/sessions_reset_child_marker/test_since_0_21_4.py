from hermes_upgrade.lib.sqlitex import transaction
from hermes_upgrade.routines.sessions_reset_child_marker import stamp_for_reopen


def test_narrowed_edges_use_parent_start_and_respect_explicit_provenance(db):
    db.execute("""CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, session_key TEXT,
        end_reason TEXT, model_config TEXT, source TEXT, started_at REAL, ended_at REAL)""")
    children = {
        "at-start": (None, None, 10),
        "before-end": ('{"_reset_from":null,"other":1}', "telegram", 12),
        "predates": (None, "telegram", 9),
        "branch": ('{"_branched_from":""}', "telegram", 12),
        "delegate": ('{"_delegate_from":"ancestor"}', "telegram", 12),
        "tool": ("bad json", "tool", 12),
        "upper-tool": (None, "TOOL", 12),
        "absent-start": (None, "telegram", None),
        "absent-provenance": ('{"_branched_from":null,"_delegate_from":null}', "telegram", 12),
        "frozen": ('{"_reset_from":"legacy"}', "tool", 1),
    }
    db.execute("INSERT INTO sessions VALUES ('parent',NULL,'route','daily',NULL,'telegram',10,40)")
    db.executemany(
        "INSERT INTO sessions VALUES (?,'parent','route',NULL,?,?,?,NULL)",
        ((sid, *row) for sid, row in children.items()),
    )
    with transaction(db):
        stamp_for_reopen(db, "0.21.4", "parent")
    expect = {sid: row[0] for sid, row in children.items()}
    expect.update(
        {
            "at-start": '{"_reset_from":"parent"}',
            "before-end": '{"_reset_from":"parent","other":1}',
            "upper-tool": '{"_reset_from":"parent"}',
            "absent-provenance": '{"_branched_from":null,"_delegate_from":null,"_reset_from":"parent"}',
            "parent": None,
        }
    )
    assert dict(db.execute("SELECT id, model_config FROM sessions")) == expect
    assert db.execute("SELECT end_reason,ended_at FROM sessions WHERE id='parent'").fetchone() == (
        "daily",
        40,
    )
