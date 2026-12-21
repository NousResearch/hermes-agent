import pytest

from hermes_upgrade.passes.api import StopMember
from hermes_upgrade.routines.state_version_advance import since_0_22_3 as advance


@pytest.mark.parametrize(
    "stamp,fts5,result", [(31, True, 32), (31, False, 31), (32, True, 32), (33, True, 33)]
)
def test_bump_requires_fts_but_not_fts_layout(db, state, stamp, fts5, result):
    assert not advance.pending(db, state)
    db.execute("CREATE TABLE schema_version(version INTEGER)")
    assert not advance.pending(db, state)
    db.execute("INSERT INTO schema_version VALUES (?)", (stamp,))
    state.extra.fts5 = fts5
    assert advance.pending(db, state) is (stamp != result)
    advance.run(db, state)
    assert db.execute("SELECT * FROM schema_version").fetchall() == [(result,)]
    assert not advance.pending(db, state)


def test_failed_stamp_stops_the_open(db, state):
    db.executescript("""
        CREATE TABLE schema_version(version INTEGER);
        INSERT INTO schema_version VALUES (31);
        CREATE TRIGGER refuse BEFORE UPDATE ON schema_version BEGIN SELECT RAISE(ABORT,'refused'); END;
    """)
    with pytest.raises(StopMember):
        advance.run(db, state)
    assert db.execute("SELECT * FROM schema_version").fetchall() == [(31,)]
