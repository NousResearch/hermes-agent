import pytest

from hermes_upgrade.routines.fts_finish_cjk_rebuild import since_0_20_0 as finish


@pytest.mark.parametrize(
    "frontier",
    [
        (),
        (("high_water", "4"), ("progress", "1")),
        (("high_water", "0"), ("progress", "0")),
        (("high_water", "broken"),),
    ],
)
@pytest.mark.parametrize("fts5", [False, True])
def test_original_worker_retains_native_data_and_frontier(db, state, search, frontier, fts5):
    state.extra.fts5 = fts5
    db.execute("CREATE TABLE messages_fts_cjk_docsize (id INTEGER PRIMARY KEY, sz BLOB)")
    db.execute("INSERT INTO messages_fts_cjk_docsize VALUES (1,x'01')")
    db.executemany("INSERT INTO state_meta VALUES (?,?)", [("fts_cjk_rebuild_" + k, v) for k, v in frontier])
    before = db.serialize()
    assert not finish.pending(db, state)
    finish.run(db, state)
    assert db.serialize() == before
