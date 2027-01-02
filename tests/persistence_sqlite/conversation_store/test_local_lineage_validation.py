"""Exercise real indexed SQLite lineage reads, not an execute() mock."""

import json

import pytest

from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.local_lineage import validate_local_lineage


@pytest.fixture
def conn(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    try:
        yield db._conn
    finally:
        db.close()


def _chain(conn, depth):
    root = local_session_id("profile", "owner", "request")
    ids = [root, *(f"child-{i}" for i in range(depth))]
    conn.executemany(
        "INSERT INTO sessions(id, source, started_at, parent_session_id, end_reason) "
        "VALUES (?, 'cli', ?, ?, ?)",
        [
            (
                sid,
                1700000000 + i,
                ids[i - 1] if i else None,
                "compression" if i < depth else None,
            )
            for i, sid in enumerate(ids)
        ],
    )
    conn.commit()
    return dict(
        session_id=root,
        profile_id="profile",
        principal_id="owner",
        request_id="request",
        entry={"session_id": ids[-1]},
        lineage=ids,
    )


# TEST CONDITION: trace validation only, not fixture setup or schema creation.
@pytest.mark.parametrize("depth", [500, 1000])
def test_long_receipt_has_bounded_statement_count(conn, depth):
    receipt = _chain(conn, depth)
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        assert validate_local_lineage(conn, receipt) == receipt["entry"]["session_id"]
    finally:
        conn.set_trace_callback(None)
    assert len(statements) == 1


# TEST CONDITION: the receipt still names every hop, but the database lost one.
def test_receipt_rejects_missing_middle_session(conn):
    receipt = _chain(conn, 3)
    assert validate_local_lineage(conn, receipt) == receipt["entry"]["session_id"]
    missing = receipt["lineage"][1]
    # Model a damaged database without committing a dangling foreign key.
    conn.execute("BEGIN")
    try:
        conn.execute("PRAGMA defer_foreign_keys = ON")
        deleted = conn.execute("DELETE FROM sessions WHERE id = ?", (missing,))
        assert deleted.rowcount == 1
        with pytest.raises(AuthorityRefusal):
            validate_local_lineage(conn, receipt)
    finally:
        conn.rollback()


# TEST CONDITION: valid endpoints alone are insufficient; check every edge and the actual tip.
def test_receipt_identity_edges_and_preferred_child(conn):
    receipt = _chain(conn, 3)
    ids = receipt["lineage"]
    for invalid in (
        dict(receipt, principal_id="other"),
        dict(receipt, profile_id="other"),
        dict(receipt, lineage=ids[:-1], entry={"session_id": ids[-2]}),
        dict(receipt, lineage=[ids[0], ids[2], ids[3]]),
    ):
        with pytest.raises(AuthorityRefusal):
            validate_local_lineage(conn, invalid)
    conn.execute(
        "INSERT INTO sessions(id, source, started_at, parent_session_id) "
        "VALUES ('sibling', 'cli', 1800000000, ?)",
        (ids[-2],),
    )
    with pytest.raises(AuthorityRefusal):
        validate_local_lineage(conn, receipt)
    for marker in ("_branched_from", "_delegate_from", "_reset_from"):
        conn.execute(
            "UPDATE sessions SET model_config=? WHERE id='sibling'",
            (json.dumps({marker: ids[-2]}),),
        )
        assert validate_local_lineage(conn, receipt) == ids[-1]
    conn.execute("UPDATE sessions SET end_reason='session_reset' WHERE id=?", (ids[1],))
    with pytest.raises(AuthorityRefusal):
        validate_local_lineage(conn, receipt)
    conn.execute(
        "UPDATE sessions SET model_config=? WHERE id=?",
        (json.dumps({"_reset_from": ids[1]}), ids[2]),
    )
    assert validate_local_lineage(conn, receipt) == ids[-1]
