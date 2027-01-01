"""Resolving a chat's compression lineage reads each segment once and never its system prompt.

Every transcript open, scroll-back and timeline read resolves the lineage first. It read each ancestor's full
row twice, with the stored system prompt, so a cold open of a long chat pulled every segment's prompt off disk.
"""

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _resume_lineage_ids
from persistence.sqlite.conversation._store.sessions import create_session, end_session

DEPTH = 12


@pytest.fixture
def db(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    parent = None
    for seg in range(DEPTH):
        create_session(db, f"seg{seg:02d}", "desktop", parent_session_id=parent, system_prompt=f"prompt {seg} " * 50)
        if seg < DEPTH - 1:
            end_session(db, f"seg{seg:02d}", "compression")
        parent = f"seg{seg:02d}"
    yield db
    db.close()


def test_each_segment_is_read_once_without_its_prompt(db):
    statements = []
    with db._read_ctx() as conn:  # nested reads on this thread reuse this connection
        conn.set_trace_callback(statements.append)
        try:
            lineage = _resume_lineage_ids(db, f"seg{DEPTH - 1:02d}")
        finally:
            conn.set_trace_callback(None)
    assert lineage == [f"seg{seg:02d}" for seg in range(DEPTH)]
    reads = [s for s in statements if "FROM sessions" in s]
    assert 0 < len(reads) <= DEPTH + 1
    assert not [s for s in reads if "system_prompt" in s or "*" in s]


@pytest.mark.parametrize("marker", ["_branched_from", "_delegate_from", "_reset_from"])
def test_a_fork_does_not_join_its_parents_lineage(db, marker):
    end_session(db, f"seg{DEPTH - 1:02d}", "compression")
    parent = f"seg{DEPTH - 1:02d}"
    create_session(db, "fork", "desktop", parent_session_id=parent, model_config={marker: parent})
    assert _resume_lineage_ids(db, "fork") == ["fork"]
