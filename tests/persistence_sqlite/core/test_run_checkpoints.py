"""Run checkpoints (proposal R, slice 1): durable, deterministic resume points.

A checkpoint names WHERE a run can be resumed from. Its id is derived from the
run and the slot, never from the order of calls, so replaying the same slot
overwrites the same row instead of piling up duplicates.
"""

import pytest

from persistence_assembly import open_persistence, profile_scope
from hermes_state_run_checkpoints import checkpoint_id_for


@pytest.fixture()
def db(tmp_path):
    database = open_persistence(profile_scope(home=(tmp_path / "state.db").parent))._bound_store().holder()
    yield database
    database.close()


def test_table_exists_on_a_fresh_db(db):
    row = db._read_one(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='run_checkpoints'",
        (),
    )
    assert row is not None


def test_save_and_load_roundtrip(db):
    checkpoint_id = db.save_run_checkpoint(
        run_id="run-1",
        slot="step-3",
        session_id="s1",
        state={"prompt": "hello", "pending_tool": "terminal"},
    )
    row = db.load_run_checkpoint(checkpoint_id)
    assert row is not None
    assert row["checkpoint_id"] == checkpoint_id
    assert row["run_id"] == "run-1"
    assert row["slot"] == "step-3"
    assert row["session_id"] == "s1"
    assert row["status"] == "resumable"
    assert row["state"] == {"prompt": "hello", "pending_tool": "terminal"}
    assert row["resume_count"] == 0


def test_checkpoint_id_is_deterministic():
    assert checkpoint_id_for("run-1", "step-3") == checkpoint_id_for("run-1", "step-3")
    assert checkpoint_id_for("run-1", "step-3") != checkpoint_id_for("run-1", "step-4")
    assert checkpoint_id_for("run-1", "step-3") != checkpoint_id_for("run-2", "step-3")


def test_saving_the_same_slot_upserts_one_row(db):
    first = db.save_run_checkpoint(run_id="run-1", slot="step-3", state={"n": 1})
    second = db.save_run_checkpoint(run_id="run-1", slot="step-3", state={"n": 2})
    assert first == second
    rows = db.list_run_checkpoints(run_id="run-1")
    assert len(rows) == 1
    assert rows[0]["state"] == {"n": 2}


def test_mark_resumed_counts_and_flags(db):
    checkpoint_id = db.save_run_checkpoint(run_id="run-1", slot="step-3", state={"n": 1})
    assert db.mark_run_checkpoint_resumed(checkpoint_id) is True
    row = db.load_run_checkpoint(checkpoint_id)
    assert row["status"] == "resumed"
    assert row["resume_count"] == 1
    assert db.mark_run_checkpoint_resumed(checkpoint_id) is True
    assert db.load_run_checkpoint(checkpoint_id)["resume_count"] == 2
    assert db.mark_run_checkpoint_resumed("rcp_missing") is False


def test_list_filters_by_session_and_run(db):
    db.save_run_checkpoint(run_id="run-1", slot="a", session_id="s1", state={})
    db.save_run_checkpoint(run_id="run-1", slot="b", session_id="s2", state={})
    db.save_run_checkpoint(run_id="run-2", slot="c", session_id="s1", state={})
    assert len(db.list_run_checkpoints()) == 3
    assert len(db.list_run_checkpoints(run_id="run-1")) == 2
    assert len(db.list_run_checkpoints(session_id="s1")) == 2
    assert len(db.list_run_checkpoints(run_id="run-1", session_id="s1")) == 1


def test_latest_resumable_checkpoint_prefers_the_newest(db):
    db.save_run_checkpoint(run_id="run-1", slot="a", state={})
    db.save_run_checkpoint(run_id="run-1", slot="b", state={})
    latest = db.latest_resumable_checkpoint("run-1")
    assert latest["slot"] == "b"
    db.mark_run_checkpoint_resumed(latest["checkpoint_id"])
    assert db.latest_resumable_checkpoint("run-1")["slot"] == "a"


def test_unknown_checkpoint_loads_as_none(db):
    assert db.load_run_checkpoint("rcp_missing") is None


def test_non_serialisable_state_is_rejected(db):
    with pytest.raises(TypeError):
        db.save_run_checkpoint(run_id="run-1", slot="a", state={"bad": object()})
    assert db.list_run_checkpoints() == []


def test_checkpoint_survives_a_reopen(tmp_path):
    path = tmp_path / "state.db"
    first = open_persistence(profile_scope(home=(path).parent))._bound_store().holder()
    checkpoint_id = first.save_run_checkpoint(run_id="run-1", slot="a", state={"n": 1})
    first.close()

    second = open_persistence(profile_scope(home=(path).parent))._bound_store().holder()
    try:
        row = second.load_run_checkpoint(checkpoint_id)
        assert row is not None
        assert row["state"] == {"n": 1}
    finally:
        second.close()
