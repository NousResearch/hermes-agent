"""Writes every chat makes must not cost more as the store fills up: the writer is held while they run."""

from __future__ import annotations

import json
import time

import pytest

from persistence.sqlite.conversation._store.sessions import (
    create_session, get_session, update_session_tool_names, update_system_prompt)
from persistence.sqlite.housekeeping._settled_results import STATE_KEY, compact_settled_results
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


@pytest.fixture()
def db(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        yield raw_holder(store)


def _steps(db, write) -> int:
    """SQLite instructions *write* runs on the writer connection, in tens."""
    ticks = []
    db._conn.set_progress_handler(lambda: ticks.append(1) and None, 10)
    try:
        write()
    finally:
        db._conn.set_progress_handler(None, 0)
    return len(ticks)


@pytest.mark.parametrize("write", [
    lambda db, n: create_session(db, f"new-{n}", "cli", system_prompt=f"prompt of new-{n}"),
    lambda db, n: update_system_prompt(db, "kept", f"rebuilt {n}"),
    lambda db, n: update_session_tool_names(db, "kept", [f"tool-{n}"]),
], ids=["new chat", "saved prompt", "tools pin"])
def test_a_prompt_write_costs_the_same_however_many_prompts_are_stored(db, write):
    def fill(start, count):
        for n in range(start, start + count):
            create_session(db, f"old-{n}", "cli", system_prompt=f"old prompt {n}")

    create_session(db, "kept", "cli", system_prompt="first")
    fill(0, 5)
    write(db, 0)
    few = _steps(db, lambda: write(db, 1))
    fill(5, 400)
    many = _steps(db, lambda: write(db, 2))
    assert many <= few * 1.5
    # What it replaced is gone, everything still named stays.
    named = db._read_one("SELECT COUNT(DISTINCT h) FROM (SELECT system_prompt_hash h FROM sessions UNION SELECT tool_names FROM sessions)")[0]
    assert db._read_one("SELECT COUNT(*) FROM system_prompts")[0] == named
    assert get_session(db, "old-7")["system_prompt"] == "old prompt 7"


def test_the_hourly_mark_does_not_read_settled_admissions(db):
    create_session(db, "chat", "cli")

    def admit(count, status, outcome=None):
        db._execute_write(lambda conn: conn.executemany(
            "INSERT INTO session_admissions(admission_id,request_id,principal_id,target_session_id,lineage_json,payload_json,"
            "payload_digest,intent,status,outcome,owner_epoch,generation) VALUES(hex(randomblob(16)),hex(randomblob(16)),'p','chat',"
            "'[]','{}','d','queue',?,?,1,1)", [(status, outcome)] * count))

    def mark():
        db._execute_write(lambda conn: conn.execute("DELETE FROM state_meta WHERE key=?", (STATE_KEY,)))
        return _steps(db, lambda: db._execute_write(compact_settled_results))

    for status, outcome in (("queued", None), ("started", None), ("unknown", None), ("terminal", "steering"), ("terminal", "completed")):
        admit(1, status, outcome)
    few = mark()
    admit(2000, "terminal", "completed")
    assert mark() <= few * 1.5
    state = json.loads(db._read_one("SELECT value FROM state_meta WHERE key=?", (STATE_KEY,))[0])
    assert state["waiting"] == dict.fromkeys(["1", "2", "3", "4"])  # every unsettled one, a steer in transfer included
    assert state["marks"][0][0] <= time.time() and state["marks"][0][1] == 2005
