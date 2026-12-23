import sqlite3
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot_memory import Boot, Memory
from hermes_upgrade.routines.sessions_owner_profile import ROUTINE, VARIANTS

DESKTOP, GATEWAY = VARIANTS
ROWS = [("a", None), ("b", " "), ("c", "other"), ("d", "\t"), ("e", ""), ("f", "   "), ("g", "\n")]


def _state(boot: Boot | None) -> PassState:
    return PassState("1.0.2", Mock(spec=HomeView), "state.db", Memory(), Mock(spec=StepContext),
                     Machine.current(), invocation=boot)


def _seed(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, profile_name TEXT)")
    db.executemany("INSERT INTO sessions VALUES (?,?)", ROWS)


def _rows(db: sqlite3.Connection) -> list[tuple]:
    return db.execute("SELECT id, profile_name FROM sessions ORDER BY id").fetchall()


def test_slots() -> None:
    assert ROUTINE == "sessions-owner-profile"
    assert [v.since for v in VARIANTS] == ["0.20.6", "0.22.1"]


def test_gateway_stamps_only_null_and_sqlite_blank_rows(db: sqlite3.Connection) -> None:
    # state-backfills.md sessions-owner-profile step 3: [NULL, ' ', 'other', TAB] in a proven work
    # store. SQLite's one-argument TRIM removes spaces only: a tab or newline is a foreign stamp.
    _seed(db)
    state = _state(Boot(True, "work", "/abs/home"))
    assert GATEWAY.pending(db, state)
    GATEWAY.run(db, state)
    assert _rows(db) == [
        ("a", "work"), ("b", "work"), ("c", "other"), ("d", "\t"), ("e", "work"), ("f", "work"), ("g", "\n"),
    ]
    assert not GATEWAY.pending(db, state)
    before = db.total_changes
    GATEWAY.run(db, state)
    assert db.total_changes == before


@pytest.mark.parametrize("boot", [
    None, Boot(False, "work", "/abs/home"), Boot(True, None, "/abs/home"), Boot(True, "", "/abs/home"),
    Boot(True, "  ", "/abs/home"),
])
def test_no_proved_start_or_no_derivable_owner_writes_nothing(db: sqlite3.Connection, boot) -> None:
    _seed(db)
    state = _state(boot)
    image = db.serialize()
    assert not GATEWAY.pending(db, state)
    GATEWAY.run(db, state)
    assert db.serialize() == image


def test_owner_is_stripped_like_the_tagged_writer(db: sqlite3.Connection) -> None:
    _seed(db)
    GATEWAY.run(db, _state(Boot(True, " work ", "/abs/home")))
    assert _rows(db)[0] == ("a", "work")


def _desktop(owner: str | None, served: bool = False) -> PassState:
    return _state(Boot(served, "gateway", "/abs/home", desktop=owner))


def test_desktop_start_stamps_the_owner_it_serves(db: sqlite3.Connection) -> None:
    # v2026.8.27:hermes_cli/web_routers/sessions.py:706-742: the serving backend's own name, no gateway proof.
    _seed(db)
    state = _desktop("default")
    assert DESKTOP.pending(db, state)
    DESKTOP.run(db, state)
    blank = "default"
    assert [owner for _, owner in _rows(db)] == [blank, blank, "other", "\t", blank, blank, "\n"]
    assert not DESKTOP.pending(db, state)


@pytest.mark.parametrize("served", [False, True])
def test_desktop_variant_without_a_resolved_home_writes_nothing(db: sqlite3.Connection, served) -> None:
    # S02: a gateway start before 0.22.1 never reaches the writer either.
    _seed(db)
    state = _desktop(None, served)
    image = db.serialize()
    for case in (state, _state(None)):
        assert not DESKTOP.pending(db, case)
        DESKTOP.run(db, case)
    assert db.serialize() == image


def test_refused_desktop_update_is_caught_and_rolled_back(db: sqlite3.Connection) -> None:
    # v2026.8.27:hermes_cli/web_routers/sessions.py:735-740: a 500 answer; the start is unaffected.
    _seed(db)
    db.execute("""CREATE TRIGGER refused BEFORE UPDATE OF profile_name ON sessions WHEN old.id = 'e'
                  BEGIN SELECT RAISE(FAIL, 'refused'); END""")
    state = _desktop("default")
    state._slot = ROUTINE
    DESKTOP.run(db, state)
    assert _rows(db) == ROWS
    assert state._caught == {ROUTINE: {"IntegrityError"}}


def test_missing_table_or_column_is_no_work(db: sqlite3.Connection) -> None:
    state = _state(Boot(True, "work", "/abs/home"))
    assert not GATEWAY.pending(db, state)
    GATEWAY.run(db, state)
    db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
    db.execute("INSERT INTO sessions VALUES ('a')")
    assert not GATEWAY.pending(db, state)
    GATEWAY.run(db, state)
    assert db.execute("SELECT * FROM sessions").fetchall() == [("a",)]


def test_refused_update_is_caught_like_the_release_and_rolled_back(db: sqlite3.Connection) -> None:
    # v0.22.1:gateway/session_authority.py:1046-1050 logs the failure and the start continues.
    _seed(db)
    db.execute("""CREATE TRIGGER refused BEFORE UPDATE OF profile_name ON sessions WHEN old.id = 'e'
                  BEGIN SELECT RAISE(FAIL, 'refused'); END""")
    state = _state(Boot(True, "work", "/abs/home"))
    state._slot = ROUTINE
    GATEWAY.run(db, state)
    assert _rows(db) == ROWS
    assert state._caught == {ROUTINE: {"IntegrityError"}}
    assert GATEWAY.pending(db, state)
