"""One independent store per case. Exercise the registered phases, not package internals."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.plan import PLANS
from hermes_upgrade.passes.state_open import VARIANTS
from hermes_upgrade.passes.state_open_memory import Memory, State


@pytest.fixture
def db(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(tmp_path / "case.db", autocommit=True)) as connection:
        yield connection


@pytest.fixture
def state() -> State:
    return PassState("0.23.1", Mock(spec=HomeView), "state.db", Memory(None), Mock(spec=StepContext))


@pytest.fixture
def meta(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE state_meta(key TEXT PRIMARY KEY,value TEXT)")


@pytest.fixture
def search(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE TABLE schema_version(version INTEGER);
        CREATE TABLE state_meta(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, started_at REAL, ended_at REAL,
            parent_session_id TEXT, end_reason TEXT, model_config TEXT, session_key TEXT DEFAULT '',
            rewind_count INTEGER DEFAULT 0, message_count INTEGER DEFAULT 0,
            tool_call_count INTEGER DEFAULT 0);
        CREATE TABLE messages(id INTEGER PRIMARY KEY,session_id TEXT,role TEXT,content TEXT,timestamp REAL,
            tool_name TEXT,tool_calls TEXT,active INTEGER DEFAULT 1,compacted INTEGER DEFAULT 0,
            display_kind TEXT,display_metadata TEXT,_compressed_summary INTEGER DEFAULT 0);
        CREATE INDEX idx_messages_session_id ON messages(session_id);
        CREATE TABLE compression_locks(session_id TEXT PRIMARY KEY, holder TEXT,
            acquired_at REAL, expires_at REAL);
        CREATE TABLE session_turn_leases(conversation_id TEXT PRIMARY KEY, holder TEXT, acquired_at REAL,
            expires_at REAL);
        INSERT INTO sessions(id,source,started_at) VALUES('s','cli',0);
        """)
    _seed_search(db)


@pytest.fixture
def seed_search(db: sqlite3.Connection):
    return lambda *, legacy: _seed_search(db, legacy=legacy)


def _seed_search(db: sqlite3.Connection, *, legacy: bool = False) -> None:
    # v0.23.1:hermes_state_common.py:937-1150,1153-1234. These input triggers
    # deliberately implement the older unconditional insert path, not the writer under test.
    for table, tokenizer in (("messages_fts", ""), ("messages_fts_trigram", ",tokenize='trigram'")):
        tri = table.endswith("trigram")
        cols = "content" if legacy else ("content,tool_name" if tri else "content,tool_name,tool_calls")
        source = "" if legacy else f",content='{table}_src',content_rowid='id'"
        if not legacy:
            if tri:
                db.execute("""CREATE VIEW messages_fts_trigram_src AS
                    SELECT m.id, m.content, m.tool_name FROM messages m JOIN sessions s ON s.id = m.session_id
                    WHERE m.role <> 'tool' AND s.source NOT IN ('cron', 'subagent')
                    AND CASE WHEN json_valid(s.model_config)
                        THEN json_extract(s.model_config, '$._delegate_from') END IS NULL""")
            else:
                db.execute("""CREATE VIEW messages_fts_src AS
                    SELECT id,
                           CASE WHEN role = 'tool'
                                THEN substr(COALESCE(content, ''), 1, 8192)
                                ELSE content END AS content,
                           tool_name, tool_calls
                    FROM messages""")
        db.execute(f"CREATE VIRTUAL TABLE {table} USING fts5({cols}{source}{tokenizer})")
        when = "WHEN new.role <> 'tool'" if tri and not legacy else ""
        db.executescript(f"""
            CREATE TRIGGER {table}_insert AFTER INSERT ON messages {when} BEGIN
                INSERT INTO {table}(rowid,content) VALUES(new.id,new.content);
            END;
            CREATE TRIGGER {table}_delete AFTER DELETE ON messages BEGIN SELECT 1; END;
            CREATE TRIGGER {table}_update AFTER UPDATE OF timestamp ON messages BEGIN SELECT 1; END;
            """)


@pytest.fixture
def exercise(request: pytest.FixtureRequest, db: sqlite3.Connection, state: State):
    # The variant the target's plan selects, not the first registered for the routine.
    routine = request.path.parent.name.replace("_", "-")
    since = next(s.since for s in PLANS[state.target]["state-open"] if s.routine == routine)
    variant = next(v for v in VARIANTS if (v.routine, v.since) == (routine, since))

    def run(connection: sqlite3.Connection, memory: State) -> None:
        if variant.run:
            variant.run(connection, memory)
        else:
            for slot in PLANS[memory.target]["state-open"]:
                if slot.routine == variant.routine:
                    variant.phases[slot.phase](connection, memory)

    def check() -> None:
        predicate = variant.pending
        assert callable(predicate) and predicate(db, state)
        run(db, state)
        again = replace(state, extra=Memory(state.extra.original_version))
        with closing(
            sqlite3.connect(db.execute("PRAGMA database_list").fetchone()[2], autocommit=True)
        ) as reopened:
            assert not predicate(reopened, again)
            before = reopened.serialize()
            run(reopened, again)
            assert before == reopened.serialize()

    return check
