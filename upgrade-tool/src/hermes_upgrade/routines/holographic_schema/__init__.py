import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.holographic_open_memory import State

ROUTINE = "holographic-schema"
# v0.21.6:plugins/memory/holographic/store.py:12-70, in tagged order.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    fact_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    content         TEXT NOT NULL UNIQUE,
    category        TEXT DEFAULT 'general',
    tags            TEXT DEFAULT '',
    trust_score     REAL DEFAULT 0.5,
    retrieval_count INTEGER DEFAULT 0,
    helpful_count   INTEGER DEFAULT 0,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    hrr_vector      BLOB
);
CREATE TABLE IF NOT EXISTS entities (
    entity_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    entity_type TEXT DEFAULT 'unknown',
    aliases     TEXT DEFAULT '',
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS fact_entities (
    fact_id   INTEGER REFERENCES facts(fact_id),
    entity_id INTEGER REFERENCES entities(entity_id),
    PRIMARY KEY (fact_id, entity_id)
);

CREATE INDEX IF NOT EXISTS idx_facts_trust    ON facts(trust_score DESC);
CREATE INDEX IF NOT EXISTS idx_facts_category ON facts(category);
CREATE INDEX IF NOT EXISTS idx_entities_name  ON entities(name);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts
    USING fts5(content, tags, content=facts, content_rowid=fact_id);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, content, tags)
        VALUES (new.fact_id, new.content, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content, tags)
        VALUES ('delete', old.fact_id, old.content, old.tags);
END;

CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, content, tags)
        VALUES ('delete', old.fact_id, old.content, old.tags);
    INSERT INTO facts_fts(rowid, content, tags)
        VALUES (new.fact_id, new.content, new.tags);
END;

CREATE TABLE IF NOT EXISTS memory_banks (
    bank_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    bank_name  TEXT NOT NULL UNIQUE,
    vector     BLOB NOT NULL,
    dim        INTEGER NOT NULL,
    fact_count INTEGER DEFAULT 0,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""
_KINDS = {
    "table": {"facts", "entities", "fact_entities", "memory_banks", "facts_fts"},
    "index": {"idx_facts_trust", "idx_facts_category", "idx_entities_name"},
    "trigger": {"facts_ai", "facts_ad", "facts_au"},
}



# Original: detection checks declaration names and kinds, not vector contents.
def pending(db: sqlite3.Connection, state: State) -> bool:
    objects = {("table" if kind == "view" else kind, name.lower())
               for kind, name in db.execute("SELECT type,name FROM sqlite_schema")}
    columns = sqlitex.columns(db, "facts")
    names = {name.lower() for name in columns} if state.target == "0.21.6" else columns
    return "hrr_vector" not in names or any(
        (kind, name) not in objects for kind, expected in _KINDS.items() for name in expected
    )


# Copied from hermes-agent v0.21.6 plugins/memory/holographic/store.py:126-134; changes: DDL only.
def run(db: sqlite3.Connection, state: State) -> None:
    for statement in sqlitex.statements(_SCHEMA):
        try:
            db.execute(statement)
        except sqlite3.Error:
            name = statement.split('IF NOT EXISTS ', 1)[1].split()[0]
            state.stop(ROUTINE, f"{state.key}: could not declare {name}.")
    try:
        columns = sqlitex.columns(db, "facts")
        names = {name.lower() for name in columns} if state.target == "0.21.6" else columns
        if "hrr_vector" not in names:
            db.execute("ALTER TABLE facts ADD COLUMN hrr_vector BLOB")
    except sqlite3.Error:
        state.stop(ROUTINE, f"{state.key}: could not declare facts.hrr_vector.")


VARIANTS = (Variant(ROUTINE, "0.20.0", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
