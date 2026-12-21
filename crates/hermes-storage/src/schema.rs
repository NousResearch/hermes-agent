//! Idempotent SQLite schema initialization and forward migrations.
//!
//! The schema version is tracked in a dedicated `schema_version` table rather
//! than `PRAGMA user_version`, keeping migration history inspectable and
//! allowing transactional DDL upgrades.

use hermes_core::{HermesError, HermesResult};
use rusqlite::{Connection, TransactionBehavior, params};

/// Current on-disk SQLite schema version.
pub const SCHEMA_VERSION: i64 = 12;

const PRAGMAS: &str = "
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
";

const MIGRATION_V1: &str = "
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    platform TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    cwd TEXT NOT NULL,
    parent_session_id TEXT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    message_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    reasoning TEXT NULL,
    tool_calls_json TEXT NULL,
    tool_call_id TEXT NULL,
    tool_name TEXT NULL,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    session_id UNINDEXED,
    content,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS session_compressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    before_count INTEGER NOT NULL,
    after_count INTEGER NOT NULL,
    summary_note TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_stops (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    stopped_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(scope, key)
);

CREATE TABLE IF NOT EXISTS cron_jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    schedule TEXT NOT NULL,
    prompt TEXT NOT NULL,
    platform TEXT NOT NULL,
    target TEXT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    next_run_at TEXT NULL,
    last_run_at TEXT NULL,
    last_status TEXT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cron_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES cron_jobs(id) ON DELETE CASCADE,
    started_at TEXT NOT NULL,
    finished_at TEXT NULL,
    status TEXT NOT NULL,
    summary TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
    ON sessions(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_parent
    ON sessions(parent_session_id);
CREATE INDEX IF NOT EXISTS idx_messages_session_seq
    ON messages(session_id, seq, id);
CREATE INDEX IF NOT EXISTS idx_compressions_session
    ON session_compressions(session_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_memories_scope_updated
    ON memories(scope, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_cron_runs_job_started
    ON cron_runs(job_id, started_at DESC, id DESC);

CREATE TRIGGER IF NOT EXISTS messages_fts_after_insert
AFTER INSERT ON messages
BEGIN
    INSERT INTO messages_fts(rowid, session_id, content)
    VALUES (new.id, new.session_id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_after_delete
AFTER DELETE ON messages
BEGIN
    DELETE FROM messages_fts WHERE rowid = old.id;
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_after_update
AFTER UPDATE OF session_id, content ON messages
BEGIN
    DELETE FROM messages_fts WHERE rowid = old.id;
    INSERT INTO messages_fts(rowid, session_id, content)
    VALUES (new.id, new.session_id, new.content);
END;
";

const MIGRATION_V2: &str = "
DROP INDEX IF EXISTS idx_sessions_updated_at;
CREATE INDEX idx_sessions_updated_at
    ON sessions(updated_at DESC, id DESC);
";

const MIGRATION_V3: &str = "
ALTER TABLE cron_jobs ADD COLUMN schedule_generation INTEGER NOT NULL DEFAULT 0;
";

const MIGRATION_V4: &str = "
CREATE TABLE IF NOT EXISTS session_stops (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    stopped_at TEXT NOT NULL
);
";

const MIGRATION_V5: &str = "
CREATE TABLE IF NOT EXISTS webhook_events (
    platform TEXT NOT NULL,
    event_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('processing', 'completed', 'failed')),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (platform, event_id)
);

CREATE INDEX IF NOT EXISTS idx_webhook_events_created_at
    ON webhook_events(created_at);
";

const MIGRATION_V6: &str = "
CREATE INDEX IF NOT EXISTS idx_webhook_events_status_created_at
    ON webhook_events(status, created_at);
";

const MIGRATION_V7: &str = "
ALTER TABLE cron_jobs ADD COLUMN in_flight_until TEXT NULL;
";

const MIGRATION_V8: &str = "
CREATE TABLE IF NOT EXISTS responses (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_responses_session_created
    ON responses(session_id, created_at DESC);
";

const MIGRATION_V9: &str = "
CREATE TABLE IF NOT EXISTS detached_results (
    result_key TEXT PRIMARY KEY,
    session_id TEXT NULL,
    payload_sha256 TEXT NOT NULL,
    recorded_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detached_results_recorded_at
    ON detached_results(recorded_at);
";

const MIGRATION_V10_COLUMN: &str = "
ALTER TABLE messages ADD COLUMN message_uid TEXT NULL;
";

const MIGRATION_V10_BACKFILL: &str = "
UPDATE messages SET message_uid = lower(hex(randomblob(16))) WHERE message_uid IS NULL;
CREATE INDEX IF NOT EXISTS idx_messages_session_uid
    ON messages(session_id, message_uid) WHERE message_uid IS NOT NULL;
";

const MIGRATION_V11_COLUMN: &str = "
ALTER TABLE messages ADD COLUMN display_kind TEXT NULL;
";

const MIGRATION_V12_COLUMNS: [(&str, &str); 3] = [
    (
        "user_id",
        "ALTER TABLE sessions ADD COLUMN user_id TEXT NULL;",
    ),
    (
        "chat_id",
        "ALTER TABLE sessions ADD COLUMN chat_id TEXT NULL;",
    ),
    (
        "chat_type",
        "ALTER TABLE sessions ADD COLUMN chat_type TEXT NULL;",
    ),
];

/// Configure connection-local pragmas and apply pending schema migrations.
///
/// The schema-version check is repeated inside an immediate transaction so two
/// processes opening the same database concurrently cannot both apply a migration.
pub(crate) fn initialize(conn: &mut Connection) -> HermesResult<()> {
    conn.execute_batch(PRAGMAS)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    conn.execute_batch("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY);")
        .map_err(|error| HermesError::Storage(error.to_string()))?;

    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    let current: i64 = tx
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_version",
            [],
            |row| row.get(0),
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;

    if current > SCHEMA_VERSION {
        return Err(HermesError::Storage(format!(
            "database schema version {current} is newer than supported version {SCHEMA_VERSION}"
        )));
    }

    if current < 1 {
        tx.execute_batch(MIGRATION_V1)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![1],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 2 {
        tx.execute_batch(MIGRATION_V2)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![2],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 3 {
        tx.execute_batch(MIGRATION_V3)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![3],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 4 {
        tx.execute_batch(MIGRATION_V4)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![4],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 5 {
        tx.execute_batch(MIGRATION_V5)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![5],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 6 {
        tx.execute_batch(MIGRATION_V6)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![6],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 7 {
        tx.execute_batch(MIGRATION_V7)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![7],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 8 {
        tx.execute_batch(MIGRATION_V8)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![8],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 9 {
        tx.execute_batch(MIGRATION_V9)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![9],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 10 {
        // A database stamped below v10 by a fixture can already carry the
        // column (or omit the table); add and backfill only when messages
        // exists and the column is not present yet.
        if messages_table_exists(&tx)? {
            if !messages_table_has_uid(&tx)? {
                tx.execute_batch(MIGRATION_V10_COLUMN)
                    .map_err(|error| HermesError::Storage(error.to_string()))?;
            }
            tx.execute_batch(MIGRATION_V10_BACKFILL)
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![10],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 11 {
        if messages_table_exists(&tx)? && !messages_table_has_display_kind(&tx)? {
            tx.execute_batch(MIGRATION_V11_COLUMN)
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![11],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 12 {
        migrate_v12(&tx)?;
    }

    tx.commit()
        .map_err(|error| HermesError::Storage(error.to_string()))
}

fn migrate_v12(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    // A database stamped below v12 can contain any subset of these columns;
    // add only the missing ones (or skip everything when sessions is absent).
    if sessions_table_exists(tx)? {
        for (column, migration) in MIGRATION_V12_COLUMNS {
            if !table_has_column(tx, "sessions", column)? {
                tx.execute_batch(migration)
                    .map_err(|error| HermesError::Storage(error.to_string()))?;
            }
        }
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![12],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

fn messages_table_exists(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    sessions_table_named_exists(tx, "messages")
}

fn sessions_table_exists(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    sessions_table_named_exists(tx, "sessions")
}

fn sessions_table_named_exists(tx: &rusqlite::Transaction<'_>, table: &str) -> HermesResult<bool> {
    tx.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1
         )",
        params![table],
        |row| row.get(0),
    )
    .map_err(|error| HermesError::Storage(error.to_string()))
}

fn messages_table_has_uid(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    let mut statement = tx
        .prepare("PRAGMA table_info(messages)")
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    let columns = statement
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    for column in columns {
        if column.map_err(|error| HermesError::Storage(error.to_string()))? == "message_uid" {
            return Ok(true);
        }
    }
    Ok(false)
}

fn messages_table_has_display_kind(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    table_has_column(tx, "messages", "display_kind")
}

fn table_has_column(
    tx: &rusqlite::Transaction<'_>,
    table: &str,
    column: &str,
) -> HermesResult<bool> {
    let mut statement = tx
        .prepare("SELECT name FROM pragma_table_info(?1)")
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    let columns = statement
        .query_map(params![table], |row| row.get::<_, String>(0))
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    for name in columns {
        if name.map_err(|error| HermesError::Storage(error.to_string()))? == column {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn v12_adds_each_missing_origin_column_independently() {
        let cases: &[&[&str]] = &[&["user_id"], &["chat_id", "chat_type"]];
        for existing in cases {
            let mut connection = Connection::open_in_memory().unwrap();
            let extra_columns = existing.iter().fold(String::new(), |mut acc, column| {
                acc.push_str(", ");
                acc.push_str(column);
                acc.push_str(" TEXT NULL");
                acc
            });
            connection
                .execute_batch(&format!(
                    "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                     INSERT INTO schema_version(version) VALUES (11);
                     CREATE TABLE sessions (id TEXT PRIMARY KEY{extra_columns});
                     INSERT INTO sessions(id) VALUES ('kept');"
                ))
                .unwrap();

            initialize(&mut connection).unwrap();
            initialize(&mut connection).unwrap();

            for column in ["user_id", "chat_id", "chat_type"] {
                let count: i64 = connection
                    .query_row(
                        "SELECT COUNT(*) FROM pragma_table_info('sessions') WHERE name = ?1",
                        params![column],
                        |row| row.get(0),
                    )
                    .unwrap();
                assert_eq!(count, 1, "existing columns: {existing:?}");
            }
            let retained: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM sessions WHERE id = 'kept'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(retained, 1);
            let version: i64 = connection
                .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                    row.get(0)
                })
                .unwrap();
            assert_eq!(version, SCHEMA_VERSION);
        }
    }
}
