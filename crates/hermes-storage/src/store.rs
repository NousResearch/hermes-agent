//! Thread-safe SQLite-backed persistence for sessions, memories, and cron state.
//!
//! [`StateStore`] serializes access to a single `rusqlite::Connection` behind a
//! mutex. All compound mutations run in SQLite transactions and all reads use
//! parameterized statements.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use chrono::{DateTime, SecondsFormat, Utc};
use hermes_core::{
    HermesError, HermesResult, MemoryConfig, Message, Role, SessionId, SessionMetadata, TokenUsage,
};
use rusqlite::types::Type;
use rusqlite::{Connection, OptionalExtension, Row, TransactionBehavior, params};
use serde::de::DeserializeOwned;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::models::{
    CompressionRecord, CronJobRecord, CronRunRecord, MemoryEntry, MemoryScope, MessagePage,
    SearchHit, SessionStop,
};
use crate::schema;

const SESSION_COLUMNS: &str = "id, title, platform, provider, model, cwd, parent_session_id, \
    input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens, \
    message_count, created_at, updated_at";

const MEMORY_COLUMNS: &str = "id, scope, key, content, tags_json, updated_at";

const CRON_JOB_COLUMNS: &str = "id, name, schedule, prompt, platform, target, enabled, \
    next_run_at, last_run_at, last_status, created_at";

const CRON_RUN_COLUMNS: &str = "id, job_id, started_at, finished_at, status, summary";

const COMPRESSION_COLUMNS: &str =
    "id, session_id, before_count, after_count, summary_note, created_at";

const WEBHOOK_EVENT_PRUNE_LIMIT: usize = 1_000;
const WEBHOOK_EVENT_MAX_ROWS: i64 = 100_000;
const WEBHOOK_EVENT_MAX_ROWS_PER_PLATFORM: i64 = 25_000;
const MAX_WEBHOOK_PLATFORM_BYTES: usize = 64;
const MAX_WEBHOOK_EVENT_ID_BYTES: usize = 256;

/// Terminal state for a claimed webhook event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebhookEventStatus {
    /// The agent turn completed successfully.
    Completed,
    /// Processing started but did not complete; retries remain suppressed.
    Failed,
}

impl WebhookEventStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }
}

/// Result of atomically claiming a provider webhook event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebhookEventClaim {
    /// This caller owns the new `processing` row.
    Claimed,
    /// A processing, completed, or failed row already exists.
    Duplicate,
    /// The ledger remains at its row cap after bounded eviction of non-processing rows.
    CapacityExceeded,
}

/// Internal conversion error attached to `rusqlite` column failures.
#[derive(Debug, thiserror::Error)]
enum StorageErr {
    /// A role or scope discriminator contained an unsupported value.
    #[error("invalid {kind} value `{value}`")]
    InvalidEnum {
        /// Kind of discriminator being parsed.
        kind: &'static str,
        /// Unsupported database value.
        value: String,
    },
    /// A JSON column could not be decoded.
    #[error("invalid JSON at column {column}: {source}")]
    Json {
        /// Zero-based column index.
        column: usize,
        /// Underlying JSON parse failure.
        #[source]
        source: serde_json::Error,
    },
    /// A timestamp column could not be decoded.
    #[error("invalid timestamp at column {column}: {source}")]
    Timestamp {
        /// Zero-based column index.
        column: usize,
        /// Underlying RFC 3339 parse failure.
        #[source]
        source: chrono::ParseError,
    },
    /// A non-negative integer column was negative or too large for its target.
    #[error("integer at column {column} is outside the supported range: {value}")]
    IntegerRange {
        /// Zero-based column index.
        column: usize,
        /// Rejected database value.
        value: String,
    },
    /// A write value cannot be represented by SQLite's signed 64-bit integers.
    #[error("integer exceeds the SQLite INTEGER range")]
    IntegerOverflow,
}

/// Conversion extension for `rusqlite` results.
trait StorageResultExt<T> {
    /// Convert a `rusqlite` result into the workspace error taxonomy.
    fn storage(self) -> HermesResult<T>;
}

impl<T> StorageResultExt<T> for rusqlite::Result<T> {
    fn storage(self) -> HermesResult<T> {
        self.map_err(|error| HermesError::Storage(error.to_string()))
    }
}

/// A thread-safe SQLite state store shared by the agent runtime and scheduler.
pub struct StateStore {
    connection: Mutex<Connection>,
    memory_enabled: AtomicBool,
    memory_max_entries: AtomicUsize,
}

impl std::fmt::Debug for StateStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("StateStore").finish_non_exhaustive()
    }
}

impl StateStore {
    /// Open or create a SQLite state store at `path`.
    ///
    /// Missing parent directories are created. The database path itself must
    /// not be a symbolic link. Newly created database files receive owner-only
    /// (`0600`) permissions on Unix.
    pub fn open(path: &Path) -> HermesResult<Self> {
        let existed = match fs::symlink_metadata(path) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "refusing symlink state database: {}",
                        path.display()
                    )));
                }
                true
            }
            Err(error) if error.kind() == ErrorKind::NotFound => false,
            Err(error) => return Err(error.into()),
        };

        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }

        let mut connection = Connection::open(path).storage()?;
        if !existed {
            set_private_file_mode(path)?;
        }
        schema::initialize(&mut connection)?;
        debug!(path = %path.display(), "opened Hermes state store");
        Ok(Self {
            connection: Mutex::new(connection),
            memory_enabled: AtomicBool::new(true),
            memory_max_entries: AtomicUsize::new(MemoryConfig::default().max_entries),
        })
    }

    /// Open an ephemeral in-memory state store, primarily for tests and tools.
    pub fn open_in_memory() -> HermesResult<Self> {
        let mut connection = Connection::open_in_memory().storage()?;
        schema::initialize(&mut connection)?;
        debug!("opened in-memory Hermes state store");
        Ok(Self {
            connection: Mutex::new(connection),
            memory_enabled: AtomicBool::new(true),
            memory_max_entries: AtomicUsize::new(MemoryConfig::default().max_entries),
        })
    }

    /// Apply the memory tool policy inherited from the agent configuration.
    pub fn set_memory_policy(&self, enabled: bool, max_entries: usize) {
        self.memory_enabled.store(enabled, Ordering::Release);
        self.memory_max_entries
            .store(max_entries, Ordering::Release);
    }

    /// Return whether memory tool operations are enabled.
    #[must_use]
    pub fn memory_enabled(&self) -> bool {
        self.memory_enabled.load(Ordering::Acquire)
    }

    /// Return the maximum number of memory entries accepted by the tool.
    #[must_use]
    pub fn memory_max_entries(&self) -> usize {
        self.memory_max_entries.load(Ordering::Acquire)
    }

    /// Verify that SQLite can execute a read query on the live connection.
    pub fn check_ready(&self) -> HermesResult<()> {
        let connection = self.lock()?;
        connection
            .query_row("SELECT 1", [], |row| row.get::<_, i64>(0))
            .storage()?;
        Ok(())
    }

    /// Atomically claim a webhook event, pruning a bounded number of expired
    /// terminal (`completed` or `failed`) rows.
    ///
    /// Existing `processing`, `completed`, and `failed` rows are all treated as
    /// duplicates while retained. Expired `completed` and `failed` rows older
    /// than `ttl_secs` are pruned in bounded batches (up to
    /// `WEBHOOK_EVENT_PRUNE_LIMIT` per call). Unexpired rows and active
    /// `processing` rows are never evicted; if the table remains at the global
    /// cap or the platform remains at its per-platform quota after pruning
    /// expired rows, returns [`WebhookEventClaim::CapacityExceeded`] without
    /// inserting a new row or dropping any existing entry.
    pub fn claim_webhook_event(
        &self,
        platform: &str,
        event_id: &str,
        now_secs: i64,
        ttl_secs: i64,
    ) -> HermesResult<WebhookEventClaim> {
        self.claim_webhook_event_with_caps(
            platform,
            event_id,
            now_secs,
            ttl_secs,
            WEBHOOK_EVENT_MAX_ROWS,
            WEBHOOK_EVENT_MAX_ROWS_PER_PLATFORM,
        )
    }

    #[cfg(test)]
    pub(crate) fn claim_webhook_event_with_cap(
        &self,
        platform: &str,
        event_id: &str,
        now_secs: i64,
        ttl_secs: i64,
        max_rows: i64,
    ) -> HermesResult<WebhookEventClaim> {
        self.claim_webhook_event_with_caps(
            platform, event_id, now_secs, ttl_secs, max_rows, max_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn claim_webhook_event_with_caps(
        &self,
        platform: &str,
        event_id: &str,
        now_secs: i64,
        ttl_secs: i64,
        max_rows: i64,
        max_rows_per_platform: i64,
    ) -> HermesResult<WebhookEventClaim> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        let prune_limit = usize_to_i64(WEBHOOK_EVENT_PRUNE_LIMIT)?;
        let cutoff = now_secs.saturating_sub(ttl_secs.max(0));
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        transaction
            .execute(
                "DELETE FROM webhook_events WHERE rowid IN (
                     SELECT rowid FROM webhook_events
                     WHERE status IN ('completed', 'failed') AND created_at < ?1
                     ORDER BY created_at ASC, rowid ASC
                     LIMIT ?2
                 )",
                params![cutoff, prune_limit],
            )
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM webhook_events WHERE platform = ?1 AND event_id = ?2
                 )",
                params![platform, event_id],
                |row| row.get(0),
            )
            .storage()?;
        if exists {
            transaction.commit().storage()?;
            return Ok(WebhookEventClaim::Duplicate);
        }
        let count: i64 = transaction
            .query_row("SELECT COUNT(*) FROM webhook_events", [], |row| row.get(0))
            .storage()?;
        if count >= max_rows {
            transaction.commit().storage()?;
            return Ok(WebhookEventClaim::CapacityExceeded);
        }
        let effective_platform_cap = max_rows_per_platform.min(max_rows);
        let mut platform_count: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM webhook_events WHERE platform = ?1",
                params![platform],
                |row| row.get(0),
            )
            .storage()?;
        if platform_count >= effective_platform_cap {
            let pruned_platform = transaction
                .execute(
                    "DELETE FROM webhook_events WHERE rowid IN (
                         SELECT rowid FROM webhook_events
                         WHERE platform = ?1
                           AND status IN ('completed', 'failed')
                           AND created_at < ?2
                         ORDER BY created_at ASC, rowid ASC
                         LIMIT ?3
                     )",
                    params![platform, cutoff, prune_limit],
                )
                .storage()?;
            if pruned_platform > 0 {
                platform_count = transaction
                    .query_row(
                        "SELECT COUNT(*) FROM webhook_events WHERE platform = ?1",
                        params![platform],
                        |row| row.get(0),
                    )
                    .storage()?;
            }
            if platform_count >= effective_platform_cap {
                transaction.commit().storage()?;
                return Ok(WebhookEventClaim::CapacityExceeded);
            }
        }
        let inserted = transaction
            .execute(
                "INSERT OR IGNORE INTO webhook_events (
                     platform, event_id, status, created_at, updated_at
                 ) VALUES (?1, ?2, 'processing', ?3, ?3)",
                params![platform, event_id, now_secs],
            )
            .storage()?;
        transaction.commit().storage()?;
        if inserted == 0 {
            Ok(WebhookEventClaim::Duplicate)
        } else {
            Ok(WebhookEventClaim::Claimed)
        }
    }

    /// Record the terminal state of a currently processing webhook event.
    ///
    /// Returns `false` when the claim no longer exists or is no longer processing.
    pub fn finish_webhook_event(
        &self,
        platform: &str,
        event_id: &str,
        status: WebhookEventStatus,
        now_secs: i64,
    ) -> HermesResult<bool> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE webhook_events SET status = ?3, updated_at = ?4
                 WHERE platform = ?1 AND event_id = ?2 AND status = 'processing'",
                params![platform, event_id, status.as_str(), now_secs],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Mark stale processing webhook claims as failed after a process crash.
    ///
    /// At most `WEBHOOK_EVENT_PRUNE_LIMIT` rows are reclaimed per call. Terminal
    /// failure rows continue to suppress unsafe replay and remain eligible for
    /// normal TTL pruning and capacity eviction.
    pub fn reclaim_stale_processing_webhook_events(
        &self,
        now_secs: i64,
        stale_after_secs: i64,
    ) -> HermesResult<usize> {
        let cutoff = now_secs.saturating_sub(stale_after_secs.max(0));
        let prune_limit = usize_to_i64(WEBHOOK_EVENT_PRUNE_LIMIT)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE webhook_events SET status = 'failed', updated_at = ?2
                 WHERE rowid IN (
                     SELECT rowid FROM webhook_events
                     WHERE status = 'processing' AND created_at < ?1
                     ORDER BY created_at ASC, rowid ASC
                     LIMIT ?3
                 )",
                params![cutoff, now_secs, prune_limit],
            )
            .storage()?;
        Ok(changed)
    }

    /// Release an unstarted processing claim so an admission retry can proceed.
    ///
    /// Completed and failed events are deliberately left untouched.
    pub fn release_webhook_event(&self, platform: &str, event_id: &str) -> HermesResult<bool> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM webhook_events
                 WHERE platform = ?1 AND event_id = ?2 AND status = 'processing'",
                params![platform, event_id],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Return the connection's active `PRAGMA synchronous` integer mode (`2` = `FULL`).
    #[cfg(test)]
    pub(crate) fn synchronous_mode(&self) -> HermesResult<i64> {
        let connection = self.lock()?;
        connection
            .query_row("PRAGMA synchronous", [], |row| row.get::<_, i64>(0))
            .storage()
    }

    /// Deliberately poison the connection lock to test readiness failure responses.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn poison_lock_for_test(&self) {
        let _guard = match self.connection.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        panic!("poisoning StateStore lock for readiness testing");
    }

    /// Inspect a webhook replay-ledger row's status without mutating it.
    ///
    /// # Errors
    ///
    /// Returns an error if the database lock is poisoned or the query fails.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn webhook_event_status_for_test(
        &self,
        platform: &str,
        event_id: &str,
    ) -> HermesResult<Option<String>> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT status FROM webhook_events WHERE platform = ?1 AND event_id = ?2",
                params![platform, event_id],
                |row| row.get(0),
            )
            .optional()
            .storage()
    }

    /// Count webhook replay-ledger rows with a given status.
    ///
    /// # Errors
    ///
    /// Returns an error if the database lock is poisoned or the query fails.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn count_webhook_events_by_status_for_test(&self, status: &str) -> HermesResult<i64> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT COUNT(*) FROM webhook_events WHERE status = ?1",
                params![status],
                |row| row.get(0),
            )
            .storage()
    }

    /// Persist a new session record.
    pub fn create_session(&self, meta: &SessionMetadata) -> HermesResult<()> {
        let input_tokens = u64_to_i64(meta.usage.input_tokens)?;
        let output_tokens = u64_to_i64(meta.usage.output_tokens)?;
        let cache_read_tokens = u64_to_i64(meta.usage.cache_read_tokens)?;
        let cache_write_tokens = u64_to_i64(meta.usage.cache_write_tokens)?;
        let reasoning_tokens = u64_to_i64(meta.usage.reasoning_tokens)?;
        let message_count = usize_to_i64(meta.message_count)?;
        let parent_session_id = meta.parent_session_id.as_ref().map(SessionId::as_str);
        let created_at = encode_time(meta.created_at);
        let updated_at = encode_time(meta.updated_at);

        let connection = self.lock()?;
        connection
            .execute(
                "INSERT INTO sessions (
                    id, title, platform, provider, model, cwd, parent_session_id,
                    input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
                    reasoning_tokens, message_count, created_at, updated_at
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15
                )",
                params![
                    meta.id.as_str(),
                    meta.title,
                    meta.platform,
                    meta.provider,
                    meta.model,
                    meta.cwd,
                    parent_session_id,
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_write_tokens,
                    reasoning_tokens,
                    message_count,
                    created_at,
                    updated_at,
                ],
            )
            .storage()?;
        Ok(())
    }

    /// Look up a session by ID.
    pub fn get_session(&self, id: &SessionId) -> HermesResult<Option<SessionMetadata>> {
        let connection = self.lock()?;
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        connection
            .query_row(&query, params![id.as_str()], session_from_row)
            .optional()
            .storage()
    }

    /// Build the root-session recency query.
    ///
    /// Unary `+` suppresses `idx_sessions_parent` so SQLite scans
    /// `idx_sessions_updated_at` in `(updated_at DESC, id DESC)` order instead
    /// of materializing a temporary sort B-tree across every root row.
    pub(crate) fn list_sessions_query() -> String {
        format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE +parent_session_id IS NULL \
             ORDER BY updated_at DESC, id DESC LIMIT ?1 OFFSET ?2"
        )
    }

    /// List root sessions in most-recently-updated order for user-facing discovery.
    ///
    /// Delegated workers retain their own durable lineage and remain available through
    /// [`StateStore::get_session`] and [`StateStore::list_child_sessions`], but their
    /// activity never occupies a picker row or displaces a root conversation.
    pub fn list_sessions(&self, limit: usize, offset: usize) -> HermesResult<Vec<SessionMetadata>> {
        let limit = usize_to_i64(limit)?;
        let offset = usize_to_i64(offset)?;
        let connection = self.lock()?;
        let query = Self::list_sessions_query();
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![limit, offset], session_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// List direct child sessions for a parent session.
    pub fn list_child_sessions(&self, parent: &SessionId) -> HermesResult<Vec<SessionMetadata>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE parent_session_id = ?1 ORDER BY created_at ASC, id ASC"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![parent.as_str()], session_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Commit a first-write-wins stop marker for one existing parent session.
    ///
    /// The insert and read share one immediate transaction. Repeated stops keep
    /// the original reason and timestamp, and this method never changes the
    /// session's transcript revision (`updated_at`).
    pub fn stop_session(&self, id: &SessionId, reason: &str) -> HermesResult<SessionStop> {
        let reason = reason.trim();
        if reason.is_empty() {
            return Err(HermesError::Validation(
                "session stop reason must not be empty".to_owned(),
            ));
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {id}")));
        }
        transaction
            .execute(
                "INSERT INTO session_stops (session_id, reason, stopped_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(session_id) DO NOTHING",
                params![id.as_str(), reason, encode_time(Utc::now())],
            )
            .storage()?;
        let stop = transaction
            .query_row(
                "SELECT session_id, reason, stopped_at FROM session_stops WHERE session_id = ?1",
                params![id.as_str()],
                session_stop_from_row,
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(stop)
    }

    /// Read the durable stop marker for a session, if one is present.
    pub fn session_stop(&self, id: &SessionId) -> HermesResult<Option<SessionStop>> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT session_id, reason, stopped_at FROM session_stops WHERE session_id = ?1",
                params![id.as_str()],
                session_stop_from_row,
            )
            .optional()
            .storage()
    }

    /// Clear a stop only when an explicit new turn is admitted.
    ///
    /// Returns whether a marker was removed. Existing delegation cancellation
    /// tokens are independent of this admission reset and remain cancelled.
    pub fn clear_session_stop(&self, id: &SessionId) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM session_stops WHERE session_id = ?1",
                params![id.as_str()],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Rename a session, returning `false` when no matching session exists.
    pub fn rename_session(&self, id: &SessionId, title: &str) -> HermesResult<bool> {
        let updated_at = encode_time(Utc::now());
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions SET title = ?2, updated_at = ?3 WHERE id = ?1",
                params![id.as_str(), title, updated_at],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Replace a session's cumulative token usage and message count.
    pub fn update_session_usage(
        &self,
        id: &SessionId,
        usage: TokenUsage,
        message_count: usize,
    ) -> HermesResult<()> {
        let input_tokens = u64_to_i64(usage.input_tokens)?;
        let output_tokens = u64_to_i64(usage.output_tokens)?;
        let cache_read_tokens = u64_to_i64(usage.cache_read_tokens)?;
        let cache_write_tokens = u64_to_i64(usage.cache_write_tokens)?;
        let reasoning_tokens = u64_to_i64(usage.reasoning_tokens)?;
        let message_count = usize_to_i64(message_count)?;
        let updated_at = encode_time(Utc::now());
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions SET input_tokens = ?2, output_tokens = ?3, \
                 cache_read_tokens = ?4, cache_write_tokens = ?5, reasoning_tokens = ?6, \
                 message_count = ?7, updated_at = ?8 WHERE id = ?1",
                params![
                    id.as_str(),
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_write_tokens,
                    reasoning_tokens,
                    message_count,
                    updated_at,
                ],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {id}")));
        }
        Ok(())
    }

    /// Delete a session and all cascaded messages, FTS rows, and compressions.
    pub fn delete_session(&self, id: &SessionId) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute("DELETE FROM sessions WHERE id = ?1", params![id.as_str()])
            .storage()?;
        Ok(changed > 0)
    }

    /// Append a message to a session and return its SQLite row ID.
    pub fn append_message(&self, session_id: &SessionId, msg: &Message) -> HermesResult<i64> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }

        let next_seq: i64 = transaction
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        let tool_calls_json = if msg.tool_calls.is_empty() {
            None
        } else {
            Some(serde_json::to_string(&msg.tool_calls)?)
        };
        let created_at = encode_time(msg.created_at);
        transaction
            .execute(
                "INSERT INTO messages (
                    session_id, seq, role, content, reasoning, tool_calls_json,
                    tool_call_id, tool_name, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    session_id.as_str(),
                    next_seq,
                    role_to_str(msg.role),
                    msg.content,
                    msg.reasoning,
                    tool_calls_json,
                    msg.tool_call_id,
                    msg.name,
                    created_at,
                ],
            )
            .storage()?;
        let row_id = transaction.last_insert_rowid();
        let updated_at = encode_time(Utc::now());
        transaction
            .execute(
                "UPDATE sessions SET message_count = message_count + 1, updated_at = ?2 \
                 WHERE id = ?1",
                params![session_id.as_str(), updated_at],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(row_id)
    }

    /// Load all messages for a session in transcript order.
    pub fn load_messages(&self, session_id: &SessionId) -> HermesResult<Vec<Message>> {
        let connection = self.lock()?;
        load_connection_messages(&connection, session_id)
    }

    /// Load at most `limit` messages for `session_id` in ascending `(seq, id)` order.
    ///
    /// When `after_seq` is `Some(cursor)`, only rows with `seq > cursor` are returned.
    /// Probes `limit + 1` rows through `idx_messages_session_seq` so `has_more` is
    /// exact without a separate `COUNT(*)` query.
    pub fn load_messages_page(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
    ) -> HermesResult<MessagePage> {
        self.load_messages_page_inner(session_id, after_seq, offset, limit, None)
    }

    /// Like [`StateStore::load_messages_page`], stopping early once cumulative
    /// serialized payload bytes would exceed `max_bytes` (always retaining at
    /// least one row when available so cursor pagination makes forward progress).
    pub fn load_messages_page_bounded(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
        max_bytes: usize,
    ) -> HermesResult<MessagePage> {
        self.load_messages_page_inner(session_id, after_seq, offset, limit, Some(max_bytes))
    }

    fn load_messages_page_inner(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
        max_bytes: Option<usize>,
    ) -> HermesResult<MessagePage> {
        let cursor = after_seq.unwrap_or(i64::MIN);
        let offset = usize_to_i64(offset)?;
        let fetch_limit = usize_to_i64(limit.saturating_add(1))?;
        let connection = self.lock()?;
        let mut statement = connection
            .prepare(
                "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                        tool_name, created_at, seq
                 FROM messages
                 WHERE session_id = ?1 AND seq > ?2
                 ORDER BY seq ASC, id ASC
                 LIMIT ?3 OFFSET ?4",
            )
            .storage()?;
        let rows = statement
            .query_map(
                params![session_id.as_str(), cursor, fetch_limit, offset],
                |row| Ok((message_from_row(row)?, row.get::<_, i64>(7)?)),
            )
            .storage()?;
        let mut messages = Vec::new();
        let mut has_more = false;
        let mut next_after_seq = None;
        let mut used_bytes = 0_usize;
        for row in rows {
            let (message, seq) = row.storage()?;
            if messages.len() >= limit {
                has_more = true;
                break;
            }
            let message_bytes = approx_message_bytes(&message);
            if let Some(budget) = max_bytes
                && !messages.is_empty()
                && used_bytes.saturating_add(message_bytes) > budget
            {
                has_more = true;
                break;
            }
            used_bytes = used_bytes.saturating_add(message_bytes);
            next_after_seq = Some(seq);
            messages.push(message);
        }
        Ok(MessagePage {
            messages,
            has_more,
            next_after_seq,
        })
    }

    /// Atomically replace a transcript with a compressed set of messages.
    ///
    /// The previous rows and FTS entries are removed transactionally, the new
    /// messages are inserted, a compression audit row is recorded, and the
    /// session's message count and update timestamp are refreshed.
    pub fn replace_messages_compressed(
        &self,
        session_id: &SessionId,
        messages: &[Message],
        summary_note: &str,
    ) -> HermesResult<()> {
        self.replace_messages_compressed_inner(session_id, messages, summary_note, None)
            .map(|_| ())
    }

    /// Replace a transcript only while it still equals `expected_messages`.
    ///
    /// The comparison and replacement share one immediate transaction. `false`
    /// means another writer committed first, so no rows or audit records are
    /// changed. Comparing complete message values is deliberate: a compression
    /// summary can be merged into a retained tail message without inventing a
    /// separate stable message identity for Rust's UID-less transcript model.
    pub fn replace_messages_compressed_if_unchanged(
        &self,
        session_id: &SessionId,
        expected_messages: &[Message],
        messages: &[Message],
        summary_note: &str,
    ) -> HermesResult<bool> {
        self.replace_messages_compressed_inner(
            session_id,
            messages,
            summary_note,
            Some(expected_messages),
        )
    }

    fn replace_messages_compressed_inner(
        &self,
        session_id: &SessionId,
        messages: &[Message],
        summary_note: &str,
        expected_messages: Option<&[Message]>,
    ) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }

        let before_count = if let Some(expected) = expected_messages {
            let current = load_connection_messages(&transaction, session_id)?;
            if current != expected {
                return Ok(false);
            }
            current.len()
        } else {
            let count: i64 = transaction
                .query_row(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                    params![session_id.as_str()],
                    |row| row.get(0),
                )
                .storage()?;
            count_to_usize(count)?
        };
        transaction
            .execute(
                "DELETE FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
            )
            .storage()?;

        for (index, message) in messages.iter().enumerate() {
            let next_index = index
                .checked_add(1)
                .ok_or_else(|| HermesError::Validation("message sequence overflow".to_owned()))?;
            let seq = usize_to_i64(next_index)?;
            let tool_calls_json = if message.tool_calls.is_empty() {
                None
            } else {
                Some(serde_json::to_string(&message.tool_calls)?)
            };
            let created_at = encode_time(message.created_at);
            transaction
                .execute(
                    "INSERT INTO messages (
                        session_id, seq, role, content, reasoning, tool_calls_json,
                        tool_call_id, tool_name, created_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                    params![
                        session_id.as_str(),
                        seq,
                        role_to_str(message.role),
                        message.content,
                        message.reasoning,
                        tool_calls_json,
                        message.tool_call_id,
                        message.name,
                        created_at,
                    ],
                )
                .storage()?;
        }

        let after_count = messages.len();
        let now = encode_time(Utc::now());
        transaction
            .execute(
                "INSERT INTO session_compressions (
                    session_id, before_count, after_count, summary_note, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    session_id.as_str(),
                    usize_to_i64(before_count)?,
                    usize_to_i64(after_count)?,
                    summary_note,
                    now,
                ],
            )
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![session_id.as_str(), usize_to_i64(after_count)?, now,],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        transaction.commit().storage()?;
        Ok(true)
    }

    /// List compression audit records for a session, newest first.
    pub fn list_compressions(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Vec<CompressionRecord>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {COMPRESSION_COLUMNS} FROM session_compressions \
             WHERE session_id = ?1 ORDER BY id DESC"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![session_id.as_str()], compression_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Search root-session message content using FTS5 with a LIKE fallback.
    ///
    /// Child-worker transcripts are excluded in both query paths. Query text is
    /// reduced to quoted alphanumeric tokens before being passed to FTS5, so
    /// punctuation and other operator-looking input cannot produce
    /// a malformed MATCH expression. If no tokens remain, a literal LIKE lookup
    /// is used instead.
    pub fn search_sessions(&self, query: &str, limit: usize) -> HermesResult<Vec<SearchHit>> {
        self.search_sessions_inner(None, query, limit)
    }

    /// Search a single session's transcript using SQLite FTS5, falling back to a
    /// literal LIKE lookup when no searchable tokens remain.
    ///
    /// Filtering occurs inside SQL prior to `LIMIT` so matches in other sessions
    /// are neither exposed nor able to crowd out the caller's own results.
    pub fn search_session(
        &self,
        session_id: &SessionId,
        query: &str,
        limit: usize,
    ) -> HermesResult<Vec<SearchHit>> {
        self.search_sessions_inner(Some(session_id), query, limit)
    }

    fn search_sessions_inner(
        &self,
        session_filter: Option<&SessionId>,
        query: &str,
        limit: usize,
    ) -> HermesResult<Vec<SearchHit>> {
        let query = query.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let limit = usize_to_i64(limit)?;
        let scoped_id = session_filter.map(SessionId::as_str);
        if let Some(fts_query) = sanitize_fts_query(query) {
            let connection = self.lock()?;
            let mut statement = connection
                .prepare(
                    "SELECT m.session_id, s.title,
                            snippet(messages_fts, 1, '', '', '...', 16),
                            bm25(messages_fts)
                     FROM messages_fts
                     JOIN messages m ON m.id = messages_fts.rowid
                     JOIN sessions s ON s.id = m.session_id
                     WHERE messages_fts MATCH ?1
                       AND ((?2 IS NULL AND s.parent_session_id IS NULL) OR m.session_id = ?2)
                     ORDER BY bm25(messages_fts), m.id
                     LIMIT ?3",
                )
                .storage()?;
            let rows = statement
                .query_map(params![fts_query, scoped_id, limit], search_hit_from_row)
                .storage()?;
            return rows.collect::<rusqlite::Result<Vec<_>>>().storage();
        }

        debug!(
            query,
            "FTS query had no searchable tokens; using LIKE fallback"
        );
        let escaped = escape_like(query);
        let pattern = format!("%{escaped}%");
        let connection = self.lock()?;
        let mut statement = connection
            .prepare(
                "SELECT m.session_id, s.title, m.content, 0.0
                 FROM messages m
                 JOIN sessions s ON s.id = m.session_id
                 WHERE m.content LIKE ?1 ESCAPE '\\'
                   AND ((?2 IS NULL AND s.parent_session_id IS NULL) OR m.session_id = ?2)
                 ORDER BY m.id DESC
                 LIMIT ?3",
            )
            .storage()?;
        let rows = statement
            .query_map(params![pattern, scoped_id, limit], search_hit_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Insert or update a memory entry, returning its canonical stored form.
    pub fn upsert_memory(
        &self,
        scope: MemoryScope,
        key: &str,
        content: &str,
        tags: &[String],
    ) -> HermesResult<MemoryEntry> {
        self.upsert_memory_inner(scope, key, content, tags, None)
    }

    /// Insert or update a memory entry while enforcing `max_entries` atomically
    /// inside an `IMMEDIATE` transaction for brand-new `(scope, key)` pairs.
    ///
    /// Updating an already-stored `(scope, key)` remains permitted even when the
    /// table is at capacity.
    pub fn upsert_memory_bounded(
        &self,
        scope: MemoryScope,
        key: &str,
        content: &str,
        tags: &[String],
        max_entries: usize,
    ) -> HermesResult<MemoryEntry> {
        self.upsert_memory_inner(scope, key, content, tags, Some(max_entries))
    }

    fn upsert_memory_inner(
        &self,
        scope: MemoryScope,
        key: &str,
        content: &str,
        tags: &[String],
        max_entries: Option<usize>,
    ) -> HermesResult<MemoryEntry> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        if let Some(limit) = max_entries {
            let exists: bool = transaction
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM memories WHERE scope = ?1 AND key = ?2)",
                    params![scope.as_str(), key],
                    |row| row.get(0),
                )
                .storage()?;
            if !exists {
                let count: i64 = transaction
                    .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
                    .storage()?;
                let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
                if count >= limit_i64 {
                    return Err(HermesError::Validation(format!(
                        "memory entry limit of {limit} reached"
                    )));
                }
            }
        }
        let now = encode_time(Utc::now());
        let tags_json = serde_json::to_string(tags)?;
        let id = Uuid::new_v4().to_string();
        transaction
            .execute(
                "INSERT INTO memories (id, scope, key, content, tags_json, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(scope, key) DO UPDATE SET
                     content = excluded.content,
                     tags_json = excluded.tags_json,
                     updated_at = excluded.updated_at",
                params![id, scope.as_str(), key, content, tags_json, now],
            )
            .storage()?;
        let query = format!("SELECT {MEMORY_COLUMNS} FROM memories WHERE scope = ?1 AND key = ?2");
        let entry = transaction
            .query_row(&query, params![scope.as_str(), key], memory_from_row)
            .storage()?;
        transaction.commit().storage()?;
        Ok(entry)
    }

    /// List memory entries, optionally filtered by scope.
    pub fn list_memory(&self, scope: Option<MemoryScope>) -> HermesResult<Vec<MemoryEntry>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             WHERE (?1 IS NULL OR scope = ?1) \
             ORDER BY scope ASC, updated_at DESC, key ASC"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![scope.map(MemoryScope::as_str)], memory_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Delete a scoped memory entry, returning whether it existed.
    pub fn delete_memory(&self, scope: MemoryScope, key: &str) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM memories WHERE scope = ?1 AND key = ?2",
                params![scope.as_str(), key],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Search memory keys, content, and tags using a literal LIKE match.
    pub fn search_memory(&self, query: &str, limit: usize) -> HermesResult<Vec<MemoryEntry>> {
        let query = query.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let limit = usize_to_i64(limit)?;
        let escaped = escape_like(query);
        let pattern = format!("%{escaped}%");
        let connection = self.lock()?;
        let sql = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             WHERE LOWER(content) LIKE LOWER(?1) ESCAPE '\\' \
                OR LOWER(key) LIKE LOWER(?1) ESCAPE '\\' \
                OR LOWER(tags_json) LIKE LOWER(?1) ESCAPE '\\' \
             ORDER BY updated_at DESC, scope ASC, key ASC LIMIT ?2"
        );
        let mut statement = connection.prepare(&sql).storage()?;
        let rows = statement
            .query_map(params![pattern, limit], memory_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Render up to `max_entries` memory entries as a deterministic markdown block.
    pub fn render_memory_block(&self, max_entries: usize) -> HermesResult<String> {
        if !self.memory_enabled() || max_entries == 0 {
            return Ok(String::new());
        }
        let entries = self.list_memory(None)?;
        if entries.is_empty() {
            return Ok(String::new());
        }

        let mut output = String::from("# Memory\n");
        let mut active_scope = None;
        for entry in entries.iter().take(max_entries) {
            if active_scope != Some(entry.scope) {
                let heading = match entry.scope {
                    MemoryScope::Agent => "Agent",
                    MemoryScope::User => "User",
                };
                output.push_str("\n## ");
                output.push_str(heading);
                output.push('\n');
                active_scope = Some(entry.scope);
            }
            output.push_str("- **");
            output.push_str(&entry.key);
            output.push_str("**: ");
            output.push_str(entry.content.trim());
            output.push('\n');
        }
        if output.ends_with('\n') {
            output.pop();
        }
        Ok(output)
    }

    /// Insert or update a cron job definition.
    pub fn upsert_cron_job(&self, job: &CronJobRecord) -> HermesResult<()> {
        let next_run_at = job.next_run_at.map(encode_time);
        let last_run_at = job.last_run_at.map(encode_time);
        let created_at = encode_time(job.created_at);
        let enabled = i64::from(job.enabled);
        let connection = self.lock()?;
        connection
            .execute(
                "INSERT INTO cron_jobs (
                    id, name, schedule, prompt, platform, target, enabled,
                    next_run_at, last_run_at, last_status, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    schedule = excluded.schedule,
                    prompt = excluded.prompt,
                    platform = excluded.platform,
                    target = excluded.target,
                    enabled = excluded.enabled,
                    next_run_at = excluded.next_run_at,
                    last_run_at = excluded.last_run_at,
                    last_status = excluded.last_status,
                    schedule_generation = cron_jobs.schedule_generation + 1",
                params![
                    job.id,
                    job.name,
                    job.schedule,
                    job.prompt,
                    job.platform,
                    job.target,
                    enabled,
                    next_run_at,
                    last_run_at,
                    job.last_status,
                    created_at,
                ],
            )
            .storage()?;
        Ok(())
    }

    /// Look up a cron job by ID.
    pub fn get_cron_job(&self, id: &str) -> HermesResult<Option<CronJobRecord>> {
        let connection = self.lock()?;
        let query = format!("SELECT {CRON_JOB_COLUMNS} FROM cron_jobs WHERE id = ?1");
        connection
            .query_row(&query, params![id], cron_job_from_row)
            .optional()
            .storage()
    }

    /// List every configured cron job in creation order.
    pub fn list_cron_jobs(&self) -> HermesResult<Vec<CronJobRecord>> {
        let connection = self.lock()?;
        let query =
            format!("SELECT {CRON_JOB_COLUMNS} FROM cron_jobs ORDER BY created_at ASC, id ASC");
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement.query_map([], cron_job_from_row).storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Delete a cron job and all of its run records.
    pub fn delete_cron_job(&self, id: &str) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute("DELETE FROM cron_jobs WHERE id = ?1", params![id])
            .storage()?;
        Ok(changed > 0)
    }

    /// Atomically claim one enabled occurrence by advancing its schedule and generation.
    ///
    /// Returns the new `schedule_generation` token when this caller claimed the
    /// occurrence, or `None` when the job was paused, deleted, or claimed elsewhere.
    pub fn claim_scheduled_cron_job(
        &self,
        id: &str,
        scheduled_at: DateTime<Utc>,
        next_run_at: DateTime<Utc>,
    ) -> HermesResult<Option<i64>> {
        let scheduled_at = encode_time(scheduled_at);
        let next_run_at = encode_time(next_run_at);
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let generation = transaction
            .query_row(
                "UPDATE cron_jobs
                 SET next_run_at = ?3, schedule_generation = schedule_generation + 1
                 WHERE id = ?1 AND enabled = 1 AND next_run_at IS ?2
                 RETURNING schedule_generation",
                params![id, scheduled_at, next_run_at],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        transaction.commit().storage()?;
        Ok(generation)
    }

    /// Whether a claimed occurrence is still enabled and owns its generation token.
    pub fn scheduled_cron_job_is_current(
        &self,
        id: &str,
        claim_generation: i64,
    ) -> HermesResult<bool> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM cron_jobs \
                 WHERE id = ?1 AND enabled = 1 AND schedule_generation = ?2)",
                params![id, claim_generation],
                |row| row.get(0),
            )
            .storage()
    }

    /// Record a cron execution, update job status metadata, and return the row ID.
    pub fn record_cron_run(&self, run: &CronRunRecord) -> HermesResult<i64> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let job_id = run.job_id.as_str();
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM cron_jobs WHERE id = ?1)",
                params![job_id],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("cron job {job_id}")));
        }
        let started_at = encode_time(run.started_at);
        let finished_at = run.finished_at.map(encode_time);
        transaction
            .execute(
                "INSERT INTO cron_runs (
                    job_id, started_at, finished_at, status, summary
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![job_id, started_at, finished_at, run.status, run.summary],
            )
            .storage()?;
        let id = transaction.last_insert_rowid();
        let changed = transaction
            .execute(
                "UPDATE cron_jobs SET last_run_at = ?2, last_status = ?3 WHERE id = ?1",
                params![job_id, started_at, run.status],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("cron job {job_id}")));
        }
        transaction.commit().storage()?;
        Ok(id)
    }

    /// Record a claimed occurrence without replacing any newer schedule or status.
    ///
    /// Returns `Ok(None)` cleanly if the job was deleted while in flight so a
    /// concurrent deletion does not fail the scheduler loop.
    pub fn complete_scheduled_cron_run(
        &self,
        run: &CronRunRecord,
        claim_generation: i64,
    ) -> HermesResult<Option<i64>> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let job_id = run.job_id.as_str();
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM cron_jobs WHERE id = ?1)",
                params![job_id],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            transaction.commit().storage()?;
            return Ok(None);
        }
        let started_at = encode_time(run.started_at);
        let finished_at = run.finished_at.map(encode_time);
        transaction
            .execute(
                "INSERT INTO cron_runs (
                    job_id, started_at, finished_at, status, summary
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![job_id, started_at, finished_at, run.status, run.summary],
            )
            .storage()?;
        let id = transaction.last_insert_rowid();
        transaction
            .execute(
                "UPDATE cron_jobs SET last_run_at = ?2, last_status = ?3 \
                 WHERE id = ?1 AND enabled = 1 AND schedule_generation = ?4",
                params![job_id, started_at, run.status, claim_generation],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(Some(id))
    }

    /// Record an unusable occurrence and disable only that still-current occurrence.
    ///
    /// Performs the conditional schedule update before inserting into `cron_runs`
    /// so paused, deleted, edited, or already-failed jobs do not accrue duplicate
    /// failure history rows.
    pub fn fail_scheduled_cron_job(
        &self,
        run: &CronRunRecord,
        scheduled_at: DateTime<Utc>,
    ) -> HermesResult<Option<i64>> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let job_id = run.job_id.as_str();
        let started_at = encode_time(run.started_at);
        let finished_at = run.finished_at.map(encode_time);
        let expected_occurrence = encode_time(scheduled_at);
        let changed = transaction
            .execute(
                "UPDATE cron_jobs \
                 SET last_run_at = ?2, last_status = ?3, next_run_at = NULL, \
                     schedule_generation = schedule_generation + 1 \
                 WHERE id = ?1 AND enabled = 1 AND next_run_at IS ?4",
                params![job_id, started_at, run.status, expected_occurrence],
            )
            .storage()?;
        if changed == 0 {
            transaction.commit().storage()?;
            return Ok(None);
        }
        transaction
            .execute(
                "INSERT INTO cron_runs (
                    job_id, started_at, finished_at, status, summary
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![job_id, started_at, finished_at, run.status, run.summary],
            )
            .storage()?;
        let id = transaction.last_insert_rowid();
        transaction.commit().storage()?;
        Ok(Some(id))
    }

    /// List recent cron runs for a job, newest first.
    pub fn list_cron_runs(&self, job_id: &str, limit: usize) -> HermesResult<Vec<CronRunRecord>> {
        let limit = usize_to_i64(limit)?;
        let connection = self.lock()?;
        let query = format!(
            "SELECT {CRON_RUN_COLUMNS} FROM cron_runs \
             WHERE job_id = ?1 ORDER BY started_at DESC, id DESC LIMIT ?2"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![job_id, limit], cron_run_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Write a consistent snapshot to `dest` using `VACUUM INTO` and atomic rename.
    ///
    /// The temporary snapshot is created beside the destination to keep the
    /// final rename on one filesystem. It is owner-read/write only on Unix.
    pub fn backup_to(&self, dest: &Path) -> HermesResult<()> {
        let Some(file_name) = dest.file_name() else {
            return Err(HermesError::Validation(format!(
                "backup destination has no file name: {}",
                dest.display()
            )));
        };
        if let Some(parent) = dest
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let file_label = file_name.to_string_lossy();
        let backup_id = Uuid::new_v4();
        let temp_name = format!(".{file_label}.{backup_id}.tmp");
        let temp_path = dest.with_file_name(temp_name);
        let temp_sql = temp_path.to_str().ok_or_else(|| {
            HermesError::Validation(format!(
                "backup temporary path is not valid UTF-8: {}",
                temp_path.display()
            ))
        })?;

        let connection = self.lock()?;
        let result = (|| -> HermesResult<()> {
            connection
                .execute("VACUUM INTO ?1", params![temp_sql])
                .storage()?;
            set_private_file_mode(&temp_path)?;
            fs::rename(&temp_path, dest)?;
            Ok(())
        })();

        if let Err(error) = result {
            cleanup_temp_file(&temp_path);
            return Err(error);
        }
        debug!(path = %dest.display(), "wrote Hermes state backup");
        Ok(())
    }

    /// Lock the database connection, converting mutex poisoning into an error.
    fn lock(&self) -> HermesResult<MutexGuard<'_, Connection>> {
        self.connection.lock().map_err(|_| {
            HermesError::Storage("state database connection mutex is poisoned".to_owned())
        })
    }
}

fn load_connection_messages(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Vec<Message>> {
    let mut statement = connection
        .prepare(
            "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                    tool_name, created_at
             FROM messages WHERE session_id = ?1 ORDER BY seq ASC, id ASC",
        )
        .storage()?;
    let rows = statement
        .query_map(params![session_id.as_str()], message_from_row)
        .storage()?;
    rows.collect::<rusqlite::Result<Vec<_>>>().storage()
}

fn session_stop_from_row(row: &Row<'_>) -> rusqlite::Result<SessionStop> {
    Ok(SessionStop {
        session_id: SessionId(row.get(0)?),
        reason: row.get(1)?,
        stopped_at: column_time(row, 2)?,
    })
}

fn session_from_row(row: &Row<'_>) -> rusqlite::Result<SessionMetadata> {
    let parent_session_id: Option<String> = row.get(6)?;
    Ok(SessionMetadata {
        id: SessionId(row.get(0)?),
        title: row.get(1)?,
        platform: row.get(2)?,
        provider: row.get(3)?,
        model: row.get(4)?,
        cwd: row.get(5)?,
        parent_session_id: parent_session_id.map(SessionId),
        usage: TokenUsage {
            input_tokens: column_u64(row, 7)?,
            output_tokens: column_u64(row, 8)?,
            cache_read_tokens: column_u64(row, 9)?,
            cache_write_tokens: column_u64(row, 10)?,
            reasoning_tokens: column_u64(row, 11)?,
        },
        message_count: column_usize(row, 12)?,
        created_at: column_time(row, 13)?,
        updated_at: column_time(row, 14)?,
    })
}

fn message_from_row(row: &Row<'_>) -> rusqlite::Result<Message> {
    let role = column_role(row, 0)?;
    let tool_calls_json: Option<String> = row.get(3)?;
    let tool_calls = match tool_calls_json {
        Some(raw) => serde_json::from_str(&raw)
            .map_err(|source| conversion_error(3, StorageErr::Json { column: 3, source }))?,
        None => Vec::new(),
    };
    Ok(Message {
        role,
        content: row.get(1)?,
        reasoning: row.get(2)?,
        tool_calls,
        tool_call_id: row.get(4)?,
        name: row.get(5)?,
        created_at: column_time(row, 6)?,
    })
}

fn approx_message_bytes(message: &Message) -> usize {
    let tool_bytes: usize = message
        .tool_calls
        .iter()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.to_string().len())
        })
        .fold(0_usize, usize::saturating_add);
    message
        .content
        .len()
        .saturating_add(message.reasoning.as_ref().map_or(0, String::len))
        .saturating_add(message.tool_call_id.as_ref().map_or(0, String::len))
        .saturating_add(message.name.as_ref().map_or(0, String::len))
        .saturating_add(tool_bytes)
}

fn compression_from_row(row: &Row<'_>) -> rusqlite::Result<CompressionRecord> {
    Ok(CompressionRecord {
        id: row.get(0)?,
        session_id: SessionId(row.get(1)?),
        before_count: column_usize(row, 2)?,
        after_count: column_usize(row, 3)?,
        summary_note: row.get(4)?,
        created_at: column_time(row, 5)?,
    })
}

fn memory_from_row(row: &Row<'_>) -> rusqlite::Result<MemoryEntry> {
    let raw_scope: String = row.get(1)?;
    let scope = MemoryScope::parse(&raw_scope).ok_or_else(|| {
        conversion_error(
            1,
            StorageErr::InvalidEnum {
                kind: "memory scope",
                value: raw_scope,
            },
        )
    })?;
    Ok(MemoryEntry {
        id: row.get(0)?,
        scope,
        key: row.get(2)?,
        content: row.get(3)?,
        tags: column_json(row, 4)?,
        updated_at: column_time(row, 5)?,
    })
}

fn cron_job_from_row(row: &Row<'_>) -> rusqlite::Result<CronJobRecord> {
    let enabled: i64 = row.get(6)?;
    Ok(CronJobRecord {
        id: row.get(0)?,
        name: row.get(1)?,
        schedule: row.get(2)?,
        prompt: row.get(3)?,
        platform: row.get(4)?,
        target: row.get(5)?,
        enabled: enabled != 0,
        next_run_at: column_optional_time(row, 7)?,
        last_run_at: column_optional_time(row, 8)?,
        last_status: row.get(9)?,
        created_at: column_time(row, 10)?,
    })
}

fn cron_run_from_row(row: &Row<'_>) -> rusqlite::Result<CronRunRecord> {
    Ok(CronRunRecord {
        id: row.get(0)?,
        job_id: row.get(1)?,
        started_at: column_time(row, 2)?,
        finished_at: column_optional_time(row, 3)?,
        status: row.get(4)?,
        summary: row.get(5)?,
    })
}

fn search_hit_from_row(row: &Row<'_>) -> rusqlite::Result<SearchHit> {
    Ok(SearchHit {
        session_id: SessionId(row.get(0)?),
        session_title: row.get(1)?,
        snippet: row.get(2)?,
        rank: row.get(3)?,
    })
}

fn column_u64(row: &Row<'_>, column: usize) -> rusqlite::Result<u64> {
    let value: i64 = row.get(column)?;
    u64::try_from(value).map_err(|_| {
        conversion_error(
            column,
            StorageErr::IntegerRange {
                column,
                value: value.to_string(),
            },
        )
    })
}

fn column_usize(row: &Row<'_>, column: usize) -> rusqlite::Result<usize> {
    let value = column_u64(row, column)?;
    usize::try_from(value).map_err(|_| {
        conversion_error(
            column,
            StorageErr::IntegerRange {
                column,
                value: value.to_string(),
            },
        )
    })
}

fn column_role(row: &Row<'_>, column: usize) -> rusqlite::Result<Role> {
    let raw: String = row.get(column)?;
    role_from_str(&raw).ok_or_else(|| {
        conversion_error(
            column,
            StorageErr::InvalidEnum {
                kind: "role",
                value: raw,
            },
        )
    })
}

fn column_json<T: DeserializeOwned>(row: &Row<'_>, column: usize) -> rusqlite::Result<T> {
    let raw: String = row.get(column)?;
    serde_json::from_str(&raw)
        .map_err(|source| conversion_error(column, StorageErr::Json { column, source }))
}

fn column_time(row: &Row<'_>, column: usize) -> rusqlite::Result<DateTime<Utc>> {
    let raw: String = row.get(column)?;
    parse_time(column, &raw)
}

fn column_optional_time(row: &Row<'_>, column: usize) -> rusqlite::Result<Option<DateTime<Utc>>> {
    let raw: Option<String> = row.get(column)?;
    raw.map_or(Ok(None), |value| parse_time(column, &value).map(Some))
}

fn parse_time(column: usize, raw: &str) -> rusqlite::Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw)
        .map(|value| value.with_timezone(&Utc))
        .map_err(|source| conversion_error(column, StorageErr::Timestamp { column, source }))
}

fn conversion_error(column: usize, source: StorageErr) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(column, Type::Text, Box::new(source))
}

fn role_to_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn role_from_str(raw: &str) -> Option<Role> {
    match raw {
        "system" => Some(Role::System),
        "user" => Some(Role::User),
        "assistant" => Some(Role::Assistant),
        "tool" => Some(Role::Tool),
        _ => None,
    }
}

fn encode_time(value: DateTime<Utc>) -> String {
    value.to_rfc3339_opts(SecondsFormat::Nanos, true)
}

fn validate_webhook_platform(platform: &str) -> HermesResult<()> {
    if platform.trim().is_empty()
        || platform.len() > MAX_WEBHOOK_PLATFORM_BYTES
        || platform.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "webhook platform must be 1-64 non-whitespace bytes without control characters"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_webhook_event_id(event_id: &str) -> HermesResult<()> {
    if event_id.trim().is_empty()
        || event_id.len() > MAX_WEBHOOK_EVENT_ID_BYTES
        || event_id.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "webhook event id must be 1-256 non-whitespace bytes without control characters"
                .to_owned(),
        ));
    }
    Ok(())
}

fn u64_to_i64(value: u64) -> HermesResult<i64> {
    i64::try_from(value).map_err(|_| HermesError::Storage(StorageErr::IntegerOverflow.to_string()))
}

fn usize_to_i64(value: usize) -> HermesResult<i64> {
    let value = u64::try_from(value)
        .map_err(|_| HermesError::Storage(StorageErr::IntegerOverflow.to_string()))?;
    u64_to_i64(value)
}

fn count_to_usize(value: i64) -> HermesResult<usize> {
    usize::try_from(value).map_err(|_| {
        HermesError::Storage(
            StorageErr::IntegerRange {
                column: 0,
                value: value.to_string(),
            }
            .to_string(),
        )
    })
}

fn sanitize_fts_query(raw: &str) -> Option<String> {
    let mut clauses = Vec::new();
    for token in raw
        .split(|character: char| !character.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .take(16)
    {
        let escaped = token.replace('"', "\"\"");
        clauses.push(format!("\"{escaped}\""));
    }
    if clauses.is_empty() {
        None
    } else {
        Some(clauses.join(" AND "))
    }
}

fn escape_like(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for character in raw.chars() {
        if matches!(character, '%' | '_' | '\\') {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    escaped
}

fn cleanup_temp_file(path: &Path) {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => {
            warn!(
                path = %path.display(),
                error = %error,
                "failed to remove temporary backup file"
            );
        }
    }
}

#[cfg(unix)]
fn set_private_file_mode(path: &Path) -> HermesResult<()> {
    use std::os::unix::fs::PermissionsExt;

    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_private_file_mode(path: &Path) -> HermesResult<()> {
    let _ = path;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod webhook_ledger_tests {
    use super::*;

    #[test]
    fn webhook_event_per_platform_quota_isolates_platforms_and_v6_index_exists() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("ledger.db");
        let store = StateStore::open(&db).unwrap();
        for id in ["s-1", "s-2"] {
            assert_eq!(
                store
                    .claim_webhook_event_with_caps("slack", id, 100, 600, 5, 2)
                    .unwrap(),
                WebhookEventClaim::Claimed
            );
            assert!(
                store
                    .finish_webhook_event("slack", id, WebhookEventStatus::Completed, 101)
                    .unwrap()
            );
        }
        // Slack hits its per-platform quota (2) even though global cap is 5; unexpired rows stay intact.
        assert_eq!(
            store
                .claim_webhook_event_with_caps("slack", "s-3", 200, 600, 5, 2)
                .unwrap(),
            WebhookEventClaim::CapacityExceeded
        );
        // Another platform still has quota.
        assert_eq!(
            store
                .claim_webhook_event_with_caps("telegram", "t-1", 200, 600, 5, 2)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        // Once Slack's rows expire, they are pruned and Slack can claim again.
        assert_eq!(
            store
                .claim_webhook_event_with_caps("slack", "s-3", 701, 600, 5, 2)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        drop(store);

        let conn = Connection::open(&db).unwrap();
        let idx_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_webhook_events_status_created_at'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(idx_count, 1);

        let mut stmt = conn
            .prepare(
                "EXPLAIN QUERY PLAN SELECT rowid FROM webhook_events WHERE status = 'processing' AND created_at < 500 ORDER BY created_at ASC LIMIT 100",
            )
            .unwrap();
        let plan: String = stmt
            .query_map([], |row| row.get::<_, String>(3))
            .unwrap()
            .map(Result::unwrap)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            plan.contains("idx_webhook_events_status_created_at"),
            "expected composite status/created_at index in plan:\n{plan}"
        );
    }
}
