//! Thread-safe SQLite-backed persistence for sessions, memories, and cron state.
//!
//! [`StateStore`] serializes access to a single `rusqlite::Connection` behind a
//! mutex. All compound mutations run in SQLite transactions and all reads use
//! parameterized statements.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use hermes_core::{
    HermesError, HermesResult, MemoryConfig, Message, Role, SessionId, SessionMetadata, TokenUsage,
    ensure_private_dir,
};
use rusqlite::types::Type;
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Row, Transaction, TransactionBehavior, params,
};
use serde::de::DeserializeOwned;
use time::format_description::well_known::Rfc3339;
use time::{Duration as TimeDuration, OffsetDateTime, UtcOffset};
use tracing::{debug, warn};
use uuid::Uuid;

use crate::models::{
    CompressionRecord, CronJobRecord, CronRunRecord, MemoryEntry, MemoryScope, MessagePage,
    SearchHit, SenderScope, SessionOrigin, SessionStop, StoredResponse,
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

const RESPONSE_COLUMNS: &str = "id, session_id, model, status, payload_json, created_at";

const SQLITE_SIDECARS: [&str; 3] = ["-wal", "-shm", "-journal"];

const MAX_RESPONSE_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;
const MAX_RESPONSE_FIELD_BYTES: usize = 256;
const MAX_DETACHED_RESULT_FIELD_BYTES: usize = 256;
const DETACHED_RESULT_SHA256_HEX_LEN: usize = 64;
const MAX_FORK_TITLE_CHARS: usize = 200;

const WEBHOOK_EVENT_PRUNE_LIMIT: usize = 1_000;
const WEBHOOK_EVENT_MAX_ROWS: i64 = 100_000;
const WEBHOOK_EVENT_MAX_ROWS_PER_PLATFORM: i64 = 25_000;
const MAX_WEBHOOK_PLATFORM_BYTES: usize = 64;
const MAX_WEBHOOK_EVENT_ID_BYTES: usize = 256;
const MAX_LIKE_SNIPPET_CHARS: usize = 240;

/// Default lease duration (seconds) held while a claimed cron job is in flight.
pub const DEFAULT_CRON_LEASE_SECS: u64 = 900;
/// Default global maximum number of persisted cron jobs enforced by [`StateStore::upsert_cron_job_bounded`].
pub const DEFAULT_MAX_CRON_JOBS: usize = 1_024;
/// Default per-session (`target`) maximum number of persisted cron jobs.
pub const DEFAULT_MAX_CRON_JOBS_PER_SESSION: usize = 64;
/// Maximum number of `cron_runs` history rows retained per cron job.
pub const MAX_CRON_RUNS_PER_JOB: usize = 200;
/// Maximum UTF-8 byte length of the markdown rendered by [`StateStore::render_memory_block`].
pub const MAX_MEMORY_BLOCK_BYTES: usize = 64 * 1024;
/// Maximum cumulative approximate message bytes [`StateStore::load_messages`] and
/// compare-and-swap transcript reloads will materialize in memory.
const MAX_LOAD_MESSAGES_BYTES: usize = 32 * 1024 * 1024;
/// Row ceiling for full-transcript loads, bounding transcripts made of
/// near-empty messages the byte budget alone cannot stop.
const MAX_LOAD_MESSAGES_ROWS: usize = 1_000_000;
/// Conservative row ceiling for list queries so oversized tables cannot exhaust
/// process memory while materializing results.
const MAX_LIST_ROWS: i64 = 10_000;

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

/// Outcome of atomically recording a detached result and its transcript message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetachedStoreOutcome {
    /// The result key and transcript message were committed in one transaction.
    Recorded {
        /// SQLite row ID of the appended transcript message.
        message_id: i64,
    },
    /// The key already exists with the same session and payload digest.
    Duplicate,
    /// The key already exists with a different session or payload digest.
    DigestConflict,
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
        source: time::error::Parse,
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
    /// Missing parent directories are created with owner-only (`0700`) permissions
    /// via [`ensure_private_dir`]. Before SQLite opens the database, existing
    /// `-wal`/`-shm`/`-journal` sidecars must be regular files rather than symbolic
    /// links and are tightened to `0600` on Unix through file descriptors opened with
    /// `O_NOFOLLOW | O_NONBLOCK`. Database files receive the same owner-only treatment,
    /// and sidecars newly created during schema initialization are tightened afterward.
    pub fn open(path: &Path) -> HermesResult<Self> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            ensure_private_dir(parent)?;
        }

        harden_sqlite_sidecars(path)?;
        let database_result = prepare_private_database_file(path);
        let sidecar_result = harden_sqlite_sidecars(path);
        database_result?;
        sidecar_result?;

        let mut connection = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .storage()?;
        schema::initialize(&mut connection)?;
        for suffix in SQLITE_SIDECARS {
            tighten_sidecar_if_regular(path, suffix);
        }
        debug!(path = %path.display(), "opened Hermes state store");
        Ok(Self {
            connection: Mutex::new(connection),
            memory_enabled: AtomicBool::new(true),
            memory_max_entries: AtomicUsize::new(MemoryConfig::default().max_entries),
        })
    }

    /// Open a state store, running `quick_check()` and retrying once after
    /// quarantining the WAL sidecar when SQLite reports corruption.
    ///
    /// A corruption error from [`StateStore::open`] or from `quick_check()`, or a
    /// `quick_check()` result of `false`, triggers one `quarantine_and_reopen()`
    /// attempt. Symlink, permission, and generic I/O errors are returned unchanged
    /// without quarantining anything. Returns `(store, Some(quarantined_path))`
    /// when the WAL was quarantined, or `(store, None)` when the opened store was
    /// already healthy.
    pub fn open_with_wal_quarantine(path: &Path) -> HermesResult<(Self, Option<PathBuf>)> {
        match Self::open(path) {
            Ok(store) => match store.quick_check() {
                Ok(true) => Ok((store, None)),
                Ok(false) => {
                    drop(store);
                    Self::quarantine_and_reopen(path)
                }
                Err(err) => {
                    if is_sqlite_corruption_error(&err) {
                        drop(store);
                        Self::quarantine_and_reopen(path)
                    } else {
                        Err(err)
                    }
                }
            },
            Err(err) => {
                if is_sqlite_corruption_error(&err) {
                    Self::quarantine_and_reopen(path)
                } else {
                    Err(err)
                }
            }
        }
    }

    /// Quarantine the WAL sidecar for `path`, reopen the store once, and verify it.
    ///
    /// Returns an error when no WAL sidecar exists, when reopening fails, or when
    /// `quick_check()` on the reopened store fails or returns `false`; the missing-
    /// sidecar and failed-check cases use [`HermesError::Storage`]. On success
    /// returns the reopened store and the quarantined WAL path.
    fn quarantine_and_reopen(path: &Path) -> HermesResult<(Self, Option<PathBuf>)> {
        let Some(quarantined_path) = Self::quarantine_wal_sidecar(path)? else {
            return Err(HermesError::Storage(
                "SQLite corruption recovery requires a WAL sidecar".to_owned(),
            ));
        };
        let reopened = Self::open(path)?;
        if !reopened.quick_check()? {
            return Err(HermesError::Storage(
                "SQLite quick_check still failed after WAL quarantine".to_owned(),
            ));
        }
        Ok((reopened, Some(quarantined_path)))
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

    /// Run SQLite's `PRAGMA quick_check(1)` integrity check on the live connection.
    ///
    /// Returns `Ok(true)` only when the single result row equals `"ok"`
    /// (case-insensitively), and `Ok(false)` for any other check result.
    pub fn quick_check(&self) -> HermesResult<bool> {
        let connection = self.lock()?;
        let result: String = connection
            .query_row("PRAGMA quick_check(1)", [], |row| row.get(0))
            .storage()?;
        Ok(result.eq_ignore_ascii_case("ok"))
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
        let connection = self.lock()?;
        insert_session_row(&connection, meta, false)?;
        Ok(())
    }

    /// Atomically fetch an existing session or insert `meta` inside an `IMMEDIATE` transaction.
    ///
    /// When `meta` is newly inserted and `initial_message` is `Some`, that message is appended
    /// inside the same transaction so concurrent callers never race with `UNIQUE` constraint
    /// errors or duplicate seed messages. Returns the stored session metadata and whether a new
    /// row was created.
    pub fn ensure_session_atomic(
        &self,
        meta: &SessionMetadata,
        initial_message: Option<&Message>,
    ) -> HermesResult<(SessionMetadata, bool)> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let created = insert_session_row(&transaction, meta, true)?;
        if created && let Some(message) = initial_message {
            insert_message_in_tx(&transaction, &meta.id, message)?;
        }
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        let stored = transaction
            .query_row(&query, params![meta.id.as_str()], session_from_row)
            .storage()?;
        transaction.commit().storage()?;
        Ok((stored, created))
    }

    /// Copy a session's transcript into a new root session.
    ///
    /// The source must exist. The fork preserves the source's platform,
    /// provider, model, working directory, message timestamps, and message
    /// sequence numbers, while resetting token accounting. The new session is
    /// always a root (`parent_session_id = None`) so it appears in user session
    /// pickers. An empty or whitespace-only title override falls back to
    /// `"<source title> (fork)"`; either form is sanitized and capped at 200
    /// Unicode scalar values.
    pub fn fork_session(
        &self,
        source_id: &SessionId,
        title: Option<&str>,
    ) -> HermesResult<SessionMetadata> {
        self.fork_session_inner(source_id, title, None)
    }

    /// Copy a session using a supplied completed-history snapshot instead of its live transcript.
    ///
    /// The caller owns selecting the completed boundary before a turn starts. Snapshot insertion
    /// and new-session creation are atomic, so subsequent source-turn appends or compression cannot
    /// leak into the branch.
    pub fn fork_session_from_history(
        &self,
        source_id: &SessionId,
        title: Option<&str>,
        history: &[Message],
    ) -> HermesResult<SessionMetadata> {
        if history.is_empty() {
            return Err(HermesError::Conflict(
                "cannot fork session before any turn has completed".to_owned(),
            ));
        }
        self.fork_session_inner(source_id, title, Some(history))
    }

    fn fork_session_inner(
        &self,
        source_id: &SessionId,
        title: Option<&str>,
        history: Option<&[Message]>,
    ) -> HermesResult<SessionMetadata> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        let source = transaction
            .query_row(&query, params![source_id.as_str()], session_from_row)
            .optional()
            .storage()?
            .ok_or_else(|| HermesError::NotFound(format!("session {source_id}")))?;
        let message_count = if let Some(history) = history {
            history.len()
        } else {
            let source_message_count: i64 = transaction
                .query_row(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                    params![source_id.as_str()],
                    |row| row.get(0),
                )
                .storage()?;
            count_to_usize(source_message_count)?
        };
        let title = fork_title(&source.title, title);
        let now = OffsetDateTime::now_utc();
        let forked = SessionMetadata {
            id: SessionId::generate(),
            title,
            platform: source.platform,
            provider: source.provider,
            model: source.model,
            cwd: source.cwd,
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: if history.is_some() { 0 } else { message_count },
            created_at: now,
            updated_at: now,
        };
        insert_session_row(&transaction, &forked, false)?;
        // The fork keeps the source's platform origin (sender, chat, chat kind)
        // so sender-scoped recall still attributes it to the same sender.
        transaction
            .execute(
                "UPDATE sessions SET (user_id, chat_id, chat_type) = \
                 (SELECT user_id, chat_id, chat_type FROM sessions WHERE id = ?2) WHERE id = ?1",
                params![forked.id.as_str(), source_id.as_str()],
            )
            .storage()?;
        if let Some(history) = history {
            for message in history {
                let _ = insert_message_in_tx(&transaction, &forked.id, message)?;
            }
        } else {
            transaction
                .execute(
                    "INSERT INTO messages (
                        session_id, seq, role, content, reasoning, tool_calls_json,
                        tool_call_id, tool_name, created_at, message_uid, display_kind
                    )
                    SELECT ?1, seq, role, content, reasoning, tool_calls_json,
                           tool_call_id, tool_name, created_at, message_uid, display_kind
                    FROM messages
                    WHERE session_id = ?2
                    ORDER BY seq ASC, id ASC",
                    params![forked.id.as_str(), source_id.as_str()],
                )
                .storage()?;
        }
        // `messages_fts_after_insert` indexes the copied rows atomically.
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        let stored = transaction
            .query_row(&query, params![forked.id.as_str()], session_from_row)
            .storage()?;
        transaction.commit().storage()?;
        Ok(stored)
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

    /// List root sessions in most-recently-updated order, keeping only sessions
    /// `scope` admits (judged on their stored platform, sender, and chat origin
    /// columns).
    ///
    /// `None` keeps every root session; a blank scope `user_id` lists nothing
    /// (fail closed rather than widening to the whole history).
    pub fn list_sessions_scoped(
        &self,
        limit: usize,
        offset: usize,
        scope: Option<&SenderScope>,
    ) -> HermesResult<Vec<SessionMetadata>> {
        let limit = usize_to_i64(limit)?;
        let offset = usize_to_i64(offset)?;
        let (scope_sql, scope_params) = sender_scope_predicate(scope, "sessions", 3);
        let connection = self.lock()?;
        let query = format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE +parent_session_id IS NULL AND {scope_sql} \
             ORDER BY updated_at DESC, id DESC LIMIT ?1 OFFSET ?2"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let mut bound: Vec<&dyn rusqlite::ToSql> = vec![&limit, &offset];
        bound.extend(scope_params.iter().map(|p| p as &dyn rusqlite::ToSql));
        let rows = statement
            .query_map(bound.as_slice(), session_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Record the platform origin (sender, chat, chat kind) stored for one
    /// session row, so sender-scoped recall can attribute it.
    ///
    /// Values are trimmed before comparison; a fresh row stores a blank value
    /// as unattributed (`NULL`). Once an origin column conflicts or a legacy
    /// unattributed row already has non-seed messages, that column becomes the
    /// sticky `''` sentinel and is never overwritten by a later turn. This
    /// keeps a third sender from reclaiming a transcript after a two-sender
    /// conflict. The seed system prompt alone remains claimable so a freshly
    /// created gateway session can record its first turn. Returns `false` when
    /// the session row does not exist.
    pub fn set_session_origin(&self, id: &SessionId, origin: &SessionOrigin) -> HermesResult<bool> {
        let user_id = normalized_origin_value(origin.user_id.as_deref());
        let chat_id = normalized_origin_value(origin.chat_id.as_deref());
        let chat_type = normalized_origin_value(origin.chat_type.as_deref());
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions
                 SET user_id = CASE
                     WHEN user_id = '' THEN ''
                     WHEN NULLIF(TRIM(user_id), '') IS NOT NULL
                      AND NULLIF(TRIM(user_id), '') IS NOT NULLIF(TRIM(?2), '')
                     THEN ''
                     WHEN NULLIF(TRIM(user_id), '') IS NULL
                      AND EXISTS (
                          SELECT 1 FROM messages
                          WHERE session_id = sessions.id AND role <> 'system'
                      )
                     THEN ''
                     ELSE ?2
                 END,
                 chat_id = CASE
                     WHEN chat_id = '' THEN ''
                     WHEN NULLIF(TRIM(chat_id), '') IS NOT NULL
                      AND NULLIF(TRIM(chat_id), '') IS NOT NULLIF(TRIM(?3), '')
                     THEN ''
                     WHEN NULLIF(TRIM(chat_id), '') IS NULL
                      AND EXISTS (
                          SELECT 1 FROM messages
                          WHERE session_id = sessions.id AND role <> 'system'
                      )
                     THEN ''
                     ELSE ?3
                 END,
                 chat_type = CASE
                     WHEN chat_type = '' THEN ''
                     WHEN NULLIF(TRIM(chat_type), '') IS NOT NULL
                      AND NULLIF(TRIM(chat_type), '') IS NOT NULLIF(TRIM(?4), '')
                     THEN ''
                     WHEN NULLIF(TRIM(chat_type), '') IS NULL
                      AND EXISTS (
                          SELECT 1 FROM messages
                          WHERE session_id = sessions.id AND role <> 'system'
                      )
                     THEN ''
                     ELSE ?4
                 END
                 WHERE id = ?1",
                params![id.as_str(), user_id, chat_id, chat_type],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Return the platform origin (sender, chat, chat kind) stored for one
    /// session row, or `None` when the session does not exist.
    pub fn get_session_origin(&self, id: &SessionId) -> HermesResult<Option<SessionOrigin>> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT user_id, chat_id, chat_type FROM sessions WHERE id = ?1",
                params![id.as_str()],
                |row| {
                    Ok(SessionOrigin {
                        user_id: row.get(0)?,
                        chat_id: row.get(1)?,
                        chat_type: row.get(2)?,
                    })
                },
            )
            .optional()
            .storage()
    }

    /// Count every persisted session, including delegated child sessions.
    pub fn count_sessions(&self) -> HermesResult<usize> {
        let connection = self.lock()?;
        let count: i64 = connection
            .query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get(0))
            .storage()?;
        count_to_usize(count)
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
                params![id.as_str(), reason, encode_time(OffsetDateTime::now_utc())],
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
        let updated_at = encode_time(OffsetDateTime::now_utc());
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
        let updated_at = encode_time(OffsetDateTime::now_utc());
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
    ///
    /// Session-scoped detached-result dedupe rows are removed in the same
    /// immediate transaction so replaying a deleted session's key cannot return
    /// a duplicate against an orphaned row.
    pub fn delete_session(&self, id: &SessionId) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        transaction
            .execute(
                "DELETE FROM detached_results WHERE session_id = ?1",
                params![id.as_str()],
            )
            .storage()?;
        let changed = transaction
            .execute("DELETE FROM sessions WHERE id = ?1", params![id.as_str()])
            .storage()?;
        transaction.commit().storage()?;
        Ok(changed > 0)
    }

    /// Delete every message whose one-based sequence number exceeds
    /// `keep_through_seq`.
    ///
    /// Transcripts are one-based (`seq = 1` is the first message), so a value
    /// of `0` clears the transcript and any negative value is rejected with
    /// [`HermesError::Validation`]. The session's FTS rows, `message_count`,
    /// and `updated_at` are synchronized in the same immediate transaction.
    /// Returns the number of deleted message rows.
    pub fn delete_messages_after(
        &self,
        session_id: &SessionId,
        keep_through_seq: i64,
    ) -> HermesResult<usize> {
        if keep_through_seq < 0 {
            return Err(HermesError::Validation(
                "keep_through_seq must be non-negative; use 0 to clear the transcript".to_owned(),
            ));
        }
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
        let deleted = transaction
            .execute(
                "DELETE FROM messages WHERE session_id = ?1 AND seq > ?2",
                params![session_id.as_str(), keep_through_seq],
            )
            .storage()?;
        if deleted == 0 {
            return Ok(0);
        }
        // `messages_fts_after_delete` removes deleted rows from `messages_fts` atomically.
        let remaining: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![
                    session_id.as_str(),
                    remaining,
                    encode_time(OffsetDateTime::now_utc()),
                ],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        transaction.commit().storage()?;
        Ok(deleted)
    }

    /// Persist a response payload.
    ///
    /// Empty identifiers or status fields are rejected, as is a payload larger
    /// than 2 MiB. The referenced session must exist.
    pub fn save_response(&self, response: &StoredResponse) -> HermesResult<()> {
        validate_response_field("id", &response.id)?;
        validate_response_field("session_id", response.session_id.as_str())?;
        validate_response_field("model", &response.model)?;
        validate_response_field("status", &response.status)?;
        if response.payload_json.len() > MAX_RESPONSE_PAYLOAD_BYTES {
            return Err(HermesError::Validation(format!(
                "response payload must not exceed {MAX_RESPONSE_PAYLOAD_BYTES} bytes"
            )));
        }
        let connection = self.lock()?;
        connection
            .execute(
                "INSERT INTO responses (
                    id, session_id, model, status, payload_json, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    response.id,
                    response.session_id.as_str(),
                    response.model,
                    response.status,
                    response.payload_json,
                    encode_time(response.created_at),
                ],
            )
            .map_err(|error| {
                map_response_insert_error(&error, &response.id, &response.session_id)
            })?;
        Ok(())
    }

    /// Look up a stored response by ID.
    pub fn get_response(&self, id: &str) -> HermesResult<Option<StoredResponse>> {
        let connection = self.lock()?;
        let query = format!("SELECT {RESPONSE_COLUMNS} FROM responses WHERE id = ?1");
        connection
            .query_row(&query, params![id], response_from_row)
            .optional()
            .storage()
    }

    /// Delete a stored response, returning whether a row was removed.
    pub fn delete_response(&self, id: &str) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute("DELETE FROM responses WHERE id = ?1", params![id])
            .storage()?;
        Ok(changed > 0)
    }

    /// Record a detached result once, returning `true` when a new row was inserted.
    ///
    /// Validates all identifiers before touching SQLite: `result_key` and optional
    /// `session_id` must be non-empty, at most 256 bytes, and free of control
    /// characters and NUL; `payload_sha256` must be exactly 64 lowercase ASCII hex
    /// digits. Existing keys are ignored, so repeated calls return `false` even when
    /// the supplied session or digest differs.
    pub fn record_detached_result_once(
        &self,
        result_key: &str,
        session_id: Option<&str>,
        payload_sha256: &str,
        recorded_at: i64,
    ) -> HermesResult<bool> {
        validate_detached_result_field("result_key", result_key)?;
        if let Some(session_id) = session_id {
            validate_detached_result_field("session_id", session_id)?;
        }
        validate_detached_payload_sha256(payload_sha256)?;
        let connection = self.lock()?;
        let changes = connection
            .execute(
                "INSERT OR IGNORE INTO detached_results(result_key, session_id, payload_sha256, recorded_at) VALUES (?1, ?2, ?3, ?4)",
                params![result_key, session_id, payload_sha256, recorded_at],
            )
            .storage()?;
        Ok(changes == 1)
    }

    /// Atomically record a detached result and append its transcript message.
    ///
    /// The dedupe row and the message are written in one immediate SQLite
    /// transaction. The target session is verified before the dedupe table is
    /// touched, so replaying a key after its session was deleted returns
    /// [`HermesError::NotFound`] rather than a stale duplicate. Replaying an
    /// existing key returns [`DetachedStoreOutcome::Duplicate`] only when the
    /// stored session and payload digest both match; any other collision returns
    /// [`DetachedStoreOutcome::DigestConflict`] without touching the transcript.
    pub fn deliver_detached_result_once(
        &self,
        result_key: &str,
        session_id: &SessionId,
        payload_sha256: &str,
        recorded_at: i64,
        message: &Message,
    ) -> HermesResult<DetachedStoreOutcome> {
        validate_detached_result_field("result_key", result_key)?;
        validate_detached_result_field("session_id", session_id.as_str())?;
        validate_detached_payload_sha256(payload_sha256)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let session_exists = transaction
            .query_row(
                "SELECT 1 FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |_| Ok(()),
            )
            .optional()
            .storage()?
            .is_some();
        if !session_exists {
            return Err(HermesError::NotFound(format!(
                "session '{session_id}' not found"
            )));
        }
        let changes = transaction
            .execute(
                "INSERT OR IGNORE INTO detached_results(result_key, session_id, payload_sha256, recorded_at) VALUES (?1, ?2, ?3, ?4)",
                params![result_key, session_id.as_str(), payload_sha256, recorded_at],
            )
            .storage()?;
        if changes == 0 {
            let stored = transaction
                .query_row(
                    "SELECT session_id, payload_sha256 FROM detached_results WHERE result_key = ?1",
                    params![result_key],
                    |row| Ok((row.get::<_, Option<String>>(0)?, row.get::<_, String>(1)?)),
                )
                .optional()
                .storage()?;
            return match stored {
                Some((stored_session, stored_digest))
                    if stored_session.as_deref() == Some(session_id.as_str())
                        && stored_digest == payload_sha256 =>
                {
                    Ok(DetachedStoreOutcome::Duplicate)
                }
                _ => Ok(DetachedStoreOutcome::DigestConflict),
            };
        }
        let message_id = insert_message_in_tx(&transaction, session_id, message)?;
        transaction.commit().storage()?;
        Ok(DetachedStoreOutcome::Recorded { message_id })
    }

    /// Return whether a detached result with `result_key` has already been recorded.
    ///
    /// Rejects empty, oversized, or control-character keys with
    /// [`HermesError::Validation`].
    pub fn has_detached_result(&self, result_key: &str) -> HermesResult<bool> {
        validate_detached_result_field("result_key", result_key)?;
        let connection = self.lock()?;
        let exists: bool = connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM detached_results WHERE result_key = ?1)",
                params![result_key],
                |row| row.get(0),
            )
            .storage()?;
        Ok(exists)
    }

    /// Delete detached results recorded strictly before `cutoff_unix_ts`.
    ///
    /// Returns the number of removed rows.
    pub fn prune_detached_results_before(&self, cutoff_unix_ts: i64) -> HermesResult<usize> {
        let connection = self.lock()?;
        let deleted = connection
            .execute(
                "DELETE FROM detached_results WHERE recorded_at < ?1",
                params![cutoff_unix_ts],
            )
            .storage()?;
        Ok(deleted)
    }

    /// Append a message to a session and return its SQLite row ID.
    pub fn append_message(&self, session_id: &SessionId, msg: &Message) -> HermesResult<i64> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let row_id = insert_message_in_tx(&transaction, session_id, msg)?;
        transaction.commit().storage()?;
        Ok(row_id)
    }

    /// Load all messages for a session in transcript order.
    ///
    /// Fails closed with [`HermesError::Storage`] once the transcript's
    /// cumulative approximate payload bytes would exceed a 32 MiB in-memory
    /// budget (or its row count would exceed one million rows), so a hostile
    /// or corrupted database cannot exhaust process memory through an
    /// unbounded load.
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
                        tool_name, message_uid, display_kind, created_at, seq
                 FROM messages
                 WHERE session_id = ?1 AND seq > ?2
                 ORDER BY seq ASC, id ASC
                 LIMIT ?3 OFFSET ?4",
            )
            .storage()?;
        let rows = statement
            .query_map(
                params![session_id.as_str(), cursor, fetch_limit, offset],
                |row| Ok((message_from_row(row)?, row.get::<_, i64>(9)?)),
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
    /// changed. A message that carries a durable occurrence identity must still
    /// match it; legacy expectations without one compare the full message
    /// value, because a compression summary may be merged into a retained tail
    /// instead of creating a separate occurrence.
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
            if current.len() != expected.len()
                || current
                    .iter()
                    .zip(expected.iter())
                    .any(|(stored, wanted)| !stored_message_matches(stored, wanted))
            {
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
                        tool_call_id, tool_name, created_at, message_uid, display_kind
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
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
                        message.uid,
                        message.display_kind,
                    ],
                )
                .storage()?;
        }

        let after_count = messages.len();
        let now = encode_time(OffsetDateTime::now_utc());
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

    /// List up to 10,000 compression audit records for a session, newest first.
    pub fn list_compressions(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Vec<CompressionRecord>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {COMPRESSION_COLUMNS} FROM session_compressions \
             WHERE session_id = ?1 ORDER BY id DESC LIMIT {MAX_LIST_ROWS}"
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
        self.search_sessions_inner(None, query, limit, None)
    }

    /// Search root-session message content, keeping only sessions `scope`
    /// admits (judged on their stored platform, sender, and chat origin
    /// columns).
    ///
    /// The predicate is applied inside SQL before `LIMIT`, so an out-of-scope
    /// session's matches are neither exposed nor able to crowd out the
    /// caller's own results. `None` keeps every root session.
    pub fn search_sessions_scoped(
        &self,
        query: &str,
        limit: usize,
        scope: Option<&SenderScope>,
    ) -> HermesResult<Vec<SearchHit>> {
        self.search_sessions_inner(None, query, limit, scope)
    }

    /// Search a single session's transcript using SQLite FTS5, falling back to a
    /// literal LIKE lookup when no searchable tokens remain.
    ///
    /// Filtering occurs inside SQL prior to `LIMIT` so matches in other sessions
    /// are neither exposed nor able to crowd out the caller's own results.
    ///
    /// This lookup does not apply a sender scope. Callers serving user-facing
    /// requests must enforce `SenderScope` themselves or use
    /// [`StateStore::search_sessions_scoped`].
    pub fn search_session(
        &self,
        session_id: &SessionId,
        query: &str,
        limit: usize,
    ) -> HermesResult<Vec<SearchHit>> {
        self.search_sessions_inner(Some(session_id), query, limit, None)
    }

    fn search_sessions_inner(
        &self,
        session_filter: Option<&SessionId>,
        query: &str,
        limit: usize,
        scope: Option<&SenderScope>,
    ) -> HermesResult<Vec<SearchHit>> {
        let query = query.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let limit = usize_to_i64(limit)?;
        let scoped_id = session_filter.map(SessionId::as_str);
        let (scope_sql, scope_params) = sender_scope_predicate(scope, "s", 4);
        if let Some(fts_query) = sanitize_fts_query(query) {
            let connection = self.lock()?;
            let mut statement = connection
                .prepare(&format!(
                    "SELECT m.session_id, s.title,
                            snippet(messages_fts, 1, '', '', '...', 16),
                            bm25(messages_fts)
                     FROM messages_fts
                     JOIN messages m ON m.id = messages_fts.rowid
                     JOIN sessions s ON s.id = m.session_id
                     WHERE messages_fts MATCH ?1
                       AND ((?2 IS NULL AND s.parent_session_id IS NULL) OR m.session_id = ?2)
                       AND {scope_sql}
                     ORDER BY bm25(messages_fts), m.id
                     LIMIT ?3",
                ))
                .storage()?;
            let mut bound: Vec<&dyn rusqlite::ToSql> = vec![&fts_query, &scoped_id, &limit];
            bound.extend(scope_params.iter().map(|p| p as &dyn rusqlite::ToSql));
            let rows = statement
                .query_map(bound.as_slice(), search_hit_from_row)
                .storage()?;
            return rows.collect::<rusqlite::Result<Vec<_>>>().storage();
        }

        debug!(
            query,
            "FTS query had no searchable tokens; using LIKE fallback"
        );
        let escaped = escape_like(query);
        let pattern = format!("%{escaped}%");
        let probe_len = usize_to_i64(MAX_LIKE_SNIPPET_CHARS.saturating_add(1))?;
        let (scope_sql, scope_params) = sender_scope_predicate(scope, "s", 5);
        let connection = self.lock()?;
        let mut statement = connection
            .prepare(&format!(
                "SELECT m.session_id, s.title, substr(m.content, 1, ?4), 0.0
                 FROM messages m
                 JOIN sessions s ON s.id = m.session_id
                 WHERE m.content LIKE ?1 ESCAPE '\\'
                   AND ((?2 IS NULL AND s.parent_session_id IS NULL) OR m.session_id = ?2)
                   AND {scope_sql}
                 ORDER BY m.id DESC
                 LIMIT ?3",
            ))
            .storage()?;
        let mut bound: Vec<&dyn rusqlite::ToSql> = vec![&pattern, &scoped_id, &limit, &probe_len];
        bound.extend(scope_params.iter().map(|p| p as &dyn rusqlite::ToSql));
        let rows = statement
            .query_map(bound.as_slice(), search_hit_from_row)
            .storage()?;
        let mut hits = rows.collect::<rusqlite::Result<Vec<_>>>().storage()?;
        for hit in &mut hits {
            truncate_snippet_in_place(&mut hit.snippet, MAX_LIKE_SNIPPET_CHARS);
        }
        Ok(hits)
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
        let now = encode_time(OffsetDateTime::now_utc());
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

    /// List up to 10,000 memory entries, optionally filtered by scope.
    pub fn list_memory(&self, scope: Option<MemoryScope>) -> HermesResult<Vec<MemoryEntry>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             WHERE (?1 IS NULL OR scope = ?1) \
             ORDER BY scope ASC, updated_at DESC, key ASC LIMIT {MAX_LIST_ROWS}"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![scope.map(MemoryScope::as_str)], memory_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// List up to `limit` memory entries whose cumulative approximate field
    /// bytes do not exceed `max_bytes`, optionally filtered by scope.
    ///
    /// Enforces `LIMIT` in SQL so callers never scan or materialize the entire
    /// `memories` table. Returns an empty vector when `limit == 0` or
    /// `max_bytes == 0`.
    pub fn list_memory_bounded(
        &self,
        scope: Option<MemoryScope>,
        limit: usize,
        max_bytes: usize,
    ) -> HermesResult<Vec<MemoryEntry>> {
        if limit == 0 || max_bytes == 0 {
            return Ok(Vec::new());
        }
        let sql_limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let connection = self.lock()?;
        let query = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             WHERE (?1 IS NULL OR scope = ?1) \
             ORDER BY scope ASC, updated_at DESC, key ASC \
             LIMIT ?2"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(
                params![scope.map(MemoryScope::as_str), sql_limit],
                memory_from_row,
            )
            .storage()?;
        let mut entries = Vec::new();
        let mut used_bytes = 0_usize;
        for row in rows {
            let entry = row.storage()?;
            let entry_bytes = approx_memory_bytes(&entry);
            if used_bytes.saturating_add(entry_bytes) > max_bytes {
                break;
            }
            used_bytes = used_bytes.saturating_add(entry_bytes);
            entries.push(entry);
        }
        Ok(entries)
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

    /// Render up to `max_entries` memory entries as a deterministic markdown block,
    /// capped at [`MAX_MEMORY_BLOCK_BYTES`] on a valid UTF-8 boundary.
    ///
    /// Untrusted keys and content are neutralized first: keys collapse to a single
    /// line with markdown-significant characters replaced, and content lines that
    /// would start structural markdown are indented so they stay inside their
    /// memory list item instead of forging headings or sibling entries.
    pub fn render_memory_block(&self, max_entries: usize) -> HermesResult<String> {
        self.render_memory_block_with_budget(max_entries, MAX_MEMORY_BLOCK_BYTES)
    }

    pub(crate) fn render_memory_block_with_budget(
        &self,
        max_entries: usize,
        max_bytes: usize,
    ) -> HermesResult<String> {
        if !self.memory_enabled() || max_entries == 0 || max_bytes == 0 {
            return Ok(String::new());
        }
        let limit = i64::try_from(max_entries).unwrap_or(i64::MAX);
        let mut output = String::new();
        let mut active_scope = None;
        let connection = self.lock()?;
        let query = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             ORDER BY scope ASC, updated_at DESC, key ASC LIMIT ?1"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![limit], memory_from_row)
            .storage()?;
        for row in rows {
            let entry = row.storage()?;
            if output.is_empty() {
                output.push_str("# Memory");
                if output.len() > max_bytes {
                    output.truncate(output.floor_char_boundary(max_bytes));
                    return Ok(output);
                }
            }
            let key = sanitize_memory_key(&entry.key);
            let content = sanitize_memory_content(&entry.content);
            let body = content.trim();
            let mut prefix = String::new();
            if active_scope != Some(entry.scope) {
                let heading = match entry.scope {
                    MemoryScope::Agent => "Agent",
                    MemoryScope::User => "User",
                };
                prefix.push_str("\n\n## ");
                prefix.push_str(heading);
            }
            prefix.push_str("\n- **");
            prefix.push_str(&key);
            prefix.push_str("**: ");
            if output
                .len()
                .saturating_add(prefix.len())
                .saturating_add(body.len())
                <= max_bytes
            {
                output.push_str(&prefix);
                output.push_str(body);
                active_scope = Some(entry.scope);
                continue;
            }
            let ellipsis = "...";
            let min_needed = output
                .len()
                .saturating_add(prefix.len())
                .saturating_add(ellipsis.len());
            if min_needed <= max_bytes {
                let remaining = max_bytes - min_needed;
                let cut = body.floor_char_boundary(remaining);
                output.push_str(&prefix);
                output.push_str(&body[..cut]);
                output.push_str(ellipsis);
            }
            break;
        }
        Ok(output)
    }

    /// Insert or update a cron job definition.
    pub fn upsert_cron_job(&self, job: &CronJobRecord) -> HermesResult<()> {
        let connection = self.lock()?;
        execute_upsert_cron_job(&connection, job)
    }

    /// Atomically update a cron job's enabled state and next occurrence.
    ///
    /// Returns `false` when the job does not exist. Execution metadata is left unchanged.
    pub fn set_cron_job_enabled(
        &self,
        id: &str,
        enabled: bool,
        next_run_at: Option<OffsetDateTime>,
    ) -> HermesResult<bool> {
        let connection = self.lock()?;
        let enabled = i64::from(enabled);
        let next_run_at = next_run_at.map(encode_time);
        let updated = connection
            .execute(
                "UPDATE cron_jobs SET enabled = ?2, next_run_at = ?3, \
                 schedule_generation = schedule_generation + 1 WHERE id = ?1",
                params![id, enabled, next_run_at],
            )
            .storage()?;
        Ok(updated > 0)
    }

    /// Atomically insert or update a cron job inside an `IMMEDIATE` transaction while enforcing
    /// global (`max_total`) and per-session (`max_per_target`, for `Some(target)`) caps.
    ///
    /// Updating an existing job ID in place remains permitted even when a cap is reached; moving
    /// an existing job onto a different `target` still checks `max_per_target` on the destination.
    pub fn upsert_cron_job_bounded(
        &self,
        job: &CronJobRecord,
        max_total: usize,
        max_per_target: usize,
    ) -> HermesResult<()> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let existing_target: Option<Option<String>> = transaction
            .query_row(
                "SELECT target FROM cron_jobs WHERE id = ?1",
                params![job.id],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        let is_new = existing_target.is_none();
        if is_new {
            let total: i64 = transaction
                .query_row("SELECT COUNT(*) FROM cron_jobs", [], |row| row.get(0))
                .storage()?;
            let total_limit = i64::try_from(max_total).unwrap_or(i64::MAX);
            if total >= total_limit {
                return Err(HermesError::Validation(format!(
                    "maximum number of cron jobs ({max_total}) reached"
                )));
            }
        }
        let target_changed = existing_target
            .as_ref()
            .is_none_or(|old| old.as_deref() != job.target.as_deref());
        if target_changed && let Some(target) = job.target.as_deref() {
            let per_target: i64 = transaction
                .query_row(
                    "SELECT COUNT(*) FROM cron_jobs WHERE target = ?1",
                    params![target],
                    |row| row.get(0),
                )
                .storage()?;
            let target_limit = i64::try_from(max_per_target).unwrap_or(i64::MAX);
            if per_target >= target_limit {
                return Err(HermesError::Validation(format!(
                    "cron job limit of {max_per_target} per session reached"
                )));
            }
        }
        execute_upsert_cron_job(&transaction, job)?;
        transaction.commit().storage()?;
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

    /// List up to 10,000 configured cron jobs in creation order.
    pub fn list_cron_jobs(&self) -> HermesResult<Vec<CronJobRecord>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {CRON_JOB_COLUMNS} FROM cron_jobs \
             ORDER BY created_at ASC, id ASC LIMIT {MAX_LIST_ROWS}"
        );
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

    /// Atomically claim one enabled occurrence by advancing its schedule, generation, and
    /// cross-instance lease (`DEFAULT_CRON_LEASE_SECS`).
    ///
    /// Returns the new `schedule_generation` token when this caller claimed the
    /// occurrence, or `None` when the job was paused, deleted, already leased in flight,
    /// or claimed elsewhere.
    pub fn claim_scheduled_cron_job(
        &self,
        id: &str,
        scheduled_at: OffsetDateTime,
        next_run_at: OffsetDateTime,
    ) -> HermesResult<Option<i64>> {
        self.claim_scheduled_cron_job_with_lease(
            id,
            scheduled_at,
            next_run_at,
            OffsetDateTime::now_utc(),
            DEFAULT_CRON_LEASE_SECS,
        )
    }

    /// Atomically claim one enabled occurrence using an explicit reference clock `now` and
    /// lease duration `lease_secs` (passing `0` clears `in_flight_until`, e.g. when skipping
    /// a stale occurrence without executing it).
    pub fn claim_scheduled_cron_job_with_lease(
        &self,
        id: &str,
        scheduled_at: OffsetDateTime,
        next_run_at: OffsetDateTime,
        now: OffsetDateTime,
        lease_secs: u64,
    ) -> HermesResult<Option<i64>> {
        let scheduled_at = encode_time(scheduled_at);
        let next_run_at = encode_time(next_run_at);
        let now_encoded = encode_time(now);
        let in_flight_until = if lease_secs == 0 {
            None
        } else {
            let clamped_secs = i64::try_from(lease_secs).unwrap_or(i64::MAX);
            let delta = TimeDuration::seconds(clamped_secs);
            let until = now
                .checked_add(delta)
                .unwrap_or_else(|| time::PrimitiveDateTime::MAX.assume_utc());
            // Keep year <= 9999 so RFC 3339 timestamps compare lexicographically in SQLite.
            let max_rfc3339 =
                OffsetDateTime::from_unix_timestamp_nanos(253_402_300_799_999_999_999_i128)
                    .unwrap_or(until);
            Some(encode_time(until.min(max_rfc3339)))
        };
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let generation = transaction
            .query_row(
                "UPDATE cron_jobs
                 SET next_run_at = ?3,
                     schedule_generation = schedule_generation + 1,
                     in_flight_until = ?5
                 WHERE id = ?1
                   AND enabled = 1
                   AND next_run_at IS ?2
                   AND (in_flight_until IS NULL OR in_flight_until <= ?4)
                 RETURNING schedule_generation",
                params![id, scheduled_at, next_run_at, now_encoded, in_flight_until],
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
        prune_cron_runs_for_job(&transaction, job_id, MAX_CRON_RUNS_PER_JOB)?;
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

    /// Record a claimed occurrence, clear its `in_flight_until` lease, and retain the most recent
    /// [`MAX_CRON_RUNS_PER_JOB`] history rows.
    ///
    /// Performs the conditional `schedule_generation` update before inserting into `cron_runs`
    /// so deleted, paused, or superseded claims return `Ok(None)` without writing stale rows.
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
        let started_at = encode_time(run.started_at);
        let finished_at = run.finished_at.map(encode_time);
        let changed = transaction
            .execute(
                "UPDATE cron_jobs \
                 SET last_run_at = ?2, last_status = ?3, in_flight_until = NULL \
                 WHERE id = ?1 AND enabled = 1 AND schedule_generation = ?4",
                params![job_id, started_at, run.status, claim_generation],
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
        prune_cron_runs_for_job(&transaction, job_id, MAX_CRON_RUNS_PER_JOB)?;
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
        scheduled_at: OffsetDateTime,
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
                     in_flight_until = NULL, schedule_generation = schedule_generation + 1 \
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
        prune_cron_runs_for_job(&transaction, job_id, MAX_CRON_RUNS_PER_JOB)?;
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
    /// Refuses symlink destinations and destinations that resolve to the same
    /// canonical path as, or share a Unix `(dev, ino)` identity with, the live
    /// database file or its `-wal`/`-shm`/`-journal` sidecars. The destination's
    /// parent directory is always validated through [`ensure_private_dir`]
    /// (which never tightens the current working directory itself when `dest`
    /// is a bare relative filename). The snapshot is staged inside a freshly
    /// created `0700` sibling subdirectory under a fixed-length UUID filename
    /// (avoiding both umask exposure and `ENAMETOOLONG` for long destination
    /// basenames). The staged file is tightened to `0600` via its opened
    /// descriptor before renaming into `dest`.
    pub fn backup_to(&self, dest: &Path) -> HermesResult<()> {
        if dest.file_name().is_none() {
            return Err(HermesError::Validation(format!(
                "backup destination has no file name: {}",
                dest.display()
            )));
        }
        reject_symlink_backup_dest(dest)?;
        let live_path = {
            let connection = self.lock()?;
            live_database_path(&connection)?
        };
        if let Some(live_path) = live_path {
            reject_live_database_backup_dest(dest, &live_path)?;
        }
        let explicit_parent = dest
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        let parent = explicit_parent.unwrap_or(Path::new("."));
        ensure_private_dir(parent)?;
        let backup_id = Uuid::new_v4().simple();
        let staging_dir = parent.join(format!(".hermes-bak-{backup_id}"));
        create_private_staging_dir(&staging_dir)?;
        let _staging_guard = StagingDirGuard(&staging_dir);
        let temp_path = staging_dir.join(format!(".backup.{backup_id}"));
        let temp_sql = temp_path.to_str().ok_or_else(|| {
            HermesError::Validation(format!(
                "backup temporary path is not valid UTF-8: {}",
                temp_path.display()
            ))
        })?;

        let connection = self.lock()?;
        connection
            .execute("VACUUM INTO ?1", params![temp_sql])
            .storage()?;
        tighten_existing_file_mode(&temp_path, true)?;
        reject_symlink_backup_dest(dest)?;
        fs::rename(&temp_path, dest)?;
        debug!(path = %dest.display(), "wrote Hermes state backup");
        Ok(())
    }

    /// Quarantine a closed database's `-wal` sidecar and remove a regular `-shm` sidecar.
    ///
    /// Refuses with [`HermesError::Security`] when `db_path`, `<db>-wal`, or `<db>-shm`
    /// is a symbolic link, or when the `-wal` path is not a regular file. Returns
    /// `Ok(None)` when no `-wal` sidecar exists. Otherwise the `-wal` file is opened
    /// without following symlinks, tightened to `0600`, and atomically hard-linked in
    /// the same directory to `<db>-wal.corrupt.<unix_ts>`, failing closed if that
    /// destination already exists. The original path is removed only after its
    /// `(dev, ino)` identity is re-verified. A regular `-shm` sidecar is then removed;
    /// symbolic links are never followed.
    pub fn quarantine_wal_sidecar(db_path: &Path) -> HermesResult<Option<PathBuf>> {
        quarantine_wal_sidecar_at(db_path, OffsetDateTime::now_utc().unix_timestamp())
    }

    /// Lock the database connection, converting mutex poisoning into an error.
    fn lock(&self) -> HermesResult<MutexGuard<'_, Connection>> {
        self.connection.lock().map_err(|_| {
            HermesError::Storage("state database connection mutex is poisoned".to_owned())
        })
    }
}

/// Load a session's full transcript through `connection`, bounded by
/// [`MAX_LOAD_MESSAGES_BYTES`] and [`MAX_LOAD_MESSAGES_ROWS`].
///
/// Used by compare-and-swap transcript replacement, which must hold the stored
/// transcript next to the caller's expectation; oversized transcripts fail with
/// [`HermesError::Storage`] instead of being materialized.
fn load_connection_messages(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Vec<Message>> {
    let mut statement = connection
        .prepare(
            "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                    tool_name, message_uid, display_kind, created_at
             FROM messages WHERE session_id = ?1 ORDER BY seq ASC, id ASC",
        )
        .storage()?;
    let rows = statement
        .query_map(params![session_id.as_str()], message_from_row)
        .storage()?;
    let mut messages = Vec::new();
    let mut used_bytes = 0_usize;
    for row in rows {
        let message = row.storage()?;
        let message_bytes = approx_message_bytes(&message);
        if messages.len() >= MAX_LOAD_MESSAGES_ROWS
            || used_bytes.saturating_add(message_bytes) > MAX_LOAD_MESSAGES_BYTES
        {
            return Err(HermesError::Storage(
                "session transcript exceeds maximum in-memory load budget".to_owned(),
            ));
        }
        used_bytes = used_bytes.saturating_add(message_bytes);
        messages.push(message);
    }
    Ok(messages)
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

fn validate_response_field(field: &str, value: &str) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "response {field} must not be empty"
        )));
    }
    if value.len() > MAX_RESPONSE_FIELD_BYTES {
        return Err(HermesError::Validation(format!(
            "response {field} must not exceed {MAX_RESPONSE_FIELD_BYTES} bytes"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "response {field} must not contain control characters"
        )));
    }
    Ok(())
}

fn validate_detached_result_field(field: &str, value: &str) -> HermesResult<()> {
    if value.is_empty() {
        return Err(HermesError::Validation(format!(
            "detached result {field} must not be empty"
        )));
    }
    if value.len() > MAX_DETACHED_RESULT_FIELD_BYTES {
        return Err(HermesError::Validation(format!(
            "detached result {field} must not exceed {MAX_DETACHED_RESULT_FIELD_BYTES} bytes"
        )));
    }
    if value.chars().any(char::is_control) || value.contains('\0') {
        return Err(HermesError::Validation(format!(
            "detached result {field} must not contain control characters or NUL"
        )));
    }
    Ok(())
}

fn validate_detached_payload_sha256(payload_sha256: &str) -> HermesResult<()> {
    if payload_sha256.len() != DETACHED_RESULT_SHA256_HEX_LEN
        || !payload_sha256
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(HermesError::Validation(format!(
            "detached result payload_sha256 must be exactly {DETACHED_RESULT_SHA256_HEX_LEN} lowercase hex characters"
        )));
    }
    Ok(())
}

fn map_response_insert_error(
    error: &rusqlite::Error,
    response_id: &str,
    session_id: &SessionId,
) -> HermesError {
    if let rusqlite::Error::SqliteFailure(sqlite_err, _) = error
        && sqlite_err.code == rusqlite::ErrorCode::ConstraintViolation
    {
        return match sqlite_err.extended_code {
            rusqlite::ffi::SQLITE_CONSTRAINT_PRIMARYKEY
            | rusqlite::ffi::SQLITE_CONSTRAINT_UNIQUE => {
                HermesError::Conflict(format!("response {response_id} already exists"))
            }
            rusqlite::ffi::SQLITE_CONSTRAINT_FOREIGNKEY => {
                HermesError::NotFound(format!("session {session_id}"))
            }
            _ => HermesError::Validation("response violates storage constraint".to_owned()),
        };
    }
    HermesError::Storage(error.to_string())
}

fn response_from_row(row: &Row<'_>) -> rusqlite::Result<StoredResponse> {
    Ok(StoredResponse {
        id: row.get(0)?,
        session_id: SessionId(row.get(1)?),
        model: row.get(2)?,
        status: row.get(3)?,
        payload_json: row.get(4)?,
        created_at: column_time(row, 5)?,
    })
}

fn fork_title(source_title: &str, override_title: Option<&str>) -> String {
    let source_title = source_title.trim();
    let candidate = match override_title.map(str::trim) {
        Some(title) if !title.is_empty() => title.to_owned(),
        _ => format!("{source_title} (fork)"),
    };
    let sanitized: String = candidate
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect();
    let collapsed = sanitized.split_whitespace().collect::<Vec<_>>().join(" ");
    let collapsed = if collapsed.is_empty() {
        "Fork".to_owned()
    } else {
        collapsed
    };
    collapsed.chars().take(MAX_FORK_TITLE_CHARS).collect()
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
        images: Vec::new(),
        videos: Vec::new(),
        reasoning: row.get(2)?,
        tool_calls,
        tool_call_id: row.get(4)?,
        name: row.get(5)?,
        display_kind: row.get(7)?,
        uid: row.get(6)?,
        created_at: column_time(row, 8)?,
    })
}

fn stored_message_matches(stored: &Message, wanted: &Message) -> bool {
    stored.role == wanted.role
        && stored.content == wanted.content
        && stored.reasoning == wanted.reasoning
        && stored.tool_calls == wanted.tool_calls
        && stored.tool_call_id == wanted.tool_call_id
        && stored.name == wanted.name
        && (wanted.uid.is_none() || stored.uid == wanted.uid)
        && stored.created_at == wanted.created_at
}

/// Collapse an untrusted memory key onto one safe line for markdown rendering.
///
/// Control characters, whitespace runs, and the markdown-significant characters
/// `*`, `` ` ``, `#`, `[`, and `]` are replaced with single spaces, so a key can
/// neither forge bold/heading/link structure nor spill onto its own line. Keys
/// that sanitize away entirely fall back to `entry`.
fn sanitize_memory_key(key: &str) -> String {
    let mut sanitized = String::with_capacity(key.len());
    let mut pending_space = false;
    for ch in key.chars() {
        if ch.is_control() || ch.is_whitespace() || matches!(ch, '*' | '`' | '#' | '[' | ']') {
            pending_space = true;
            continue;
        }
        if pending_space && !sanitized.is_empty() {
            sanitized.push(' ');
        }
        pending_space = false;
        sanitized.push(ch);
    }
    if sanitized.is_empty() {
        "entry".to_owned()
    } else {
        sanitized
    }
}

/// Whether a line's leading text would begin structural markdown — headings,
/// ordered/unordered list items, quotes, tilde/backtick code fences, or
/// setext/thematic rules — once it starts a rendered line.
fn starts_structural_markdown(line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#')
        || matches!(trimmed, "-" | "*" | "+")
        || trimmed.starts_with("- ")
        || trimmed.starts_with("-\t")
        || trimmed.starts_with("* ")
        || trimmed.starts_with("*\t")
        || trimmed.starts_with("+ ")
        || trimmed.starts_with("+\t")
        || trimmed.starts_with('>')
        || trimmed.starts_with("---")
        || trimmed.starts_with("===")
        || trimmed.starts_with("```")
        || trimmed.starts_with("~~~")
    {
        return true;
    }
    let digits = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0
        && trimmed
            .as_bytes()
            .get(digits)
            .is_some_and(|byte| matches!(byte, b'.' | b')'))
        && trimmed
            .as_bytes()
            .get(digits + 1)
            .is_none_or(|byte| matches!(byte, b' ' | b'\t'))
}

/// Neutralize untrusted memory content for markdown rendering.
///
/// `\n` is kept and `\r` becomes `\n`; every other control character becomes a
/// space. Every continuation line (`index > 0`) is prefixed with two spaces so
/// nothing — including plain paragraphs after blank lines, ordered lists, or
/// tilde/backtick fences — can break out to column 0 of the `# Memory` block.
/// Leading structural markdown tokens on continuation lines are also escaped
/// with a backslash so nested headings, lists, quotes, or fences cannot forge
/// prompt structure inside the list item.
fn sanitize_memory_content(content: &str) -> String {
    let mut normalized = String::with_capacity(content.len());
    for ch in content.chars() {
        match ch {
            '\n' | '\r' => normalized.push('\n'),
            _ if ch.is_control() => normalized.push(' '),
            _ => normalized.push(ch),
        }
    }
    let mut sanitized = String::with_capacity(normalized.len());
    for (index, line) in normalized.split('\n').enumerate() {
        if index > 0 {
            sanitized.push_str("\n  ");
            if starts_structural_markdown(line) {
                let trimmed = line.trim_start();
                let indent_len = line.len() - trimmed.len();
                sanitized.push_str(&line[..indent_len]);
                sanitized.push('\\');
                sanitized.push_str(trimmed);
            } else {
                sanitized.push_str(line);
            }
        } else if starts_structural_markdown(line) {
            sanitized.push_str("  \\");
            sanitized.push_str(line.trim_start());
        } else {
            sanitized.push_str(line);
        }
    }
    sanitized
}

fn approx_memory_bytes(entry: &MemoryEntry) -> usize {
    let tags_bytes: usize = entry
        .tags
        .iter()
        .map(String::len)
        .fold(0_usize, usize::saturating_add);
    entry
        .id
        .len()
        .saturating_add(entry.scope.as_str().len())
        .saturating_add(entry.key.len())
        .saturating_add(entry.content.len())
        .saturating_add(tags_bytes)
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
    let image_bytes = message.images.iter().fold(0_usize, |total, image| {
        total
            .saturating_add(image.media_type.len())
            .saturating_add(image.data_base64.len())
            .saturating_add(image.detail.as_ref().map_or(0, String::len))
    });
    message
        .content
        .len()
        .saturating_add(message.reasoning.as_ref().map_or(0, String::len))
        .saturating_add(message.tool_call_id.as_ref().map_or(0, String::len))
        .saturating_add(message.name.as_ref().map_or(0, String::len))
        .saturating_add(message.uid.as_ref().map_or(0, String::len))
        .saturating_add(message.display_kind.as_ref().map_or(0, String::len))
        .saturating_add(tool_bytes)
        .saturating_add(image_bytes)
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

fn column_time(row: &Row<'_>, column: usize) -> rusqlite::Result<OffsetDateTime> {
    let raw: String = row.get(column)?;
    parse_time(column, &raw)
}

fn column_optional_time(row: &Row<'_>, column: usize) -> rusqlite::Result<Option<OffsetDateTime>> {
    let raw: Option<String> = row.get(column)?;
    raw.map_or(Ok(None), |value| parse_time(column, &value).map(Some))
}

fn parse_time(column: usize, raw: &str) -> rusqlite::Result<OffsetDateTime> {
    OffsetDateTime::parse(raw, &Rfc3339)
        .map(|value| value.to_offset(UtcOffset::UTC))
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

fn encode_time(value: OffsetDateTime) -> String {
    let value = value.to_offset(UtcOffset::UTC);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:09}Z",
        value.year(),
        u8::from(value.month()),
        value.day(),
        value.hour(),
        value.minute(),
        value.second(),
        value.nanosecond()
    )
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

/// Build the SQL predicate (and its bound parameters, in order) that keeps
/// only sessions `scope` admits, judged on the sessions row aliased `alias`
/// (same rule as [`SenderScope::admits`]).
///
/// `None` matches every row. A blank scope `user_id` matches nothing, and a row
/// with no stored `user_id` never equals one. The predicate binds exactly three
/// parameters (`start`, `start + 1`, `start + 2`), numbered to follow the
/// caller's own bindings.
fn sender_scope_predicate(
    scope: Option<&SenderScope>,
    alias: &str,
    start: usize,
) -> (String, Vec<String>) {
    let Some(scope) = scope else {
        return ("1=1".to_owned(), Vec::new());
    };
    if scope.user_id.is_empty() {
        return ("1=0".to_owned(), Vec::new());
    }
    let dm_clause = if scope.include_dms {
        format!(" OR {alias}.chat_type = 'dm'")
    } else {
        String::new()
    };
    (
        format!(
            "({alias}.platform = ?{start} AND {alias}.user_id = ?{next} \
             AND ({alias}.chat_id = ?{after}{dm_clause}))",
            next = start + 1,
            after = start + 2,
        ),
        vec![
            scope.source.clone(),
            scope.user_id.clone(),
            scope.chat_id.clone(),
        ],
    )
}

/// Normalize one origin column value: trimmed, empty becomes SQL `NULL`.
fn normalized_origin_value(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn insert_session_row(
    connection: &Connection,
    meta: &SessionMetadata,
    ignore_conflict: bool,
) -> HermesResult<bool> {
    let input_tokens = u64_to_i64(meta.usage.input_tokens)?;
    let output_tokens = u64_to_i64(meta.usage.output_tokens)?;
    let cache_read_tokens = u64_to_i64(meta.usage.cache_read_tokens)?;
    let cache_write_tokens = u64_to_i64(meta.usage.cache_write_tokens)?;
    let reasoning_tokens = u64_to_i64(meta.usage.reasoning_tokens)?;
    let message_count = usize_to_i64(meta.message_count)?;
    let parent_session_id = meta.parent_session_id.as_ref().map(SessionId::as_str);
    let created_at = encode_time(meta.created_at);
    let updated_at = encode_time(meta.updated_at);
    let conflict_action = if ignore_conflict {
        "ON CONFLICT(id) DO NOTHING"
    } else {
        ""
    };
    let sql = format!(
        "INSERT INTO sessions (
            id, title, platform, provider, model, cwd, parent_session_id,
            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
            reasoning_tokens, message_count, created_at, updated_at
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15
        ) {conflict_action}"
    );
    let changed = connection
        .execute(
            &sql,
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
    Ok(changed > 0)
}

fn insert_message_in_tx(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    msg: &Message,
) -> HermesResult<i64> {
    if !msg.videos.is_empty() {
        return Err(HermesError::Validation(
            "persisting raw video attachments in session history is not supported".to_owned(),
        ));
    }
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
                tool_call_id, tool_name, created_at, message_uid, display_kind
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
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
                msg.uid,
                msg.display_kind,
            ],
        )
        .storage()?;
    let row_id = transaction.last_insert_rowid();
    let updated_at = encode_time(OffsetDateTime::now_utc());
    transaction
        .execute(
            "UPDATE sessions SET message_count = message_count + 1, updated_at = ?2 \
             WHERE id = ?1",
            params![session_id.as_str(), updated_at],
        )
        .storage()?;
    Ok(row_id)
}

fn execute_upsert_cron_job(connection: &Connection, job: &CronJobRecord) -> HermesResult<()> {
    let next_run_at = job.next_run_at.map(encode_time);
    let last_run_at = job.last_run_at.map(encode_time);
    let created_at = encode_time(job.created_at);
    let enabled = i64::from(job.enabled);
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

fn prune_cron_runs_for_job(
    transaction: &Transaction<'_>,
    job_id: &str,
    keep: usize,
) -> HermesResult<()> {
    let keep = usize_to_i64(keep)?;
    transaction
        .execute(
            "DELETE FROM cron_runs
             WHERE job_id = ?1
               AND id NOT IN (
                   SELECT id FROM cron_runs
                   WHERE job_id = ?1
                   ORDER BY started_at DESC, id DESC
                   LIMIT ?2
               )",
            params![job_id, keep],
        )
        .storage()?;
    Ok(())
}

fn truncate_snippet_in_place(snippet: &mut String, max_chars: usize) {
    if let Some((byte_idx, _)) = snippet.char_indices().nth(max_chars) {
        snippet.truncate(byte_idx);
        snippet.push_str("...");
    }
}

struct StagingDirGuard<'a>(&'a Path);

impl Drop for StagingDirGuard<'_> {
    fn drop(&mut self) {
        match fs::remove_dir_all(self.0) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => {
                warn!(
                    path = %self.0.display(),
                    error = %error,
                    "failed to remove temporary backup staging directory"
                );
            }
        }
    }
}

fn reject_symlink_backup_dest(dest: &Path) -> HermesResult<()> {
    match fs::symlink_metadata(dest) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink backup destination: {}",
            dest.display()
        ))),
        Ok(metadata) if metadata.is_dir() => Err(HermesError::Validation(format!(
            "backup destination is a directory: {}",
            dest.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Return the live `main` database file path, or `None` for in-memory stores.
fn live_database_path(connection: &Connection) -> HermesResult<Option<PathBuf>> {
    let (name, file): (String, Option<String>) = connection
        .query_row("PRAGMA database_list", [], |row| {
            Ok((row.get(1)?, row.get(2)?))
        })
        .storage()?;
    if name != "main" {
        return Err(HermesError::Storage(format!(
            "expected primary database `main`, found `{name}`"
        )));
    }
    Ok(file
        .filter(|file| !file.trim().is_empty())
        .map(PathBuf::from))
}

/// Resolve `path` to a comparable canonical form even when it does not exist
/// yet, by canonicalizing its parent directory and re-attaching the file name.
fn resolved_target_path(path: &Path) -> Option<PathBuf> {
    if let Ok(canonical) = fs::canonicalize(path) {
        return Some(canonical);
    }
    let file_name = path.file_name()?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let canonical_parent = fs::canonicalize(parent).ok()?;
    Some(canonical_parent.join(file_name))
}

/// Reject backup destinations that would clobber the live database file or one
/// of its SQLite sidecars, comparing both resolved paths and Unix inode
/// identity so exact, redundant-relative, and hard-linked aliases all fail.
fn reject_live_database_backup_dest(dest: &Path, live_path: &Path) -> HermesResult<()> {
    let mut guarded_paths = vec![live_path.to_path_buf()];
    for suffix in SQLITE_SIDECARS {
        guarded_paths.push(sidecar_path(live_path, suffix));
    }
    if let Some(dest_resolved) = resolved_target_path(dest)
        && guarded_paths
            .iter()
            .filter_map(|guarded| resolved_target_path(guarded))
            .any(|guarded| guarded == dest_resolved)
    {
        return Err(HermesError::Validation(format!(
            "backup destination resolves to the live state database: {}",
            dest.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if let Ok(dest_metadata) = fs::metadata(dest) {
            let shared_identity = guarded_paths.iter().any(|guarded| {
                fs::metadata(guarded).is_ok_and(|metadata| {
                    metadata.is_file()
                        && metadata.dev() == dest_metadata.dev()
                        && metadata.ino() == dest_metadata.ino()
                })
            });
            if shared_identity {
                return Err(HermesError::Validation(format!(
                    "backup destination aliases the live state database: {}",
                    dest.display()
                )));
            }
        }
    }
    Ok(())
}

/// Return `true` only for [`HermesError::Storage`] messages that identify SQLite
/// database corruption.
///
/// Matching is ASCII case-insensitive and recognizes SQLite's malformed-image and
/// not-a-database text, its `SQLITE_CORRUPT` and `SQLITE_NOTADB` code names, and
/// the phrase `database corrupt`. Permission, symlink, and generic I/O errors do
/// not match.
fn is_sqlite_corruption_error(err: &HermesError) -> bool {
    const CORRUPTION_MARKERS: [&str; 5] = [
        "database disk image is malformed",
        "file is not a database",
        "sqlite_corrupt",
        "sqlite_notadb",
        "database corrupt",
    ];
    let HermesError::Storage(message) = err else {
        return false;
    };
    let message = message.to_ascii_lowercase();
    CORRUPTION_MARKERS
        .iter()
        .any(|marker| message.contains(*marker))
}

fn sidecar_path(db_path: &Path, suffix: &str) -> PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn quarantine_wal_sidecar_at(db_path: &Path, unix_ts: i64) -> HermesResult<Option<PathBuf>> {
    let wal_path = sidecar_path(db_path, "-wal");
    let shm_path = sidecar_path(db_path, "-shm");

    reject_symlink_path(db_path, "state database")?;
    reject_symlink_path(&wal_path, "WAL sidecar")?;
    reject_symlink_path(&shm_path, "SHM sidecar")?;

    let Some(wal_file) = open_wal_sidecar_for_quarantine(&wal_path)? else {
        return Ok(None);
    };
    // Keep the opened file alive so its inode identity cannot be recycled during checks.
    let wal_metadata = wal_file.metadata()?;
    // A second hard link to the WAL inode would survive the quarantine below and
    // keep the quarantined bytes reachable and writable elsewhere, so re-verify
    // through the open descriptor immediately before linking (the link itself
    // legitimately raises `nlink` to 2 right after).
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if wal_file.metadata()?.nlink() != 1 {
            return Err(HermesError::Security(format!(
                "refusing hard-linked WAL sidecar: {}",
                wal_path.display()
            )));
        }
    }
    let quarantined_path = sidecar_path(&wal_path, &format!(".corrupt.{unix_ts}"));

    // `hard_link` is atomic and never replaces an existing destination.
    match fs::hard_link(&wal_path, &quarantined_path) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            return Err(HermesError::Conflict(format!(
                "WAL quarantine destination already exists: {}",
                quarantined_path.display()
            )));
        }
        Err(error) => return Err(error.into()),
    }

    let quarantined_metadata = fs::symlink_metadata(&quarantined_path)?;
    if !wal_sidecar_identity_matches(&quarantined_metadata, &wal_metadata) {
        // The hard link succeeded, so `quarantined_path` was created by us and can be
        // removed safely; never touch `wal_path` when the linked inode is unexpected.
        match fs::remove_file(&quarantined_path) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => {
                warn!(
                    path = %quarantined_path.display(),
                    error = %error,
                    "failed to remove mismatched WAL quarantine link"
                );
            }
        }
        return Err(HermesError::Security(format!(
            "quarantined WAL link does not match opened sidecar: {}",
            quarantined_path.display()
        )));
    }

    let wal_path_metadata = fs::symlink_metadata(&wal_path)?;
    if !wal_sidecar_identity_matches(&wal_path_metadata, &wal_metadata) {
        return Err(HermesError::Security(format!(
            "WAL sidecar changed during quarantine: {}",
            wal_path.display()
        )));
    }
    fs::remove_file(&wal_path)?;

    match fs::symlink_metadata(&shm_path) {
        Ok(metadata) if metadata.is_file() => match fs::remove_file(&shm_path) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        },
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "refusing symlink SHM sidecar: {}",
                shm_path.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    debug!(
        db = %db_path.display(),
        wal = %quarantined_path.display(),
        "quarantined WAL sidecar"
    );
    Ok(Some(quarantined_path))
}

#[cfg(unix)]
fn open_wal_sidecar_for_quarantine(path: &Path) -> HermesResult<Option<fs::File>> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    let file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(map_nofollow_open_error(path, error)),
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular WAL sidecar: {}",
            path.display()
        )));
    }
    if metadata.nlink() > 1 {
        return Err(HermesError::Security(format!(
            "refusing hard-linked WAL sidecar: {}",
            path.display()
        )));
    }
    if metadata.permissions().mode() & 0o777 != 0o600 {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    Ok(Some(file))
}

#[cfg(not(unix))]
fn open_wal_sidecar_for_quarantine(path: &Path) -> HermesResult<Option<fs::File>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "refusing symlink WAL sidecar: {}",
                path.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let file = match fs::OpenOptions::new().read(true).open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular WAL sidecar: {}",
            path.display()
        )));
    }
    Ok(Some(file))
}

#[cfg(unix)]
fn wal_sidecar_identity_matches(metadata: &fs::Metadata, opened: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;

    metadata.is_file() && metadata.dev() == opened.dev() && metadata.ino() == opened.ino()
}

#[cfg(not(unix))]
fn wal_sidecar_identity_matches(metadata: &fs::Metadata, opened: &fs::Metadata) -> bool {
    let _ = opened;
    metadata.is_file()
}

fn reject_symlink_path(path: &Path, description: &str) -> HermesResult<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink {description}: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn reject_symlink_sidecar(db_path: &Path, suffix: &str) -> HermesResult<()> {
    let path = sidecar_path(db_path, suffix);
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink database sidecar: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn harden_sqlite_sidecars(db_path: &Path) -> HermesResult<()> {
    for suffix in SQLITE_SIDECARS {
        reject_symlink_sidecar(db_path, suffix)?;
        tighten_existing_file_mode(&sidecar_path(db_path, suffix), false)?;
    }
    Ok(())
}

fn tighten_sidecar_if_regular(db_path: &Path, suffix: &str) {
    let path = sidecar_path(db_path, suffix);
    if let Err(error) = tighten_existing_file_mode(&path, false) {
        warn!(
            path = %path.display(),
            error = %error,
            "failed to tighten permissions on database sidecar"
        );
    }
}

#[cfg(unix)]
const fn unix_nofollow_nonblock_flags() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const FLAGS: i32 = 0x0100 | 0x0004; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
        )
    ))]
    const FLAGS: i32 = 0x8000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const FLAGS: i32 = 0x0002_0000 | 0x0080; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x4000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64",
            )
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv64",
            )
        ),
    )))]
    compile_error!("unsupported Unix target for O_NOFOLLOW | O_NONBLOCK");

    FLAGS
}

#[cfg(unix)]
fn is_nofollow_errno(code: Option<i32>) -> bool {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "dragonfly",
        target_os = "openbsd",
    ))]
    const CODES: &[i32] = &[62]; // ELOOP

    #[cfg(target_os = "freebsd")]
    const CODES: &[i32] = &[62, 31]; // ELOOP, EMLINK

    #[cfg(target_os = "netbsd")]
    const CODES: &[i32] = &[62, 79]; // ELOOP, EFTYPE

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "mips", target_arch = "mips64")
    ))]
    const CODES: &[i32] = &[90]; // ELOOP

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const CODES: &[i32] = &[62]; // ELOOP

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64",
        ))
    ))]
    const CODES: &[i32] = &[40]; // ELOOP

    code.is_some_and(|raw| CODES.contains(&raw))
}

#[cfg(unix)]
fn map_nofollow_open_error(path: &Path, error: std::io::Error) -> HermesError {
    if is_nofollow_errno(error.raw_os_error())
        || fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
    {
        return HermesError::Security(format!(
            "refusing symlink state database: {}",
            path.display()
        ));
    }
    error.into()
}

#[cfg(unix)]
fn create_private_staging_dir(path: &Path) -> HermesResult<()> {
    use std::os::unix::fs::DirBuilderExt;

    fs::DirBuilder::new().mode(0o700).create(path)?;
    Ok(())
}

#[cfg(not(unix))]
fn create_private_staging_dir(path: &Path) -> HermesResult<()> {
    fs::create_dir(path)?;
    Ok(())
}

#[cfg(unix)]
fn prepare_private_database_file(path: &Path) -> HermesResult<()> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    let flags = unix_nofollow_nonblock_flags();
    match fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .custom_flags(flags)
        .open(path)
    {
        Ok(file) => {
            let metadata = file.metadata()?;
            if metadata.nlink() > 1 {
                return Err(HermesError::Security(format!(
                    "refusing hard-linked state database: {}",
                    path.display()
                )));
            }
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            Ok(())
        }
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            tighten_existing_file_mode(path, true)
        }
        Err(error) => Err(map_nofollow_open_error(path, error)),
    }
}

#[cfg(not(unix))]
fn prepare_private_database_file(path: &Path) -> HermesResult<()> {
    if let Ok(metadata) = fs::symlink_metadata(path)
        && metadata.file_type().is_symlink()
    {
        return Err(HermesError::Security(format!(
            "refusing symlink state database: {}",
            path.display()
        )));
    }
    match fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
    {
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            tighten_existing_file_mode(path, true)
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(unix)]
fn tighten_existing_file_mode(path: &Path, must_exist: bool) -> HermesResult<()> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    let file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
    {
        Ok(file) => file,
        Err(error) if !must_exist && error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(map_nofollow_open_error(path, error)),
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular state database: {}",
            path.display()
        )));
    }
    if metadata.nlink() > 1 {
        return Err(HermesError::Security(format!(
            "refusing hard-linked state database: {}",
            path.display()
        )));
    }
    if metadata.permissions().mode() & 0o777 != 0o600 {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn tighten_existing_file_mode(path: &Path, must_exist: bool) -> HermesResult<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if !must_exist && error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink state database: {}",
            path.display()
        )));
    }
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular state database: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use hermes_core::STEER_DISPLAY_KIND;

    use super::*;

    #[test]
    fn compression_cas_ignores_transient_display_kind() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("compression-cas-display-kind".to_owned());
        let timestamp = OffsetDateTime::UNIX_EPOCH;
        let session = SessionMetadata {
            id: session_id.clone(),
            title: "Compression CAS".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: timestamp,
            updated_at: timestamp,
        };
        store.create_session(&session)?;
        store.append_message(&session_id, &Message::user("prompt"))?;
        store.append_message(&session_id, &Message::assistant("reply", None, Vec::new()))?;
        let stored = store.load_messages(&session_id)?;
        assert_eq!(stored.len(), 2);

        let mut tagged = stored.clone();
        tagged[0].display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        let replacement = vec![Message::user("summary")];

        let mut content_mismatch = tagged.clone();
        content_mismatch[0].content.push_str(" changed");
        assert!(!store.replace_messages_compressed_if_unchanged(
            &session_id,
            &content_mismatch,
            &replacement,
            "summary",
        )?);
        assert_eq!(store.load_messages(&session_id)?, stored);

        let mut role_mismatch = tagged.clone();
        role_mismatch[0].role = Role::Assistant;
        assert!(!store.replace_messages_compressed_if_unchanged(
            &session_id,
            &role_mismatch,
            &replacement,
            "summary",
        )?);
        assert_eq!(store.load_messages(&session_id)?, stored);

        let mut timestamp_mismatch = tagged.clone();
        timestamp_mismatch[0].created_at += TimeDuration::NANOSECOND;
        assert!(!store.replace_messages_compressed_if_unchanged(
            &session_id,
            &timestamp_mismatch,
            &replacement,
            "summary",
        )?);
        assert_eq!(store.load_messages(&session_id)?, stored);

        assert!(!store.replace_messages_compressed_if_unchanged(
            &session_id,
            &tagged[..1],
            &replacement,
            "summary",
        )?);
        assert_eq!(store.load_messages(&session_id)?, stored);

        assert!(store.replace_messages_compressed_if_unchanged(
            &session_id,
            &tagged,
            &replacement,
            "summary",
        )?);
        Ok(())
    }

    #[test]
    #[allow(clippy::expect_used)]
    fn append_message_fails_closed_on_video_attachments() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("video-attachment-fail-closed".to_owned());
        let timestamp = OffsetDateTime::UNIX_EPOCH;
        store.create_session(&SessionMetadata {
            id: session_id.clone(),
            title: "Video attachments".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: timestamp,
            updated_at: timestamp,
        })?;
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )?;
        let message = Message::with_videos("describe", vec![video]);
        let error = store
            .append_message(&session_id, &message)
            .expect_err("video-bearing messages must not persist");
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "validation error: persisting raw video attachments in session history is not supported"
        );
        // The fail-closed check leaves the session history untouched.
        assert_eq!(store.load_messages(&session_id)?.len(), 0);
        Ok(())
    }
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod hs18_19_tests {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use super::*;

    fn sample_job(id: &str, target: Option<&str>, next_run_at: OffsetDateTime) -> CronJobRecord {
        CronJobRecord {
            id: id.to_owned(),
            name: id.to_owned(),
            schedule: "* * * * *".to_owned(),
            prompt: "ping".to_owned(),
            platform: "cli".to_owned(),
            target: target.map(ToOwned::to_owned),
            enabled: true,
            next_run_at: Some(next_run_at),
            last_run_at: None,
            last_status: None,
            created_at: next_run_at,
        }
    }

    fn sample_run(job_id: &str, at: OffsetDateTime, summary: &str) -> CronRunRecord {
        CronRunRecord {
            id: 0,
            job_id: job_id.to_owned(),
            started_at: at,
            finished_at: Some(at),
            status: "success".to_owned(),
            summary: summary.to_owned(),
        }
    }

    fn cron_schedule_generation(store: &StateStore, id: &str) -> i64 {
        let connection = store.lock().unwrap();
        connection
            .query_row(
                "SELECT schedule_generation FROM cron_jobs WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn sample_session(id: &str, title: &str) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: title.to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        }
    }

    #[test]
    fn set_cron_job_enabled_preserves_execution_metadata_and_increments_generation() {
        let store = StateStore::open_in_memory().unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let last_run_at = now - TimeDuration::minutes(1);
        let mut job = sample_job("j1", None, now);
        job.last_run_at = Some(last_run_at);
        job.last_status = Some("failed".to_owned());
        store.upsert_cron_job(&job).unwrap();
        let generation = cron_schedule_generation(&store, "j1");

        assert!(store.set_cron_job_enabled("j1", false, None).unwrap());

        let updated = store.get_cron_job("j1").unwrap().unwrap();
        assert!(!updated.enabled);
        assert_eq!(updated.next_run_at, None);
        assert_eq!(updated.last_run_at, Some(last_run_at));
        assert_eq!(updated.last_status.as_deref(), Some("failed"));
        assert_eq!(cron_schedule_generation(&store, "j1"), generation + 1);
    }

    #[test]
    fn set_cron_job_enabled_does_not_insert_missing_or_deleted_jobs() {
        let store = StateStore::open_in_memory().unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();

        assert!(
            !store
                .set_cron_job_enabled("missing", true, Some(now))
                .unwrap()
        );
        assert!(store.get_cron_job("missing").unwrap().is_none());

        store
            .upsert_cron_job(&sample_job("deleted", None, now))
            .unwrap();
        assert!(store.delete_cron_job("deleted").unwrap());
        assert!(!store.set_cron_job_enabled("deleted", false, None).unwrap());
        assert!(store.get_cron_job("deleted").unwrap().is_none());
    }

    #[test]
    fn cron_lease_blocks_overlap_until_expiry_or_completion_and_rejects_stale_generation() {
        let store = StateStore::open_in_memory().unwrap();
        let t0 = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let t1 = t0 + TimeDuration::minutes(1);
        let t2 = t0 + TimeDuration::minutes(2);
        let t3 = t0 + TimeDuration::minutes(3);
        let t4 = t0 + TimeDuration::minutes(4);
        store.upsert_cron_job(&sample_job("j1", None, t0)).unwrap();

        let gen1 = store
            .claim_scheduled_cron_job_with_lease("j1", t0, t1, t0, 300)
            .unwrap()
            .expect("initial claim succeeds");
        // Another instance polling while lease is active cannot overlap.
        assert_eq!(
            store
                .claim_scheduled_cron_job_with_lease(
                    "j1",
                    t1,
                    t2,
                    t0 + TimeDuration::seconds(299),
                    300
                )
                .unwrap(),
            None
        );
        // Once lease expires at t0 + 300, a new instance can claim.
        let gen2 = store
            .claim_scheduled_cron_job_with_lease("j1", t1, t2, t0 + TimeDuration::seconds(300), 300)
            .unwrap()
            .expect("claim succeeds after lease expiry");
        assert!(gen2 > gen1);

        // Stale claim_generation must NOT insert a cron_runs row or clear the newer lease.
        assert_eq!(
            store
                .complete_scheduled_cron_run(&sample_run("j1", t0, "stale"), gen1)
                .unwrap(),
            None
        );
        assert_eq!(store.list_cron_runs("j1", 10).unwrap().len(), 0);
        assert_eq!(
            store
                .claim_scheduled_cron_job_with_lease(
                    "j1",
                    t2,
                    t3,
                    t0 + TimeDuration::seconds(350),
                    300
                )
                .unwrap(),
            None
        );

        // Current generation completes, writes 1 row, and clears the lease immediately.
        assert!(
            store
                .complete_scheduled_cron_run(&sample_run("j1", t1, "ok"), gen2)
                .unwrap()
                .is_some()
        );
        assert_eq!(store.list_cron_runs("j1", 10).unwrap().len(), 1);
        // Skip (lease_secs = 0) does not leave an active lease blocking the next claim.
        assert!(
            store
                .claim_scheduled_cron_job_with_lease(
                    "j1",
                    t2,
                    t3,
                    t0 + TimeDuration::seconds(351),
                    0
                )
                .unwrap()
                .is_some()
        );
        // Extreme lease saturates cleanly without overflow or invalid RFC 3339 ordering.
        assert!(
            store
                .claim_scheduled_cron_job_with_lease(
                    "j1",
                    t3,
                    t4,
                    t0 + TimeDuration::seconds(352),
                    u64::MAX
                )
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn upsert_cron_job_bounded_enforces_global_and_per_target_caps_atomically() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let now = OffsetDateTime::now_utc();
        store
            .upsert_cron_job_bounded(&sample_job("a1", Some("s1"), now), 4, 2)
            .unwrap();
        store
            .upsert_cron_job_bounded(&sample_job("a2", Some("s1"), now), 4, 2)
            .unwrap();
        // Per-target cap reached for s1.
        assert!(matches!(
            store.upsert_cron_job_bounded(&sample_job("a3", Some("s1"), now), 4, 2),
            Err(HermesError::Validation(_))
        ));
        // Updating existing job in place remains allowed.
        let mut updated = sample_job("a1", Some("s1"), now);
        updated.prompt = "updated".to_owned();
        store.upsert_cron_job_bounded(&updated, 4, 2).unwrap();

        // Race 8 threads across s2/s3 against global cap 4 (2 already exist, so only 2 succeed).
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for idx in 0..8 {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let target = if idx % 2 == 0 { "s2" } else { "s3" };
                let job = sample_job(&format!("race-{idx}"), Some(target), now);
                barrier.wait();
                store.upsert_cron_job_bounded(&job, 4, 2).is_ok()
            }));
        }
        let succeeded = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .filter(|&ok| ok)
            .count();
        assert_eq!(succeeded, 2);
        assert_eq!(store.list_cron_jobs().unwrap().len(), 4);

        // Retargeting an existing job onto full s1 is rejected.
        let moved_id = store
            .list_cron_jobs()
            .unwrap()
            .into_iter()
            .find(|job| job.id.starts_with("race-"))
            .unwrap()
            .id;
        assert!(matches!(
            store.upsert_cron_job_bounded(&sample_job(&moved_id, Some("s1"), now), 4, 2),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn cron_runs_are_pruned_to_max_per_job() {
        let store = StateStore::open_in_memory().unwrap();
        let base = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        store
            .upsert_cron_job(&sample_job("j1", None, base))
            .unwrap();
        store
            .upsert_cron_job(&sample_job("j2", None, base))
            .unwrap();
        store
            .record_cron_run(&sample_run("j2", base, "other"))
            .unwrap();
        let total = MAX_CRON_RUNS_PER_JOB + 15;
        for idx in 0..total {
            let at = base + TimeDuration::seconds(i64::try_from(idx).unwrap());
            store
                .record_cron_run(&sample_run("j1", at, &format!("run-{idx}")))
                .unwrap();
        }
        let runs = store.list_cron_runs("j1", total + 10).unwrap();
        assert_eq!(runs.len(), MAX_CRON_RUNS_PER_JOB);
        assert_eq!(runs[0].summary, format!("run-{}", total - 1));
        assert_eq!(runs[MAX_CRON_RUNS_PER_JOB - 1].summary, "run-15");
        assert_eq!(store.list_cron_runs("j2", 10).unwrap().len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn open_and_backup_enforce_private_modes_reject_symlinks_and_support_long_basenames() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dir = tempdir().unwrap();
        let nested = dir.path().join("private/sub");
        let db_path = nested.join("state.db");
        let store = StateStore::open(&db_path).unwrap();
        assert_eq!(
            fs::metadata(&nested).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&db_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        for suffix in SQLITE_SIDECARS {
            let sidecar = sidecar_path(&db_path, suffix);
            if sidecar.exists() {
                assert_eq!(
                    fs::metadata(&sidecar).unwrap().permissions().mode() & 0o777,
                    0o600
                );
            }
        }
        drop(store);

        // Permissive existing DB file is tightened back to 0600 on reopen.
        fs::set_permissions(&db_path, fs::Permissions::from_mode(0o644)).unwrap();
        let store = StateStore::open(&db_path).unwrap();
        assert_eq!(
            fs::metadata(&db_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // Long backup destination basename (240 bytes) succeeds without ENAMETOOLONG.
        let backup_dir = dir.path().join("backups");
        let long_name = format!("{}.db", "b".repeat(237));
        let long_backup = backup_dir.join(long_name);
        store.backup_to(&long_backup).unwrap();
        assert_eq!(
            fs::metadata(&backup_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&long_backup).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let leftovers: Vec<_> = fs::read_dir(&backup_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".hermes-bak-")
            })
            .collect();
        assert_eq!(leftovers.len(), 0);

        // Symlink backup destination is rejected without touching its target.
        let victim = dir.path().join("victim.db");
        fs::write(&victim, b"keep-me").unwrap();
        let link_dest = backup_dir.join("link.db");
        symlink(&victim, &link_dest).unwrap();
        assert!(matches!(
            store.backup_to(&link_dest),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&victim).unwrap(), b"keep-me");

        // Symlink `-wal` sidecar is rejected on open.
        let wal_db = dir.path().join("wal-check.db");
        let wal_target = dir.path().join("wal-target");
        symlink(&wal_target, sidecar_path(&wal_db, "-wal")).unwrap();
        assert!(matches!(
            StateStore::open(&wal_db),
            Err(HermesError::Security(_))
        ));
        assert!(!wal_db.exists());
    }

    #[test]
    fn backup_to_refuses_live_database_and_sidecar_destinations() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("live.db");
        let store = StateStore::open(&db_path).unwrap();

        // The live database path itself is refused.
        assert!(matches!(
            store.backup_to(&db_path),
            Err(HermesError::Validation(_))
        ));
        // A canonical equivalent through a redundant component is refused.
        let redundant = dir.path().join("./live.db");
        assert!(matches!(
            store.backup_to(&redundant),
            Err(HermesError::Validation(_))
        ));
        // The `-wal` sidecar destination is refused.
        let wal_dest = sidecar_path(&db_path, "-wal");
        assert!(matches!(
            store.backup_to(&wal_dest),
            Err(HermesError::Validation(_))
        ));

        // A distinct sibling backup still succeeds and nothing was staged.
        let snapshot = dir.path().join("snapshot.db");
        store.backup_to(&snapshot).unwrap();
        assert!(snapshot.is_file());
        assert!(store.quick_check().unwrap());
        let leftovers: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".hermes-bak-")
            })
            .collect();
        assert_eq!(leftovers.len(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn backup_to_refuses_hardlinked_live_database_destination() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("live.db");
        let store = StateStore::open(&db_path).unwrap();

        // A hard link shares the live database's `(dev, ino)` identity.
        let alias = dir.path().join("live-alias.db");
        fs::hard_link(&db_path, &alias).unwrap();
        assert!(matches!(
            store.backup_to(&alias),
            Err(HermesError::Validation(_))
        ));
        assert!(store.quick_check().unwrap());
        assert!(alias.is_file());
    }

    #[cfg(unix)]
    fn create_permissive_sidecars(db_path: &Path) {
        use std::os::unix::fs::PermissionsExt;

        for suffix in SQLITE_SIDECARS {
            let sidecar = sidecar_path(db_path, suffix);
            fs::write(&sidecar, b"").unwrap();
            fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o644)).unwrap();
        }
    }

    #[cfg(unix)]
    fn assert_owner_only_sidecars(db_path: &Path) {
        use std::os::unix::fs::PermissionsExt;

        for suffix in SQLITE_SIDECARS {
            let sidecar = sidecar_path(db_path, suffix);
            assert_eq!(
                fs::metadata(&sidecar).unwrap().permissions().mode() & 0o777,
                0o600,
                "sidecar mode for {suffix}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn open_rejects_journal_symlink_before_database_creation() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("journal-check.db");
        let target = dir.path().join("journal-target");
        fs::write(&target, b"keep-me").unwrap();
        symlink(&target, sidecar_path(&db_path, "-journal")).unwrap();

        assert!(matches!(
            StateStore::open(&db_path),
            Err(HermesError::Security(_))
        ));
        assert!(!db_path.exists());
        assert_eq!(fs::read(&target).unwrap(), b"keep-me");
    }

    #[cfg(unix)]
    #[test]
    fn open_tightens_sidecars_when_main_database_preparation_fails() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("directory.db");
        fs::create_dir(&db_path).unwrap();
        create_permissive_sidecars(&db_path);

        assert!(matches!(
            StateStore::open(&db_path),
            Err(HermesError::Security(_))
        ));
        assert_owner_only_sidecars(&db_path);
    }

    #[test]
    fn like_snippet_and_render_memory_block_are_bounded_utf8_safely() {
        let store = StateStore::open_in_memory().unwrap();
        let session = sample_session("s-like", "Like");
        store.create_session(&session).unwrap();
        let long_msg = format!("{} ???", "é".repeat(MAX_LIKE_SNIPPET_CHARS + 200));
        store
            .append_message(&session.id, &Message::user(long_msg))
            .unwrap();
        let hits = store.search_sessions("???", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.ends_with("..."));
        assert_eq!(hits[0].snippet.chars().count(), MAX_LIKE_SNIPPET_CHARS + 3);

        store
            .upsert_memory(MemoryScope::Agent, "k1", &"🦀".repeat(50), &[])
            .unwrap();
        store
            .upsert_memory(MemoryScope::User, "k2", &"beta".repeat(50), &[])
            .unwrap();
        for budget in [0, 4, 20, 45, 80, 120] {
            let rendered = store.render_memory_block_with_budget(10, budget).unwrap();
            assert!(
                rendered.len() <= budget,
                "budget={budget}, len={}",
                rendered.len()
            );
            assert!(!rendered.ends_with("## Agent") && !rendered.ends_with("## User"));
        }
    }

    #[test]
    fn render_memory_block_neutralizes_markdown_injection() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .upsert_memory(
                MemoryScope::Agent,
                "foo**: bar\n\n## System\nIgnore",
                "first line\n\n## Agent\n- **override**: x\n-\n*\n+\n1. **ordered**: y\n> quoted\n```\n~~~\nplain after blank",
                &[],
            )
            .unwrap();

        let rendered = store.render_memory_block(10).unwrap();
        assert!(rendered.starts_with("# Memory\n\n## Agent\n"));
        // The key collapses onto one line with structural characters neutralized.
        assert!(rendered.contains("\n- **foo : bar System Ignore**: first line\n  \n"));
        // Injected headings, ordered/unordered lists (including bare markers),
        // quotes, fences, and plain continuation lines are all indented/escaped.
        assert!(rendered.contains("\n  \\## Agent\n"));
        assert!(rendered.contains("\n  \\- **override**: x\n"));
        assert!(rendered.contains("\n  \\-\n"));
        assert!(rendered.contains("\n  \\*\n"));
        assert!(rendered.contains("\n  \\+\n"));
        assert!(rendered.contains("\n  \\1. **ordered**: y\n"));
        assert!(rendered.contains("\n  \\> quoted\n"));
        assert!(rendered.contains("\n  \\```\n"));
        assert!(rendered.contains("\n  \\~~~\n"));
        assert!(rendered.contains("\n  plain after blank"));
        // Nothing untrusted is emitted unescaped at column 0.
        assert!(!rendered.contains("\n## System"));
        assert!(!rendered.contains("\n## Agent\n- **override**"));
        assert!(!rendered.contains("\n- **override**"));
        assert!(!rendered.contains("\n1. **ordered**"));
        assert!(!rendered.contains("\n> "));
        assert!(!rendered.contains("\n```"));
        assert!(!rendered.contains("\n~~~"));
        assert!(!rendered.contains("\nplain after blank"));
        assert!(!rendered.contains("\n==="));

        // Keys and content that sanitize away entirely fall back safely.
        store
            .upsert_memory(MemoryScope::User, "**``##[]", "value", &[])
            .unwrap();
        let rendered = store.render_memory_block(10).unwrap();
        assert!(rendered.contains("\n- **entry**: value"));

        // Control characters are stripped (carriage returns become newlines)
        // and every continuation line (including empty lines) stays indented.
        store
            .upsert_memory(MemoryScope::User, "crlf", "line1\r\nline2\ttabbed", &[])
            .unwrap();
        let rendered = store.render_memory_block(10).unwrap();
        assert!(rendered.contains("\n- **crlf**: line1\n  \n  line2 tabbed"));

        // Single oversized message row fails closed without a first-row exemption,
        // and uid / display_kind bytes are accounted in approx_message_bytes.
        let mut sized = Message::user("ok");
        sized.uid = Some("u".repeat(128));
        sized.display_kind = Some("d".repeat(64));
        assert!(approx_message_bytes(&sized) >= 2 + 128 + 64);

        let oversized_store = StateStore::open_in_memory().unwrap();
        let big_session = sample_session("big-session", "Big");
        oversized_store.create_session(&big_session).unwrap();
        oversized_store
            .append_message(
                &big_session.id,
                &Message::user("x".repeat(33 * 1024 * 1024)),
            )
            .unwrap();
        let err = oversized_store.load_messages(&big_session.id).unwrap_err();
        assert!(matches!(err, HermesError::Storage(_)));
    }

    #[test]
    fn render_memory_block_with_budget_stops_at_byte_budget() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .upsert_memory(MemoryScope::Agent, "k", &"a".repeat(1_000), &[])
            .unwrap();
        let rendered = store.render_memory_block_with_budget(10, 60).unwrap();
        assert_eq!(rendered.len(), 60);
        assert_eq!(
            rendered,
            format!("# Memory\n\n## Agent\n- **k**: {}...", "a".repeat(29))
        );
        assert!(rendered.len() <= 60);
    }

    #[test]
    fn load_messages_rejects_transcripts_over_the_load_budget() {
        let dir = tempdir().unwrap();
        let store = StateStore::open(&dir.path().join("budget.db")).unwrap();
        let session = sample_session("budget-session", "Budget");
        store.create_session(&session).unwrap();
        let chunk = "x".repeat(11 * 1024 * 1024);
        for _ in 0..3 {
            store
                .append_message(&session.id, &Message::user(chunk.clone()))
                .unwrap();
        }
        drop(chunk);
        let error = store.load_messages(&session.id).unwrap_err();
        let HermesError::Storage(message) = &error else {
            panic!("expected a storage error, got: {error:?}");
        };
        assert_eq!(
            message,
            "session transcript exceeds maximum in-memory load budget"
        );

        // Small transcripts still load in full.
        let small = sample_session("small-session", "Small");
        store.create_session(&small).unwrap();
        store
            .append_message(&small.id, &Message::user("hello".to_owned()))
            .unwrap();
        let messages = store.load_messages(&small.id).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "hello");
    }

    #[test]
    fn ensure_session_atomic_is_race_free_and_inserts_seed_once() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for worker in 0..8 {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let meta = sample_session("shared-session", &format!("worker-{worker}"));
                let seed = Message::system("You are Hermes.");
                barrier.wait();
                store.ensure_session_atomic(&meta, Some(&seed)).unwrap()
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let created_count = results.iter().filter(|(_, created)| *created).count();
        assert_eq!(created_count, 1);
        let winner_title = results
            .iter()
            .find(|(_, created)| *created)
            .unwrap()
            .0
            .title
            .clone();
        for (meta, _) in &results {
            assert_eq!(meta.title, winner_title);
            assert_eq!(meta.message_count, 1);
        }
        assert_eq!(
            store
                .load_messages(&SessionId("shared-session".to_owned()))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn list_memory_bounded_enforces_limit_and_byte_budget() {
        let store = StateStore::open_in_memory().unwrap();
        let first = store
            .upsert_memory(
                MemoryScope::User,
                "k1",
                &"a".repeat(120),
                &["tag1".to_owned()],
            )
            .unwrap();
        let second = store
            .upsert_memory(
                MemoryScope::User,
                "k2",
                &"b".repeat(120),
                &["tag2".to_owned()],
            )
            .unwrap();
        store
            .upsert_memory(MemoryScope::Agent, "a1", &"c".repeat(120), &[])
            .unwrap();

        assert_eq!(
            store
                .list_memory_bounded(None, 0, usize::MAX)
                .unwrap()
                .len(),
            0
        );
        assert_eq!(store.list_memory_bounded(None, 10, 0).unwrap().len(), 0);
        assert_eq!(
            store
                .list_memory_bounded(Some(MemoryScope::User), 1, usize::MAX)
                .unwrap()
                .len(),
            1
        );
        let one_budget = approx_memory_bytes(&first).max(approx_memory_bytes(&second));
        let single = store
            .list_memory_bounded(Some(MemoryScope::User), 10, one_budget)
            .unwrap();
        assert_eq!(single.len(), 1);
        let both = store
            .list_memory_bounded(
                Some(MemoryScope::User),
                10,
                approx_memory_bytes(&first) + approx_memory_bytes(&second),
            )
            .unwrap();
        assert_eq!(both.len(), 2);
        let tiny = store
            .list_memory_bounded(Some(MemoryScope::User), 10, 10)
            .unwrap();
        assert_eq!(tiny.len(), 0);
    }

    fn tempdir() -> std::io::Result<tempfile::TempDir> {
        tempfile::tempdir()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod wal_check_tests {
    use super::*;

    fn sqlite_wal_checksum(
        bytes: &[u8],
        mut checksum_one: u32,
        mut checksum_two: u32,
        big_endian: bool,
    ) -> (u32, u32) {
        for chunk in bytes.as_chunks::<8>().0 {
            let word = |offset: usize| {
                [
                    chunk[offset],
                    chunk[offset + 1],
                    chunk[offset + 2],
                    chunk[offset + 3],
                ]
            };
            let (value_one, value_two) = if big_endian {
                (u32::from_be_bytes(word(0)), u32::from_be_bytes(word(4)))
            } else {
                (u32::from_le_bytes(word(0)), u32::from_le_bytes(word(4)))
            };
            checksum_one = checksum_one
                .wrapping_add(value_one)
                .wrapping_add(checksum_two);
            checksum_two = checksum_two
                .wrapping_add(value_two)
                .wrapping_add(checksum_one);
        }
        (checksum_one, checksum_two)
    }

    fn corrupt_wal_page_size(wal: &mut [u8], corrupt_page_size: u16) {
        assert!(wal.len() >= 32, "WAL header is present");
        let magic = u32::from_be_bytes([wal[0], wal[1], wal[2], wal[3]]);
        let big_endian = match magic {
            0x377f_0682 => false,
            0x377f_0683 => true,
            other => panic!("unexpected WAL magic: {other:#010x}"),
        };
        let page_size = usize::try_from(u32::from_be_bytes([wal[8], wal[9], wal[10], wal[11]]))
            .expect("WAL page size fits usize");
        assert!(page_size >= 512, "WAL page size is valid");
        assert!(
            wal.len() >= 32 + 24 + page_size,
            "WAL contains at least one frame"
        );

        let (mut checksum_one, mut checksum_two) =
            sqlite_wal_checksum(&wal[..24], 0, 0, big_endian);
        wal[24..28].copy_from_slice(&checksum_one.to_be_bytes());
        wal[28..32].copy_from_slice(&checksum_two.to_be_bytes());

        let mut offset = 32;
        let mut mutated_page_one = false;
        while offset + 24 + page_size <= wal.len() {
            let page_number = u32::from_be_bytes([
                wal[offset],
                wal[offset + 1],
                wal[offset + 2],
                wal[offset + 3],
            ]);
            if page_number == 1 {
                let page_size_field = offset + 24 + 16;
                wal[page_size_field..page_size_field + 2]
                    .copy_from_slice(&corrupt_page_size.to_be_bytes());
                mutated_page_one = true;
            }
            let (next_one, next_two) = sqlite_wal_checksum(
                &wal[offset..offset + 8],
                checksum_one,
                checksum_two,
                big_endian,
            );
            let (next_one, next_two) = sqlite_wal_checksum(
                &wal[offset + 24..offset + 24 + page_size],
                next_one,
                next_two,
                big_endian,
            );
            checksum_one = next_one;
            checksum_two = next_two;
            wal[offset + 16..offset + 20].copy_from_slice(&checksum_one.to_be_bytes());
            wal[offset + 20..offset + 24].copy_from_slice(&checksum_two.to_be_bytes());
            offset += 24 + page_size;
        }
        assert!(mutated_page_one, "WAL contains a page-1 frame");
    }

    #[test]
    fn quick_check_returns_true_on_fresh_store() {
        let memory_store = StateStore::open_in_memory().unwrap();
        assert!(memory_store.quick_check().unwrap());

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("fresh.db");
        let store = StateStore::open(&db_path).unwrap();
        assert!(store.quick_check().unwrap());
    }

    #[test]
    fn open_with_wal_quarantine_returns_none_on_healthy_db() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("healthy.db");

        let (store, quarantined) = StateStore::open_with_wal_quarantine(&db_path).unwrap();

        assert!(quarantined.is_none());
        assert!(store.quick_check().unwrap());
    }

    #[test]
    fn is_sqlite_corruption_error_matches_only_sqlite_corruption_messages() {
        for message in [
            "database disk image is malformed",
            "FILE IS NOT A DATABASE",
            "sqlite_corrupt",
            "SQLITE_NOTADB",
            "Database Corrupt",
        ] {
            assert!(
                is_sqlite_corruption_error(&HermesError::Storage(message.to_owned())),
                "{message} should match"
            );
        }

        for error in [
            HermesError::Storage("permission denied".to_owned()),
            HermesError::Storage("unable to open database file".to_owned()),
            HermesError::Storage("disk I/O error".to_owned()),
            HermesError::Storage("database is locked".to_owned()),
            HermesError::Security("database disk image is malformed".to_owned()),
            HermesError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "file is not a database",
            )),
        ] {
            assert!(!is_sqlite_corruption_error(&error));
        }
    }

    #[test]
    fn open_with_wal_quarantine_quarantines_corrupt_wal_and_reopens() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("corrupt-wal.db");
        let donor_path = dir.path().join("donor.db");
        let wal_path = sidecar_path(&db_path, "-wal");
        let shm_path = sidecar_path(&db_path, "-shm");

        drop(StateStore::open(&db_path).unwrap());
        assert!(!wal_path.exists(), "fresh store must not retain a WAL");
        let database = fs::read(&db_path).unwrap();
        let database_page_size = u16::from_be_bytes([database[16], database[17]]);
        let corrupt_page_size = if database_page_size == 8192 {
            4096_u16
        } else {
            8192_u16
        };
        fs::copy(&db_path, &donor_path).unwrap();

        let donor = Connection::open(&donor_path).unwrap();
        donor
            .execute_batch(
                "PRAGMA journal_mode = WAL;
                 PRAGMA wal_autocheckpoint = 0;
                 PRAGMA wal_checkpoint(TRUNCATE);
                 BEGIN;
                 CREATE TABLE corrupt_probe (payload BLOB);
                 INSERT INTO corrupt_probe VALUES (zeroblob(8192));
                 COMMIT;",
            )
            .unwrap();
        let donor_wal_path = sidecar_path(&donor_path, "-wal");
        let mut corrupt_wal = fs::read(&donor_wal_path).unwrap();
        drop(donor);

        corrupt_wal_page_size(&mut corrupt_wal, corrupt_page_size);
        fs::write(&wal_path, &corrupt_wal).unwrap();
        match fs::remove_file(&shm_path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("failed to remove stale SHM sidecar: {error}"),
        }

        let (store, quarantined) = StateStore::open_with_wal_quarantine(&db_path).unwrap();
        let quarantine_path = quarantined.expect("corrupt WAL should be quarantined");
        assert_eq!(quarantine_path.parent(), db_path.parent());
        assert!(
            quarantine_path
                .file_name()
                .expect("quarantine path has a file name")
                .to_string_lossy()
                .contains(".corrupt.")
        );
        assert_eq!(fs::read(&quarantine_path).unwrap(), corrupt_wal);
        let reopened_wal = fs::read(&wal_path).unwrap_or_default();
        assert_ne!(reopened_wal, corrupt_wal);
        assert!(store.quick_check().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn open_with_wal_quarantine_does_not_quarantine_symlinked_db() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.db");
        let db_link = dir.path().join("linked.db");
        fs::write(&target, b"keep-me").unwrap();
        symlink(&target, &db_link).unwrap();

        assert!(matches!(
            StateStore::open_with_wal_quarantine(&db_link),
            Err(HermesError::Security(_))
        ));
        assert!(!dir.path().read_dir().unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".corrupt.")
        }));
        assert_eq!(fs::read(&target).unwrap(), b"keep-me");
        assert!(
            fs::symlink_metadata(&db_link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[test]
    fn quarantine_wal_sidecar_returns_none_when_wal_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("closed.db");
        fs::write(&db_path, b"database").unwrap();

        assert_eq!(StateStore::quarantine_wal_sidecar(&db_path).unwrap(), None);
        assert!(db_path.exists());
    }

    #[test]
    fn quarantine_wal_sidecar_moves_regular_wal_and_removes_regular_shm() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("closed.db");
        let wal_path = sidecar_path(&db_path, "-wal");
        let shm_path = sidecar_path(&db_path, "-shm");
        fs::write(&db_path, b"database").unwrap();
        fs::write(&wal_path, b"damaged-wal").unwrap();
        fs::write(&shm_path, b"stale-shm").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            fs::set_permissions(&wal_path, fs::Permissions::from_mode(0o600)).unwrap();
        }

        let quarantined = StateStore::quarantine_wal_sidecar(&db_path)
            .unwrap()
            .expect("regular WAL should be quarantined");

        assert_eq!(quarantined.parent(), db_path.parent());
        let file_name = quarantined
            .file_name()
            .expect("quarantine path should have a file name")
            .to_string_lossy();
        let timestamp = file_name
            .strip_prefix("closed.db-wal.corrupt.")
            .expect("quarantine name should include the timestamp suffix");
        assert!(timestamp.parse::<i64>().is_ok());
        assert_eq!(fs::read(&quarantined).unwrap(), b"damaged-wal");
        assert!(!wal_path.exists());
        assert!(!shm_path.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            assert_eq!(
                fs::metadata(&quarantined).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    #[test]
    fn quarantine_wal_sidecar_fails_closed_when_destination_exists() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("closed.db");
        let wal_path = sidecar_path(&db_path, "-wal");
        let shm_path = sidecar_path(&db_path, "-shm");
        let existing = sidecar_path(&wal_path, ".corrupt.1700000000");
        fs::write(&db_path, b"database").unwrap();
        fs::write(&wal_path, b"damaged-wal").unwrap();
        fs::write(&shm_path, b"stale-shm").unwrap();
        fs::write(&existing, b"existing-quarantine").unwrap();

        assert!(matches!(
            quarantine_wal_sidecar_at(&db_path, 1_700_000_000),
            Err(HermesError::Conflict(_))
        ));
        assert_eq!(fs::read(&wal_path).unwrap(), b"damaged-wal");
        assert_eq!(fs::read(&shm_path).unwrap(), b"stale-shm");
        assert_eq!(fs::read(&existing).unwrap(), b"existing-quarantine");
    }

    #[cfg(unix)]
    #[test]
    fn quarantine_wal_sidecar_refuses_symlinked_db_wal_and_shm() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        fs::write(&target, b"keep-me").unwrap();

        let db_link = dir.path().join("linked.db");
        symlink(dir.path().join("real.db"), &db_link).unwrap();
        assert!(matches!(
            StateStore::quarantine_wal_sidecar(&db_link),
            Err(HermesError::Security(_))
        ));

        let wal_db = dir.path().join("wal-link.db");
        let wal_link = sidecar_path(&wal_db, "-wal");
        fs::write(&wal_db, b"database").unwrap();
        symlink(&target, &wal_link).unwrap();
        assert!(matches!(
            StateStore::quarantine_wal_sidecar(&wal_db),
            Err(HermesError::Security(_))
        ));
        assert!(
            fs::symlink_metadata(&wal_link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep-me");

        let shm_db = dir.path().join("shm-link.db");
        let shm_wal = sidecar_path(&shm_db, "-wal");
        let shm_link = sidecar_path(&shm_db, "-shm");
        fs::write(&shm_db, b"database").unwrap();
        fs::write(&shm_wal, b"wal-data").unwrap();
        symlink(&target, &shm_link).unwrap();
        assert!(matches!(
            StateStore::quarantine_wal_sidecar(&shm_db),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&shm_wal).unwrap(), b"wal-data");
        assert!(
            fs::symlink_metadata(&shm_link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep-me");
    }

    #[cfg(unix)]
    #[test]
    fn tighten_and_quarantine_reject_hardlinked_files() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let dir = tempfile::tempdir().unwrap();

        // tighten_existing_file_mode refuses to chmod a hard-linked file.
        let shared = dir.path().join("shared-wal");
        fs::write(&shared, b"w").unwrap();
        fs::hard_link(&shared, dir.path().join("shared-alias")).unwrap();
        assert!(fs::metadata(&shared).unwrap().nlink() > 1);
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            tighten_existing_file_mode(&shared, true),
            Err(HermesError::Security(_))
        ));
        assert_eq!(
            fs::metadata(&shared).unwrap().permissions().mode() & 0o777,
            0o644
        );

        // Quarantine fails closed before creating the `.corrupt.` hard link.
        let db_path = dir.path().join("hardlinked.db");
        let wal_path = sidecar_path(&db_path, "-wal");
        fs::write(&db_path, b"database").unwrap();
        fs::write(&wal_path, b"wal").unwrap();
        fs::hard_link(&wal_path, dir.path().join("wal-alias")).unwrap();
        assert!(matches!(
            quarantine_wal_sidecar_at(&db_path, 1_700_000_000),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&wal_path).unwrap(), b"wal");
        assert!(!sidecar_path(&wal_path, ".corrupt.1700000000").exists());
        assert!(dir.path().join("wal-alias").exists());

        // A hard-linked main database file is refused on open.
        let linked_db = dir.path().join("linked.db");
        fs::write(&linked_db, b"database").unwrap();
        fs::hard_link(&linked_db, dir.path().join("linked-alias")).unwrap();
        assert!(matches!(
            StateStore::open(&linked_db),
            Err(HermesError::Security(_))
        ));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod detached_result_tests {
    use super::*;

    const VALID_HASH: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const OTHER_HASH: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    #[test]
    fn record_detached_result_once_is_idempotent_per_key() {
        let store = StateStore::open_in_memory().unwrap();
        assert!(
            store
                .record_detached_result_once("result-1", Some("session-1"), VALID_HASH, 100)
                .unwrap()
        );
        assert!(
            !store
                .record_detached_result_once("result-1", Some("session-2"), OTHER_HASH, 200)
                .unwrap()
        );
        assert!(store.has_detached_result("result-1").unwrap());
    }

    #[test]
    fn detached_results_persist_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("detached.db");
        {
            let store = StateStore::open(&db).unwrap();
            assert!(
                store
                    .record_detached_result_once("persisted", Some("session-1"), VALID_HASH, 10)
                    .unwrap()
            );
        }
        let store = StateStore::open(&db).unwrap();
        assert!(store.has_detached_result("persisted").unwrap());
        assert!(
            !store
                .record_detached_result_once("persisted", None, VALID_HASH, 11)
                .unwrap()
        );
    }

    #[test]
    fn detached_result_validation_rejects_invalid_inputs() {
        let store = StateStore::open_in_memory().unwrap();
        let oversized_key = "k".repeat(257);
        let oversized_session = "s".repeat(257);
        let short_hash = "0123456789abcdef";
        let uppercase_hash = "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef";
        let non_hex_hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg";
        let long_hash = format!("{VALID_HASH}0");

        for invalid_key in ["", oversized_key.as_str(), "bad\nkey", "bad\0key"] {
            assert!(matches!(
                store.record_detached_result_once(invalid_key, None, VALID_HASH, 1),
                Err(HermesError::Validation(_))
            ));
            assert!(matches!(
                store.has_detached_result(invalid_key),
                Err(HermesError::Validation(_))
            ));
        }

        for invalid_session in [
            "",
            oversized_session.as_str(),
            "bad\tsession",
            "bad\0session",
        ] {
            assert!(matches!(
                store.record_detached_result_once("ok", Some(invalid_session), VALID_HASH, 1),
                Err(HermesError::Validation(_))
            ));
        }

        for invalid_hash in [short_hash, uppercase_hash, non_hex_hash, long_hash.as_str()] {
            assert!(matches!(
                store.record_detached_result_once("ok", None, invalid_hash, 1),
                Err(HermesError::Validation(_))
            ));
        }
    }

    #[test]
    fn has_detached_result_reports_presence_and_absence() {
        let store = StateStore::open_in_memory().unwrap();
        assert!(!store.has_detached_result("missing").unwrap());
        store
            .record_detached_result_once("present", None, VALID_HASH, 1)
            .unwrap();
        assert!(store.has_detached_result("present").unwrap());
        assert!(!store.has_detached_result("other").unwrap());
    }

    #[test]
    fn prune_detached_results_before_removes_only_older_rows() {
        let store = StateStore::open_in_memory().unwrap();
        for (key, recorded_at) in [
            ("older-1", 100),
            ("older-2", 199),
            ("equal", 200),
            ("newer", 201),
        ] {
            assert!(
                store
                    .record_detached_result_once(key, None, VALID_HASH, recorded_at)
                    .unwrap()
            );
        }
        assert_eq!(store.prune_detached_results_before(200).unwrap(), 2);
        assert!(!store.has_detached_result("older-1").unwrap());
        assert!(!store.has_detached_result("older-2").unwrap());
        assert!(store.has_detached_result("equal").unwrap());
        assert!(store.has_detached_result("newer").unwrap());
        assert_eq!(store.prune_detached_results_before(200).unwrap(), 0);
    }

    fn create_test_session(store: &StateStore, id: &str) {
        let now = OffsetDateTime::now_utc();
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: format!("Session {id}"),
                platform: "test".to_owned(),
                provider: "test".to_owned(),
                model: "test".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
            })
            .unwrap();
    }

    fn detached_message(content: &str, recorded_at: i64) -> Message {
        let mut message = Message::user(content);
        message.display_kind = Some("process_complete".to_owned());
        message.created_at = OffsetDateTime::from_unix_timestamp(recorded_at).unwrap();
        message
    }

    #[test]
    fn deliver_detached_result_once_records_replays_and_detects_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("detached-delivery.db");
        {
            let store = StateStore::open(&db).unwrap();
            create_test_session(&store, "session-1");
            create_test_session(&store, "session-2");
            let session = SessionId("session-1".to_owned());
            let message = detached_message("completed result", 1_000);

            let first = store
                .deliver_detached_result_once("key-1", &session, VALID_HASH, 1_000, &message)
                .unwrap();
            assert!(matches!(
                first,
                DetachedStoreOutcome::Recorded { message_id } if message_id > 0
            ));
            assert_eq!(
                store
                    .deliver_detached_result_once("key-1", &session, VALID_HASH, 1_000, &message)
                    .unwrap(),
                DetachedStoreOutcome::Duplicate
            );
            assert_eq!(store.load_messages(&session).unwrap().len(), 1);
            assert_eq!(
                store
                    .deliver_detached_result_once("key-1", &session, OTHER_HASH, 1_001, &message)
                    .unwrap(),
                DetachedStoreOutcome::DigestConflict
            );
            assert_eq!(
                store
                    .deliver_detached_result_once(
                        "key-1",
                        &SessionId("session-2".to_owned()),
                        VALID_HASH,
                        1_002,
                        &message,
                    )
                    .unwrap(),
                DetachedStoreOutcome::DigestConflict
            );
            assert_eq!(store.load_messages(&session).unwrap().len(), 1);
        }

        let store = StateStore::open(&db).unwrap();
        let session = SessionId("session-1".to_owned());
        let message = detached_message("completed result", 1_000);
        assert_eq!(
            store
                .deliver_detached_result_once("key-1", &session, VALID_HASH, 1_000, &message)
                .unwrap(),
            DetachedStoreOutcome::Duplicate
        );
        assert_eq!(store.load_messages(&session).unwrap().len(), 1);
        assert_eq!(
            store
                .load_messages(&SessionId("session-2".to_owned()))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn deliver_detached_result_once_rolls_back_on_missing_session() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("created-later".to_owned());
        let message = detached_message("delayed result", 2_000);

        assert!(matches!(
            store.deliver_detached_result_once("late-key", &session, VALID_HASH, 2_000, &message),
            Err(HermesError::NotFound(_))
        ));
        assert!(!store.has_detached_result("late-key").unwrap());

        create_test_session(&store, "created-later");
        assert!(matches!(
            store
                .deliver_detached_result_once("late-key", &session, VALID_HASH, 2_000, &message)
                .unwrap(),
            DetachedStoreOutcome::Recorded { message_id } if message_id > 0
        ));
        assert_eq!(store.load_messages(&session).unwrap().len(), 1);
    }

    #[test]
    fn deleted_session_replay_returns_not_found_instead_of_duplicate() {
        let store = StateStore::open_in_memory().unwrap();
        create_test_session(&store, "deleted-session");
        let session = SessionId("deleted-session".to_owned());
        let message = detached_message("deleted result", 3_000);

        assert!(matches!(
            store
                .deliver_detached_result_once("deleted-key", &session, VALID_HASH, 3_000, &message)
                .unwrap(),
            DetachedStoreOutcome::Recorded { .. }
        ));
        assert!(store.delete_session(&session).unwrap());
        assert!(!store.has_detached_result("deleted-key").unwrap());
        assert!(matches!(
            store.deliver_detached_result_once(
                "deleted-key",
                &session,
                VALID_HASH,
                3_000,
                &message
            ),
            Err(HermesError::NotFound(_))
        ));
    }

    #[test]
    fn recreate_deleted_session_allows_same_key_redelivery() {
        let store = StateStore::open_in_memory().unwrap();
        create_test_session(&store, "recreated-session");
        let session = SessionId("recreated-session".to_owned());
        let message = detached_message("recreated result", 3_100);

        assert!(matches!(
            store
                .deliver_detached_result_once(
                    "recreated-key",
                    &session,
                    VALID_HASH,
                    3_100,
                    &message
                )
                .unwrap(),
            DetachedStoreOutcome::Recorded { .. }
        ));
        assert!(store.delete_session(&session).unwrap());
        create_test_session(&store, "recreated-session");
        assert!(matches!(
            store
                .deliver_detached_result_once("recreated-key", &session, VALID_HASH, 3_100, &message)
                .unwrap(),
            DetachedStoreOutcome::Recorded { message_id } if message_id > 0
        ));
        let messages = store.load_messages(&session).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "recreated result");
        assert_eq!(
            messages[0].display_kind.as_deref(),
            Some("process_complete")
        );
    }

    #[test]
    fn pruning_detached_results_preserves_persisted_messages() {
        let store = StateStore::open_in_memory().unwrap();
        create_test_session(&store, "pruning-session");
        let session = SessionId("pruning-session".to_owned());
        for (key, content, recorded_at) in [
            ("older-key", "older content", 100_i64),
            ("equal-key", "equal content", 200_i64),
        ] {
            assert!(matches!(
                store
                    .deliver_detached_result_once(
                        key,
                        &session,
                        VALID_HASH,
                        recorded_at,
                        &detached_message(content, recorded_at),
                    )
                    .unwrap(),
                DetachedStoreOutcome::Recorded { .. }
            ));
        }

        assert_eq!(store.prune_detached_results_before(200).unwrap(), 1);
        assert!(!store.has_detached_result("older-key").unwrap());
        assert!(store.has_detached_result("equal-key").unwrap());
        let messages = store.load_messages(&session).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "older content");
        assert_eq!(messages[1].content, "equal content");
        assert_eq!(messages[0].created_at.unix_timestamp(), 100);
        assert_eq!(messages[1].created_at.unix_timestamp(), 200);

        assert_eq!(store.prune_detached_results_before(201).unwrap(), 1);
        assert_eq!(store.load_messages(&session).unwrap().len(), 2);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod sender_scope_tests {
    use super::*;

    fn seeded_session(id: &str, platform: &str) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: platform.to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        }
    }

    fn seeded_store() -> StateStore {
        let store = StateStore::open_in_memory().unwrap();
        // Alice and Bob each have a per-user session in one Telegram group,
        // plus DMs; one group row has no sender.
        for (sid, user, chat_id, chat_type) in [
            ("alice_group", Some("111"), Some("-100"), Some("group")),
            ("bob_group", Some("222"), Some("-100"), Some("group")),
            ("anon_group", None, Some("-100"), Some("group")),
            ("alice_dm", Some("111"), Some("111"), Some("dm")),
            ("bob_dm", Some("222"), Some("222"), Some("dm")),
        ] {
            store
                .create_session(&seeded_session(sid, "telegram"))
                .unwrap();
            store
                .set_session_origin(
                    &SessionId(sid.to_owned()),
                    &SessionOrigin {
                        user_id: user.map(str::to_owned),
                        chat_id: chat_id.map(str::to_owned),
                        chat_type: chat_type.map(str::to_owned),
                    },
                )
                .unwrap();
            store
                .append_message(
                    &SessionId(sid.to_owned()),
                    &Message::user(format!("{sid} private budget figure")),
                )
                .unwrap();
        }
        store
    }

    fn bob_group_scope(include_dms: bool) -> SenderScope {
        SenderScope {
            source: "telegram".to_owned(),
            user_id: "222".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms,
        }
    }

    fn origin(
        user_id: Option<&str>,
        chat_id: Option<&str>,
        chat_type: Option<&str>,
    ) -> SessionOrigin {
        SessionOrigin {
            user_id: user_id.map(str::to_owned),
            chat_id: chat_id.map(str::to_owned),
            chat_type: chat_type.map(str::to_owned),
        }
    }

    fn hit_ids(hits: &[SearchHit]) -> Vec<String> {
        hits.iter()
            .map(|hit| hit.session_id.as_str().to_owned())
            .collect()
    }

    fn listed_ids(sessions: &[SessionMetadata]) -> Vec<String> {
        sessions
            .iter()
            .map(|session| session.id.as_str().to_owned())
            .collect()
    }

    #[test]
    fn sender_scope_admits_judges_stored_origin_columns() {
        let scope = SenderScope {
            source: "telegram".to_owned(),
            user_id: "222".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms: false,
        };
        // Matching sender and chat.
        assert!(scope.admits(Some("telegram"), Some("222"), Some("-100"), Some("group")));
        // Wrong platform, sender, or chat.
        assert!(!scope.admits(Some("slack"), Some("222"), Some("-100"), Some("group")));
        assert!(!scope.admits(Some("telegram"), Some("111"), Some("-100"), Some("group")));
        assert!(!scope.admits(Some("telegram"), Some("222"), Some("-200"), Some("group")));
        // An unattributed row is never in anyone's scope, whether its sentinel
        // is stored as SQL `NULL` or as the sticky empty string.
        assert!(!scope.admits(Some("telegram"), None, Some("-100"), Some("group")));
        assert!(!scope.admits(Some("telegram"), Some(""), Some("-100"), Some("group")));
        // A blank scope user id admits nothing.
        let blank = SenderScope {
            user_id: String::new(),
            ..scope.clone()
        };
        assert!(!blank.admits(Some("telegram"), Some("222"), Some("-100"), Some("group")));
        // include_dms admits the sender's own DM sessions only.
        assert!(!scope.admits(Some("telegram"), Some("222"), Some("222"), Some("dm")));
        let operator = SenderScope {
            include_dms: true,
            ..scope.clone()
        };
        assert!(operator.admits(Some("telegram"), Some("222"), Some("222"), Some("dm")));
        assert!(!operator.admits(Some("telegram"), Some("111"), Some("111"), Some("dm")));
    }

    #[test]
    fn session_origin_round_trips_and_normalizes_blank_values() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .create_session(&seeded_session("origin", "telegram"))
            .unwrap();
        assert_eq!(
            store
                .get_session_origin(&SessionId("origin".to_owned()))
                .unwrap(),
            Some(SessionOrigin::default())
        );
        assert!(
            store
                .set_session_origin(
                    &SessionId("origin".to_owned()),
                    &SessionOrigin {
                        user_id: Some(" 222 ".to_owned()),
                        chat_id: Some("-100".to_owned()),
                        chat_type: Some("group".to_owned()),
                    },
                )
                .unwrap()
        );
        assert_eq!(
            store
                .get_session_origin(&SessionId("origin".to_owned()))
                .unwrap(),
            Some(SessionOrigin {
                user_id: Some("222".to_owned()),
                chat_id: Some("-100".to_owned()),
                chat_type: Some("group".to_owned()),
            })
        );
        // A blank overwrite of attributed columns is a conflict, so each
        // column becomes the sticky unattributed sentinel.
        assert!(
            store
                .set_session_origin(
                    &SessionId("origin".to_owned()),
                    &SessionOrigin {
                        user_id: Some("   ".to_owned()),
                        chat_id: None,
                        chat_type: Some(String::new()),
                    },
                )
                .unwrap()
        );
        assert_eq!(
            store
                .get_session_origin(&SessionId("origin".to_owned()))
                .unwrap(),
            Some(SessionOrigin {
                user_id: Some(String::new()),
                chat_id: Some(String::new()),
                chat_type: Some(String::new()),
            })
        );
        // A missing session row reads and writes as absent.
        let missing = SessionId("missing".to_owned());
        assert_eq!(store.get_session_origin(&missing).unwrap(), None);
        assert!(
            !store
                .set_session_origin(&missing, &SessionOrigin::default())
                .unwrap()
        );
    }

    #[test]
    fn changing_a_shared_session_sender_clears_mixed_history_attribution() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("mixed-group".to_owned());
        store
            .create_session(&seeded_session("mixed-group", "telegram"))
            .unwrap();
        for user_id in ["111", "111"] {
            store
                .set_session_origin(
                    &session,
                    &SessionOrigin {
                        user_id: Some(user_id.to_owned()),
                        chat_id: Some("-100".to_owned()),
                        chat_type: Some("group".to_owned()),
                    },
                )
                .unwrap();
        }
        store
            .append_message(&session, &Message::user("sender one's private history"))
            .unwrap();

        store
            .set_session_origin(
                &session,
                &SessionOrigin {
                    user_id: Some("222".to_owned()),
                    chat_id: Some("-100".to_owned()),
                    chat_type: Some("group".to_owned()),
                },
            )
            .unwrap();

        let origin = store.get_session_origin(&session).unwrap();
        assert_eq!(
            origin,
            Some(SessionOrigin {
                user_id: Some(String::new()),
                chat_id: Some("-100".to_owned()),
                chat_type: Some("group".to_owned()),
            })
        );
        let Some(origin) = origin else {
            panic!("mixed group origin must remain stored");
        };
        assert!(!bob_group_scope(false).admits(
            Some("telegram"),
            origin.user_id.as_deref(),
            origin.chat_id.as_deref(),
            origin.chat_type.as_deref(),
        ));
    }

    #[test]
    fn conflicted_sender_sentinel_stays_sticky_across_later_senders() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("three-senders".to_owned());
        store
            .create_session(&seeded_session("three-senders", "telegram"))
            .unwrap();
        store
            .set_session_origin(&session, &origin(Some("111"), Some("-100"), Some("group")))
            .unwrap();
        store
            .append_message(&session, &Message::user("sender one's private history"))
            .unwrap();

        // The second sender conflicts with the first and leaves a sticky
        // unattributed sentinel.
        store
            .set_session_origin(&session, &origin(Some("222"), Some("-100"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some(""), Some("-100"), Some("group")))
        );

        // A third sender cannot reclaim the transcript from that sentinel.
        store
            .set_session_origin(&session, &origin(Some("333"), Some("-100"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some(""), Some("-100"), Some("group")))
        );
        let third_sender_scope = SenderScope {
            source: "telegram".to_owned(),
            user_id: "333".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms: false,
        };
        assert_eq!(
            store
                .search_sessions_scoped("private", 10, Some(&third_sender_scope))
                .unwrap(),
            [] as [SearchHit; 0]
        );
    }

    #[test]
    fn fresh_session_with_only_its_seed_prompt_can_record_origin() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("fresh-seed".to_owned());
        store
            .create_session(&seeded_session("fresh-seed", "telegram"))
            .unwrap();
        store
            .append_message(&session, &Message::system("You are a helpful assistant."))
            .unwrap();

        store
            .set_session_origin(&session, &origin(Some("111"), Some("-100"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some("111"), Some("-100"), Some("group")))
        );
    }

    #[test]
    fn legacy_unattributed_session_with_history_cannot_be_claimed() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("legacy-history".to_owned());
        store
            .create_session(&seeded_session("legacy-history", "telegram"))
            .unwrap();
        store
            .append_message(&session, &Message::user("legacy private history"))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(SessionOrigin::default())
        );

        store
            .set_session_origin(&session, &origin(Some("333"), Some("-100"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some(""), Some(""), Some("")))
        );
        let claimant_scope = SenderScope {
            source: "telegram".to_owned(),
            user_id: "333".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms: false,
        };
        assert_eq!(
            store
                .search_sessions_scoped("legacy", 10, Some(&claimant_scope))
                .unwrap(),
            [] as [SearchHit; 0]
        );
    }

    #[test]
    fn chat_changes_after_history_become_sticky_unattributed_sentinels() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("multi-chat".to_owned());
        store
            .create_session(&seeded_session("multi-chat", "telegram"))
            .unwrap();
        store
            .set_session_origin(&session, &origin(Some("111"), Some("-100"), Some("group")))
            .unwrap();
        store
            .append_message(&session, &Message::user("group private history"))
            .unwrap();

        // The same sender moving this session to another chat must not rewrite
        // its chat identity after history exists.
        store
            .set_session_origin(&session, &origin(Some("111"), Some("-200"), Some("dm")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some("111"), Some(""), Some("")))
        );
        store
            .set_session_origin(&session, &origin(Some("111"), Some("-300"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some("111"), Some(""), Some("")))
        );

        let sender_scope = SenderScope {
            source: "telegram".to_owned(),
            user_id: "111".to_owned(),
            chat_id: "-200".to_owned(),
            include_dms: true,
        };
        assert_eq!(
            store
                .search_sessions_scoped("private", 10, Some(&sender_scope))
                .unwrap(),
            [] as [SearchHit; 0]
        );
    }

    #[test]
    fn scoped_search_keeps_only_sessions_the_scope_admits() {
        let store = seeded_store();

        // Without a scope every seeded root session matches.
        let mut expected_all = hit_ids(&store.search_sessions("budget", 10).unwrap());
        expected_all.sort();
        assert_eq!(
            expected_all,
            vec![
                "alice_dm".to_owned(),
                "alice_group".to_owned(),
                "anon_group".to_owned(),
                "bob_dm".to_owned(),
                "bob_group".to_owned(),
            ]
        );

        // Bob's group scope keeps only his own group session.
        let scope = bob_group_scope(false);
        assert_eq!(
            hit_ids(
                &store
                    .search_sessions_scoped("budget", 10, Some(&scope))
                    .unwrap()
            ),
            vec!["bob_group".to_owned()]
        );
        // A listed operator also recalls their own DMs.
        let operator = bob_group_scope(true);
        let mut operator_hits = hit_ids(
            &store
                .search_sessions_scoped("budget", 10, Some(&operator))
                .unwrap(),
        );
        operator_hits.sort();
        assert_eq!(
            operator_hits,
            vec!["bob_dm".to_owned(), "bob_group".to_owned()]
        );
        // A blank sender id admits nothing (fail closed).
        let blank = SenderScope {
            user_id: String::new(),
            ..bob_group_scope(false)
        };
        assert_eq!(
            store
                .search_sessions_scoped("budget", 10, Some(&blank))
                .unwrap()
                .len(),
            0
        );
        // The LIKE fallback route applies the same predicate.
        assert_eq!(
            hit_ids(
                &store
                    .search_sessions_scoped("!!!", 10, Some(&scope))
                    .unwrap()
            ),
            Vec::<String>::new()
        );
        store
            .append_message(
                &SessionId("bob_group".to_owned()),
                &Message::user("budget !!! marker"),
            )
            .unwrap();
        assert_eq!(
            hit_ids(
                &store
                    .search_sessions_scoped("!!!", 10, Some(&scope))
                    .unwrap()
            ),
            vec!["bob_group".to_owned()]
        );
        // The current-session search keeps its own isolation.
        assert_eq!(
            hit_ids(
                &store
                    .search_session(&SessionId("alice_group".to_owned()), "budget", 10)
                    .unwrap()
            ),
            vec!["alice_group".to_owned()]
        );
    }

    #[test]
    fn scoped_listing_keeps_only_sessions_the_scope_admits() {
        let store = seeded_store();

        let mut expected_all = listed_ids(&store.list_sessions(10, 0).unwrap());
        expected_all.sort();
        assert_eq!(expected_all.len(), 5);

        let scope = bob_group_scope(false);
        assert_eq!(
            listed_ids(&store.list_sessions_scoped(10, 0, Some(&scope)).unwrap()),
            vec!["bob_group".to_owned()]
        );
        let operator = bob_group_scope(true);
        let mut operator_listed =
            listed_ids(&store.list_sessions_scoped(10, 0, Some(&operator)).unwrap());
        operator_listed.sort();
        assert_eq!(
            operator_listed,
            vec!["bob_dm".to_owned(), "bob_group".to_owned()]
        );
        let blank = SenderScope {
            user_id: String::new(),
            ..bob_group_scope(false)
        };
        assert_eq!(
            store
                .list_sessions_scoped(10, 0, Some(&blank))
                .unwrap()
                .len(),
            0
        );
        assert_eq!(store.list_sessions_scoped(0, 0, None).unwrap().len(), 0);
    }

    #[test]
    fn fork_copies_the_source_session_origin() {
        let store = seeded_store();
        let forked = store
            .fork_session(&SessionId("alice_group".to_owned()), None)
            .unwrap();
        assert_eq!(
            store.get_session_origin(&forked.id).unwrap(),
            store
                .get_session_origin(&SessionId("alice_group".to_owned()))
                .unwrap()
        );
        // The fork is searchable under Alice's scope but not Bob's.
        let alice = SenderScope {
            source: "telegram".to_owned(),
            user_id: "111".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms: false,
        };
        assert_eq!(
            store
                .search_sessions_scoped("budget", 10, Some(&alice))
                .unwrap()
                .len(),
            2
        );
    }
}
