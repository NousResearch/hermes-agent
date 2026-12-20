//! Public storage records returned by the Hermes SQLite state store.
//!
//! These types are deliberately transport-neutral: every record is
//! serializable so it can be surfaced by the CLI, gateway, or TUI without
//! tying callers to `rusqlite` row types.

use hermes_core::{Message, SessionId};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;

/// One bounded, ordered slice of a session transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessagePage {
    /// Messages in ascending `(seq, id)` order.
    pub messages: Vec<Message>,
    /// Whether additional rows exist after this page.
    pub has_more: bool,
    /// Sequence number of the last returned message, for `after_seq` continuation.
    pub next_after_seq: Option<i64>,
}

/// A durable, first-write-wins stop marker for one parent session.
///
/// Starting a new turn explicitly clears this admission marker. Cancellation
/// tokens held by older delegations remain stopped, so late outcomes cannot be
/// delivered into that new turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStop {
    /// Parent session whose current delegations were stopped.
    pub session_id: SessionId,
    /// First recorded stop reason.
    pub reason: String,
    /// Time at which the first stop was committed (UTC).
    #[serde(with = "time::serde::rfc3339")]
    pub stopped_at: OffsetDateTime,
}

/// A full-text session search result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Session containing the matching message.
    pub session_id: SessionId,
    /// Human-readable title of the matching session.
    pub session_title: String,
    /// Matched excerpt from the message content.
    pub snippet: String,
    /// Raw SQLite FTS5 BM25 rank (lower values sort before higher values).
    pub rank: f64,
}

/// Recall limited to one sender's sessions, judged by each session's stored
/// origin columns.
///
/// A session is in scope when its stored platform (`source`) equals `source`,
/// its stored `user_id` equals `user_id`, and either its stored `chat_id`
/// equals `chat_id` or (`include_dms`) its stored chat type is `dm`. A blank
/// `user_id` admits nothing, and so does a session with no stored `user_id`:
/// an unattributed row is never in anyone's scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SenderScope {
    /// Owning platform label (`telegram`, `slack`, ...) the session must store.
    pub source: String,
    /// Sender the session must be attributed to.
    pub user_id: String,
    /// Chat the session must belong to (unless `include_dms` admits a DM).
    pub chat_id: String,
    /// Whether the sender's own direct-message sessions are also in scope.
    pub include_dms: bool,
}

impl SenderScope {
    /// Whether a session with these stored columns is in scope; the predicate
    /// the store applies on every search and listing route.
    #[must_use]
    pub fn admits(
        &self,
        source: Option<&str>,
        user_id: Option<&str>,
        chat_id: Option<&str>,
        chat_type: Option<&str>,
    ) -> bool {
        let Some(user_id) = user_id else {
            return false;
        };
        if self.user_id.is_empty()
            || user_id != self.user_id
            || source != Some(self.source.as_str())
        {
            return false;
        }
        chat_id == Some(self.chat_id.as_str()) || (self.include_dms && chat_type == Some("dm"))
    }
}

/// Stored platform origin of one session row: who started it, in which chat,
/// and what kind of chat that was.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionOrigin {
    /// Sender the session is attributed to; `None` when unattributed.
    pub user_id: Option<String>,
    /// Chat the session belongs to; `None` for origin-less sessions.
    pub chat_id: Option<String>,
    /// Platform chat kind (`dm`, `group`, `channel`); `None` when unknown.
    pub chat_type: Option<String>,
}

/// Visibility scope for a persisted memory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryScope {
    /// Guidance visible to the agent itself, such as working preferences.
    Agent,
    /// Durable facts explicitly scoped to the user.
    User,
}

impl MemoryScope {
    /// Return the canonical lowercase SQLite representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::User => "user",
        }
    }

    /// Parse a case-insensitive canonical scope string.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "agent" => Some(Self::Agent),
            "user" => Some(Self::User),
            _ => None,
        }
    }
}

/// A durable agent or user memory entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    /// Stable UUID-like memory identifier.
    pub id: String,
    /// Whether the entry belongs to the agent or the user.
    pub scope: MemoryScope,
    /// Scope-unique memory key.
    pub key: String,
    /// Memory body.
    pub content: String,
    /// Searchable tags attached to the entry.
    pub tags: Vec<String>,
    /// Last update timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub updated_at: OffsetDateTime,
}

/// A configured cron job persisted by the state store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronJobRecord {
    /// Stable job identifier.
    pub id: String,
    /// Human-readable job name.
    pub name: String,
    /// Cron expression controlling execution.
    pub schedule: String,
    /// Prompt sent when the job fires.
    pub prompt: String,
    /// Platform surface that launched or owns the job.
    pub platform: String,
    /// Optional platform-specific delivery target.
    pub target: Option<String>,
    /// Whether the scheduler should execute this job.
    pub enabled: bool,
    /// Next scheduled execution time, when known.
    #[serde(default, with = "time::serde::rfc3339::option")]
    pub next_run_at: Option<OffsetDateTime>,
    /// Last execution time, when the job has run.
    #[serde(default, with = "time::serde::rfc3339::option")]
    pub last_run_at: Option<OffsetDateTime>,
    /// Status of the most recent execution.
    pub last_status: Option<String>,
    /// Creation timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
}

/// A single execution record for a cron job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronRunRecord {
    /// SQLite-assigned execution identifier.
    pub id: i64,
    /// Parent cron job identifier.
    pub job_id: String,
    /// Execution start timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub started_at: OffsetDateTime,
    /// Execution completion timestamp, or `None` while still running.
    #[serde(default, with = "time::serde::rfc3339::option")]
    pub finished_at: Option<OffsetDateTime>,
    /// Terminal or in-progress status label.
    pub status: String,
    /// Short human-readable execution summary.
    pub summary: String,
}

/// A durable response payload associated with a stored session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredResponse {
    /// Stable response identifier.
    pub id: String,
    /// Session that produced the response.
    pub session_id: SessionId,
    /// Model identifier used to produce the response.
    pub model: String,
    /// Terminal or in-progress response status.
    pub status: String,
    /// Opaque JSON payload, stored without interpretation.
    pub payload_json: String,
    /// Creation timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
}

/// An audit record for a context compression pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompressionRecord {
    /// SQLite-assigned compression identifier.
    pub id: i64,
    /// Session whose transcript was compressed.
    pub session_id: SessionId,
    /// Number of messages before compression.
    pub before_count: usize,
    /// Number of messages retained after compression.
    pub after_count: usize,
    /// Human-readable note describing the compression result.
    pub summary_note: String,
    /// Compression timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
}
