//! Detached-result routing, sanitization, and durable delivery.
//!
//! A detached result is addressed by an injective route key
//! (`agent:<namespace>:detached:<session_id>`) and delivered exactly once.
//! Content is bounded and redacted before hashing, the canonical digest covers
//! only the persisted kind, session, and content fields, and the dedupe row is
//! committed atomically with its transcript message.

use std::sync::Arc;
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, Message, Role, SecretScope, SessionId};
use hermes_security::Redactor;
use hermes_storage::{DetachedStoreOutcome, StateStore};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use tokio::sync::Semaphore;

use crate::server::{TurnControls, run_blocking_storage};

/// Route slot identifying a detached session key.
pub const DETACHED_ROUTE_SLOT: &str = "detached";
/// Namespace used when a route does not carry an explicit namespace.
pub const DEFAULT_DETACHED_NAMESPACE: &str = "main";
/// Maximum UTF-8 byte length of one route namespace or session segment.
pub const MAX_DETACHED_SEGMENT_BYTES: usize = 128;
/// Maximum UTF-8 byte length of persisted detached content (64 KiB).
pub const MAX_DETACHED_CONTENT_BYTES: usize = 64 * 1024;
/// Maximum UTF-8 byte length of raw detached input accepted before redaction (256 KiB).
pub const MAX_RAW_DETACHED_INPUT_BYTES: usize = 256 * 1024;
/// Retention window for detached dedupe rows (7 days).
pub const DETACHED_RESULT_RETENTION_SECS: i64 = 7 * 24 * 60 * 60;
/// Interval between periodic detached-result prune sweeps.
pub const DETACHED_PRUNE_INTERVAL: Duration = Duration::from_mins(15);

const MAX_DETACHED_RESULT_KEY_BYTES: usize = 256;
const MAX_DETACHED_SESSION_ID_BYTES: usize = 256;
const MAX_DETACHED_ROUTE_KEY_BYTES: usize = "agent:".len()
    + MAX_DETACHED_SEGMENT_BYTES
    + 1
    + DETACHED_ROUTE_SLOT.len()
    + 1
    + MAX_DETACHED_SEGMENT_BYTES;

/// Closed display classification attached to a delivered detached result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DetachedDisplayKind {
    /// A delegated task finished.
    #[serde(rename = "async_delegation_complete")]
    AsyncDelegationComplete,
    /// A background process finished.
    #[serde(rename = "process_complete")]
    ProcessComplete,
    /// The result is retained without a visible transcript marker.
    #[serde(rename = "hidden")]
    Hidden,
}

impl DetachedDisplayKind {
    /// Canonical wire string.
    #[allow(clippy::trivially_copy_pass_by_ref)]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AsyncDelegationComplete => "async_delegation_complete",
            Self::ProcessComplete => "process_complete",
            Self::Hidden => "hidden",
        }
    }

    /// Parse a canonical display string.
    ///
    /// Unknown values fail closed with [`HermesError::Validation`].
    pub fn parse(raw: &str) -> HermesResult<Self> {
        match raw {
            "async_delegation_complete" => Ok(Self::AsyncDelegationComplete),
            "process_complete" => Ok(Self::ProcessComplete),
            "hidden" => Ok(Self::Hidden),
            _ => Err(HermesError::Validation(
                "invalid detached display_kind".to_owned(),
            )),
        }
    }
}

/// Request to deliver one detached result into a session transcript.
#[derive(Clone, PartialEq, Eq)]
pub struct DetachedDeliveryRequest {
    /// Stable deduplication key.
    pub result_key: String,
    /// Target session.
    pub session_id: SessionId,
    /// Closed display classification.
    pub display_kind: DetachedDisplayKind,
    /// Raw result content (bounded and redacted before persistence).
    pub content: String,
    /// Optional deterministic timestamp in Unix seconds.
    pub recorded_at: Option<i64>,
}

impl std::fmt::Debug for DetachedDeliveryRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DetachedDeliveryRequest")
            .field("result_key", &self.result_key)
            .field("session_id", &self.session_id)
            .field("display_kind", &self.display_kind)
            .field("content_len", &self.content.len())
            .field("recorded_at", &self.recorded_at)
            .finish()
    }
}

/// Result of one detached delivery attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetachedDeliveryOutcome {
    /// The result and its transcript message were committed.
    Recorded {
        /// SQLite row ID of the appended message.
        message_id: i64,
        /// Canonical digest of the persisted payload.
        payload_sha256: String,
        /// Whether content was truncated at the byte cap.
        truncated: bool,
    },
    /// The same key, session, and payload were already recorded.
    Duplicate {
        /// Canonical digest of the persisted payload.
        payload_sha256: String,
    },
    /// The key exists with a different session or payload.
    DigestConflict {
        /// Canonical digest of the attempted payload.
        payload_sha256: String,
    },
    /// The target session already holds an active turn lease.
    DeferredActiveTurn,
}

/// Validated, bounded detached-result dispatcher.
pub struct DetachedResultDispatcher {
    store: Arc<StateStore>,
    storage_permits: Arc<Semaphore>,
    controls: Arc<TurnControls>,
    secrets: Arc<SecretScope>,
}

impl std::fmt::Debug for DetachedResultDispatcher {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DetachedResultDispatcher")
            .finish_non_exhaustive()
    }
}

impl DetachedResultDispatcher {
    /// Build a dispatcher over shared storage and turn-control state.
    pub fn new(
        store: Arc<StateStore>,
        storage_permits: Arc<Semaphore>,
        controls: Arc<TurnControls>,
        secrets: Arc<SecretScope>,
    ) -> Self {
        Self {
            store,
            storage_permits,
            controls,
            secrets,
        }
    }

    /// Deliver one detached result.
    ///
    /// Validation and the active-turn reservation happen before any SQLite
    /// access. The reservation is held across the blocking storage call so a
    /// concurrent turn cannot start between the lease check and the commit.
    pub async fn deliver(
        &self,
        request: DetachedDeliveryRequest,
    ) -> HermesResult<DetachedDeliveryOutcome> {
        validate_result_key(&request.result_key)?;
        validate_session_id(request.session_id.as_str())?;
        if request.content.len() > MAX_RAW_DETACHED_INPUT_BYTES {
            return Err(HermesError::Validation(format!(
                "detached content must not exceed {MAX_RAW_DETACHED_INPUT_BYTES} bytes"
            )));
        }
        if request.content.trim().is_empty() {
            return Err(HermesError::Validation(
                "detached content must not be empty".to_owned(),
            ));
        }

        let Some(turn_guard) = self
            .controls
            .try_begin_detached(request.session_id.clone())?
        else {
            return Ok(DetachedDeliveryOutcome::DeferredActiveTurn);
        };

        let (persisted_content, truncated) = sanitize_content(&request.content, &self.secrets);
        let payload_sha256 = detached_payload_sha256(
            request.display_kind,
            request.session_id.as_str(),
            &persisted_content,
        );
        let recorded_at = request
            .recorded_at
            .unwrap_or_else(|| OffsetDateTime::now_utc().unix_timestamp());
        let created_at = OffsetDateTime::from_unix_timestamp(recorded_at)
            .unwrap_or_else(|_| OffsetDateTime::now_utc());
        let message = Message {
            role: Role::User,
            content: persisted_content,
            images: Vec::new(),
            videos: Vec::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            display_kind: Some(request.display_kind.as_str().to_owned()),
            uid: None,
            created_at,
        };
        let store = Arc::clone(&self.store);
        let result_key = request.result_key;
        let session_id = request.session_id;
        let digest_for_store = payload_sha256.clone();
        let stored = run_blocking_storage(&self.storage_permits, move || {
            let _turn_guard = turn_guard;
            store.deliver_detached_result_once(
                &result_key,
                &session_id,
                &digest_for_store,
                recorded_at,
                &message,
            )
        })
        .await?;

        Ok(match stored {
            DetachedStoreOutcome::Recorded { message_id } => DetachedDeliveryOutcome::Recorded {
                message_id,
                payload_sha256,
                truncated,
            },
            DetachedStoreOutcome::Duplicate => {
                DetachedDeliveryOutcome::Duplicate { payload_sha256 }
            }
            DetachedStoreOutcome::DigestConflict => {
                DetachedDeliveryOutcome::DigestConflict { payload_sha256 }
            }
        })
    }
}

/// Build the injective route key for a detached result.
///
/// A route beginning with `agent:` contributes its second colon-separated
/// segment as the namespace; every other route uses
/// [`DEFAULT_DETACHED_NAMESPACE`]. Invalid namespaces and session segments fail
/// closed with [`HermesError::Validation`].
pub fn detached_key(route: &str, session_id: &str) -> HermesResult<String> {
    if !is_valid_detached_segment(session_id) {
        return Err(HermesError::Validation(
            "detached session_id must be a non-empty segment of at most 128 bytes without colons, whitespace, or control characters".to_owned(),
        ));
    }
    let namespace = if let Some(rest) = route.strip_prefix("agent:") {
        let candidate = rest.split(':').next().unwrap_or_default();
        if !is_valid_detached_segment(candidate) {
            return Err(HermesError::Validation(
                "detached route namespace must be a non-empty segment of at most 128 bytes without colons, whitespace, or control characters".to_owned(),
            ));
        }
        candidate
    } else {
        DEFAULT_DETACHED_NAMESPACE
    };
    Ok(format!(
        "agent:{namespace}:{DETACHED_ROUTE_SLOT}:{session_id}"
    ))
}

/// Extract the session segment from a canonical detached route key.
///
/// Returns `None` unless the key has exactly four colon-separated parts, a
/// literal `agent` prefix, the [`DETACHED_ROUTE_SLOT`] slot, and valid bounded
/// namespace and session segments.
pub fn detached_session_id(key: &str) -> Option<&str> {
    if key.len() > MAX_DETACHED_ROUTE_KEY_BYTES {
        return None;
    }
    let mut parts = key.split(':');
    let prefix = parts.next()?;
    let namespace = parts.next()?;
    let slot = parts.next()?;
    let session_id = parts.next()?;
    if parts.next().is_some()
        || prefix != "agent"
        || slot != DETACHED_ROUTE_SLOT
        || !is_valid_detached_segment(namespace)
        || !is_valid_detached_segment(session_id)
    {
        return None;
    }
    Some(session_id)
}

/// Return whether `key` is a canonical detached route key.
pub fn is_detached_route(key: &str) -> bool {
    detached_session_id(key).is_some()
}

/// Compute the canonical length-prefixed SHA-256 digest of persisted fields.
///
/// Each field is prefixed with its UTF-8 byte length, so content cannot forge a
/// boundary between the session and the payload. The result is 64 lowercase
/// hex characters.
pub fn detached_payload_sha256(
    display_kind: DetachedDisplayKind,
    session_id: &str,
    content: &str,
) -> String {
    let kind = display_kind.as_str();
    let canonical = format!(
        "{}:{}\n{}:{}\n{}:{}",
        kind.len(),
        kind,
        session_id.len(),
        session_id,
        content.len(),
        content
    );
    Redactor::sha256_hex(canonical.as_bytes())
}

fn is_valid_detached_segment(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_DETACHED_SEGMENT_BYTES
        && !value.contains(':')
        && !value.contains('\0')
        && !value.chars().any(char::is_control)
        && !value.chars().any(char::is_whitespace)
}

fn validate_result_key(result_key: &str) -> HermesResult<()> {
    if result_key.is_empty() {
        return Err(HermesError::Validation(
            "detached result_key must not be empty".to_owned(),
        ));
    }
    if result_key.len() > MAX_DETACHED_RESULT_KEY_BYTES {
        return Err(HermesError::Validation(format!(
            "detached result_key must not exceed {MAX_DETACHED_RESULT_KEY_BYTES} bytes"
        )));
    }
    if result_key.chars().any(char::is_control) || result_key.contains('\0') {
        return Err(HermesError::Validation(
            "detached result_key must not contain control characters or NUL".to_owned(),
        ));
    }
    Ok(())
}

fn validate_session_id(session_id: &str) -> HermesResult<()> {
    if session_id.is_empty() {
        return Err(HermesError::Validation(
            "detached session_id must not be empty".to_owned(),
        ));
    }
    if session_id.len() > MAX_DETACHED_SESSION_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "detached session_id must not exceed {MAX_DETACHED_SESSION_ID_BYTES} bytes"
        )));
    }
    if session_id.chars().any(char::is_control) || session_id.contains('\0') {
        return Err(HermesError::Validation(
            "detached session_id must not contain control characters or NUL".to_owned(),
        ));
    }
    Ok(())
}

fn sanitize_content(raw: &str, secrets: &SecretScope) -> (String, bool) {
    let mut content = Redactor::redact_text(raw, Some(secrets));
    let truncated = content.len() > MAX_DETACHED_CONTENT_BYTES;
    if truncated {
        content.truncate(content.floor_char_boundary(MAX_DETACHED_CONTENT_BYTES));
    }
    (content, truncated)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn scoped_secret_straddling_truncation_boundary_is_redacted_before_cut() {
        let marker = ["opaque", "boundary", "marker", "731"].join("-");
        let mut scope = SecretScope::in_memory();
        scope.set("BOUNDARY_SECRET", &marker).unwrap();

        let mut raw = "a".repeat(MAX_DETACHED_CONTENT_BYTES - 6);
        raw.push_str(&marker);
        raw.push_str(" suffix");
        let (content, truncated) = sanitize_content(&raw, &scope);

        assert!(truncated);
        assert!(content.len() <= MAX_DETACHED_CONTENT_BYTES);
        assert!(!content.contains(&marker));
        assert!(!content.contains(&marker[..6]));
    }

    #[test]
    fn detached_request_debug_reports_content_length_without_content() {
        let marker = ["opaque", "debug", "only", "991"].join("-");
        let request = DetachedDeliveryRequest {
            result_key: "debug-key".to_owned(),
            session_id: SessionId("debug-session".to_owned()),
            display_kind: DetachedDisplayKind::ProcessComplete,
            content: format!("prefix {marker} suffix"),
            recorded_at: Some(1),
        };

        let rendered = format!("{request:?}");
        assert!(rendered.contains("content_len"));
        assert!(!rendered.contains(&marker));
    }
}
