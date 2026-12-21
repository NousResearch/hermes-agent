//! OpenAI-compatible HTTP, JSON-RPC WebSocket, and signed webhook servers.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use axum::body::Bytes;
use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, Request, State};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine;
use futures_util::{SinkExt, StreamExt, stream};
use hermes_agent::{
    AIAgent, ApprovalHandler, ApprovalRequest, CheckpointDiff, CheckpointInfo, TurnTraceGuard,
    current_turn_trace, scope_turn_trace,
};
use hermes_core::{
    AgentEvent, ApprovalAudience, ApprovalChoice, ApprovalMode, GatewayConfig, HermesConfig,
    HermesError, HermesHome, HermesResult, Message, SecretScope, SessionId, SessionMetadata,
    TokenUsage,
};
use hermes_cron::CronScheduler;
use hermes_security::approval::{PreapprovedEnableOutcome, PreapprovedRegistry, SkippedReport};
use hermes_security::{PairingGate, Redactor};
use hermes_storage::{SessionOrigin, StateStore, WebhookEventClaim, WebhookEventStatus};
use hmac::{Hmac, Mac};
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinSet;
use tower_http::services::{ServeDir, ServeFile};
use tower_http::set_header::SetResponseHeaderLayer;
use uuid::Uuid;
use zeroize::Zeroizing;

use crate::detached::{
    DETACHED_PRUNE_INTERVAL, DETACHED_RESULT_RETENTION_SECS, DetachedDeliveryOutcome,
    DetachedDeliveryRequest, DetachedDisplayKind, DetachedResultDispatcher,
};
use crate::protocol::{OpenAiChatResponse, PROTOCOL_VERSION};
use crate::telegram_poller::TelegramPollerHealth;

type HmacSha256 = Hmac<Sha256>;
type SharedSender = mpsc::Sender<WsMessage>;
pub(crate) type EventSender = mpsc::Sender<AgentEvent>;

/// Strict Content-Security-Policy applied to every React 19 dashboard response.
///
/// `connect-src 'self'` authorizes both the REST fetches and the same-origin
/// `/ws` upgrade: CSP Level 3 matches `ws:`/`wss:` URLs against `'self'` when
/// host and port match the protecting document, so no wildcard WebSocket
/// schemes are needed. `style-src 'self'` is sufficient because the dashboard
/// ships one bundled stylesheet and only mutates `documentElement.style`
/// through CSSOM, which CSP does not police. Dashboards rendered by a
/// CSP Level 2-only engine (or an older WebKit build that never implemented
/// scheme matching for `'self'`) load and refresh normally, but the browser
/// blocks their `/ws` upgrade, so those clients must switch to the `sse` or
/// `http` chat transport.
pub const DASHBOARD_CSP: &str = "default-src 'self'; connect-src 'self'; style-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";

/// Default first-frame authentication timeout for browser WebSocket connections.
pub const WS_AUTH_TIMEOUT: Duration = Duration::from_secs(5);

/// Default timeout for a parked interactive gateway approval before failing closed.
pub const DEFAULT_APPROVAL_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum length accepted for echoed WhatsApp `hub.challenge` and MS Graph `validationToken` values.
const MAX_WEBHOOK_ECHO_TOKEN_CHARS: usize = 512;
/// Maximum number of messages accepted in a single inbound webhook batch.
const MAX_WEBHOOK_BATCH_MESSAGES: usize = 64;
/// Maximum clock skew accepted for `x-webhook-timestamp` headers (5 minutes).
const WEBHOOK_TIMESTAMP_MAX_SKEW_SECS: u64 = 300;
/// Lease TTL after which an abandoned `processing` webhook row is reclaimed as `failed` (15 min).
const WEBHOOK_PROCESSING_LEASE_SECS: i64 = 900;
/// Interval between periodic stale webhook processing-claim reclaim sweeps.
const WEBHOOK_RECLAIM_INTERVAL: Duration = Duration::from_mins(1);
/// Batch size matching `hermes-storage`'s `WEBHOOK_EVENT_PRUNE_LIMIT`.
const WEBHOOK_RECLAIM_BATCH_LIMIT: usize = 1_000;
/// Maximum concurrent blocking cleanup tasks spawned when abandoned webhook claim guards drop.
const MAX_CONCURRENT_WEBHOOK_CLEANUPS: usize = 16;

static WEBHOOK_CLEANUP_SEMAPHORE: LazyLock<Arc<tokio::sync::Semaphore>> =
    LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_WEBHOOK_CLEANUPS)));

/// Maximum number of pure read-only RPCs executing concurrently on one WebSocket.
const WS_CONCURRENT_READ_LIMIT: usize = 2;
/// Maximum number of read-only RPCs waiting for a running slot before the socket reader applies backpressure.
const WS_WAITING_READ_LIMIT: usize = 16;

/// Maximum number of agent turns executing concurrently across the entire gateway.
const MAX_CONCURRENT_TURNS_GLOBAL: usize = 64;
/// Maximum number of agent turns executing concurrently on one WebSocket connection.
const MAX_CONCURRENT_TURNS_PER_CONN: usize = 8;
/// Maximum number of concurrent read-only RPCs executing across the entire gateway.
const MAX_CONCURRENT_READS_GLOBAL: usize = 32;
/// Maximum number of concurrent blocking `StateStore` mutation calls across the gateway.
const MAX_CONCURRENT_STORAGE_OPS_GLOBAL: usize = 32;
/// Maximum number of in-flight WebSocket control tasks (`/stop`, `/approve`) across the gateway.
const MAX_CONCURRENT_WS_CONTROLS_GLOBAL: usize = 64;
/// Maximum number of in-flight WebSocket control tasks (`/stop`, `/approve`) per connection.
const MAX_CONCURRENT_WS_CONTROLS_PER_CONN: usize = 8;
/// Maximum number of concurrent blocking control-plane cancellation calls across the gateway.
const MAX_CONCURRENT_CONTROL_OPS_GLOBAL: usize = 32;

static CONTROL_DB_SEMAPHORE: LazyLock<Arc<tokio::sync::Semaphore>> = LazyLock::new(|| {
    Arc::new(tokio::sync::Semaphore::new(
        MAX_CONCURRENT_CONTROL_OPS_GLOBAL,
    ))
});

/// Bounded capacity of per-turn live event channels shared by SSE, WS, ACP, and Telegram.
pub(crate) const TURN_EVENT_CHANNEL_CAPACITY: usize = 256;
/// Bounded capacity of the per-stream SSE output frame channel.
const SSE_OUTPUT_CHANNEL_CAPACITY: usize = 256;
/// Bounded capacity of the per-WebSocket outgoing frame channel.
const WS_OUTGOING_CHANNEL_CAPACITY: usize = 256;
/// Maximum time a WebSocket or SSE producer waits on a full outgoing queue before aborting.
const STREAM_SEND_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum WebSocket message size accepted by the upgrade handler (2 MiB).
const WS_MAX_MESSAGE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum single WebSocket frame size accepted by the upgrade handler (1 MiB).
const WS_MAX_FRAME_BYTES: usize = 1024 * 1024;
/// Maximum text frame payload size accepted before first-frame WebSocket authentication (4 KiB).
const WS_PREAUTH_MAX_FRAME_BYTES: usize = 4 * 1024;
/// Maximum total concurrent WebSocket connections across the gateway.
const MAX_WS_CONNECTIONS_TOTAL: usize = 256;
/// Maximum concurrent unauthenticated WebSocket connections awaiting first-frame `auth`.
const MAX_WS_CONNECTIONS_PREAUTH: usize = 64;
/// Maximum byte length accepted for a JSON-RPC string `id`.
const MAX_JSON_RPC_ID_BYTES: usize = 256;
/// Maximum sessions one live WebSocket connection may own.
const MAX_OWNED_SESSIONS_PER_CONN: usize = 256;
const WS_SESSION_OWNERSHIP_ERROR: &str = "session belongs to another connection";

static NEXT_WS_CONNECTION_ID: AtomicU64 = AtomicU64::new(1);

/// Explicit safety cap on simultaneous active-turn entries inside `TurnControls`.
const MAX_ACTIVE_TURNS_TRACKED: usize = 256;
/// Maximum number of distinct sessions holding queued steering messages.
const MAX_STEERING_SESSIONS: usize = 1_024;
/// Maximum number of queued steering messages retained per session.
const MAX_STEERING_PER_SESSION: usize = 32;
/// Maximum byte length accepted for a single queued steering instruction (64 KiB).
const MAX_STEERING_BYTES: usize = 64 * 1024;

/// Maximum number of parked approvals and `call_id` aliases retained by `GatewayApprovalBroker`.
const MAX_PENDING_APPROVALS: usize = 512;
const MAX_APPROVAL_ALIASES: usize = 1_024;

/// Default and maximum row/byte bounds for `session.history` RPC reads.
const SESSION_HISTORY_DEFAULT_LIMIT: usize = 200;
const SESSION_HISTORY_MAX_LIMIT: usize = 1_000;
pub(crate) const SESSION_HISTORY_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Maximum pagination offset accepted by `session.list` and `session.history` RPCs.
const MAX_WS_PAGINATION_OFFSET: usize = 100_000;
/// Maximum Unicode scalar values accepted for a `model` identifier on HTTP and WS routes.
const MAX_MODEL_NAME_CHARS: usize = 256;
/// Maximum Unicode scalar values accepted for a WebSocket session title.
const MAX_SESSION_TITLE_CHARS: usize = 256;
/// Maximum raw UTF-8 bytes accepted before trimming or validating a WebSocket session title.
const MAX_SESSION_TITLE_BYTES: usize = 1024;

#[cfg(test)]
pub(crate) type WsReadHook = dyn Fn(&str) + Send + Sync + 'static;

struct BrokerEntry {
    entry_id: u64,
    session_id: String,
    approval_id: String,
    allow_always: bool,
    allow_session: bool,
    audience: String,
    audience_policy: ApprovalAudience,
    sender: oneshot::Sender<ApprovalChoice>,
}

impl BrokerEntry {
    fn settled(&self, requested: ApprovalChoice) -> ApprovalChoice {
        requested.settled_for(self.allow_always, self.allow_session)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ApprovalResponse<T> {
    Settled(T),
    ActorDenied,
    NotFound,
}

impl<T> ApprovalResponse<T> {
    fn into_settled(self) -> Option<T> {
        match self {
            Self::Settled(settled) => Some(settled),
            Self::ActorDenied | Self::NotFound => None,
        }
    }
}

/// Build the collision-free pending key for one session's approval.
///
/// The session prefix makes two transports that mint the same provider call ID
/// (`call_1`) into distinct entries, so one chat can never overwrite, answer, or
/// deny another chat's prompt.
fn scoped_approval_key(session_id: &str, approval_id: &str) -> String {
    let mut key = String::with_capacity(session_id.len() + approval_id.len() + 1);
    key.push_str(session_id);
    key.push('\u{0}');
    key.push_str(approval_id);
    key
}

/// Split a composite key back into `(session_id, approval_id)`.
fn split_scoped_approval_key(key: &str) -> (&str, &str) {
    key.split_once('\u{0}').unwrap_or((key, ""))
}

#[derive(Default)]
struct BrokerInner {
    /// Pending approvals keyed by `"<session_id>\0<approval_id>"`.
    pending: HashMap<String, BrokerEntry>,
    /// Call-ID aliases keyed by `"<session_id>\0<call_id>"`.
    aliases: HashMap<String, String>,
}

impl BrokerInner {
    fn prune_closed_pending(&mut self) {
        let mut removed = std::collections::HashSet::new();
        self.pending.retain(|key, entry| {
            if entry.sender.is_closed() {
                removed.insert(key.clone());
                false
            } else {
                true
            }
        });
        if !removed.is_empty() {
            self.aliases.retain(|_, target| !removed.contains(target));
        }
    }

    fn keys_for_session(&self, session_id: &str) -> Vec<String> {
        let mut keys: Vec<_> = self
            .pending
            .iter()
            .filter(|(_, entry)| entry.session_id == session_id)
            .map(|(key, entry)| (entry.entry_id, key.clone()))
            .collect();
        keys.sort_by_key(|(entry_id, _)| *entry_id);
        keys.into_iter().map(|(_, key)| key).collect()
    }

    fn remove_entry(&mut self, key: &str) -> Option<BrokerEntry> {
        let entry = self.pending.remove(key)?;
        self.aliases.retain(|_, target| target != key);
        Some(entry)
    }

    /// Every live pending key whose per-request identifier equals `approval_id`.
    fn keys_for_approval(&self, approval_id: &str) -> Vec<String> {
        let mut keys: Vec<_> = self
            .pending
            .iter()
            .filter(|(_, entry)| entry.approval_id == approval_id)
            .map(|(key, _)| key.clone())
            .collect();
        keys.sort();
        keys
    }

    /// Every alias target whose call-ID component equals `call_id`.
    fn alias_targets_for_call(&self, call_id: &str) -> Vec<String> {
        let mut targets: Vec<_> = self
            .aliases
            .iter()
            .filter(|(alias, _)| split_scoped_approval_key(alias).1 == call_id)
            .map(|(_, target)| target.clone())
            .collect();
        targets.sort();
        targets.dedup();
        targets
    }
}

struct PendingApprovalGuard {
    inner: Arc<Mutex<BrokerInner>>,
    key: String,
    entry_id: u64,
}

impl Drop for PendingApprovalGuard {
    fn drop(&mut self) {
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner
            .pending
            .get(&self.key)
            .is_some_and(|entry| entry.entry_id == self.entry_id)
        {
            inner.pending.remove(&self.key);
            inner.aliases.retain(|_, target| target != &self.key);
        }
    }
}

/// Interactive approval broker shared between an [`AIAgent`] and the gateway.
///
/// When a gated tool requires human approval, [`GatewayApprovalBroker`] parks
/// the agent turn on a [`oneshot::Receiver<ApprovalChoice>`] until the gateway
/// delivers a decision via [`GatewayApprovalBroker::respond`]. Dropping,
/// superseding, or timing out a pending prompt always fails closed to
/// [`ApprovalChoice::Deny`].
pub struct GatewayApprovalBroker {
    inner: Arc<Mutex<BrokerInner>>,
    next_id: AtomicU64,
    timeout: Duration,
}

/// Validate an approval or session identifier before emitting it in audit logs.
pub(crate) fn sanitize_audit_identifier(value: &str) -> &str {
    if !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':'))
    {
        value
    } else {
        "[invalid]"
    }
}

impl Default for GatewayApprovalBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for GatewayApprovalBroker {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GatewayApprovalBroker")
            .field("pending_count", &self.pending_count())
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl GatewayApprovalBroker {
    /// Create a broker using [`DEFAULT_APPROVAL_TIMEOUT`].
    pub fn new() -> Self {
        Self::with_timeout(DEFAULT_APPROVAL_TIMEOUT)
    }

    /// Create a broker whose parked approvals fail closed after `timeout`.
    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            inner: Arc::new(Mutex::new(BrokerInner::default())),
            next_id: AtomicU64::new(1),
            timeout,
        }
    }

    /// Register a pending approval channel under `approval_id`.
    ///
    /// The legacy helper has no transport session context, so the identifier
    /// also acts as the session key. Production connectors use
    /// [`Self::register_scoped`].
    pub fn register(&self, approval_id: impl Into<String>) -> oneshot::Receiver<ApprovalChoice> {
        let approval_id = approval_id.into();
        self.register_scoped(approval_id.clone(), approval_id, true, true, String::new())
    }

    /// Register a pending approval scoped to `session_id`.
    ///
    /// `approval_id` is the per-request identifier (normally the live tool call
    /// ID). Entries are keyed by `(session_id, approval_id)`, so two sessions
    /// that mint the same provider call ID never collide or overwrite each
    /// other. Repeating the same pair supersedes only that session's request.
    pub fn register_scoped(
        &self,
        approval_id: impl Into<String>,
        session_id: impl Into<String>,
        allow_always: bool,
        allow_session: bool,
        audience: impl Into<String>,
    ) -> oneshot::Receiver<ApprovalChoice> {
        self.register_scoped_with_policy(
            approval_id,
            session_id,
            allow_always,
            allow_session,
            audience,
            ApprovalAudience::default(),
        )
    }

    #[cfg(test)]
    pub(crate) fn register_scoped_for_audience(
        &self,
        approval_id: impl Into<String>,
        session_id: impl Into<String>,
        allow_always: bool,
        allow_session: bool,
        audience: impl Into<String>,
        audience_policy: ApprovalAudience,
    ) -> oneshot::Receiver<ApprovalChoice> {
        self.register_scoped_with_policy(
            approval_id,
            session_id,
            allow_always,
            allow_session,
            audience,
            audience_policy,
        )
    }

    fn register_scoped_with_policy(
        &self,
        approval_id: impl Into<String>,
        session_id: impl Into<String>,
        allow_always: bool,
        allow_session: bool,
        audience: impl Into<String>,
        audience_policy: ApprovalAudience,
    ) -> oneshot::Receiver<ApprovalChoice> {
        let (sender, receiver) = oneshot::channel();
        let entry_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let approval_id = approval_id.into();
        let session_id = session_id.into();
        let key = scoped_approval_key(&session_id, &approval_id);
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.prune_closed_pending();
        if !inner.pending.contains_key(&key) && inner.pending.len() >= MAX_PENDING_APPROVALS {
            tracing::warn!(
                max = MAX_PENDING_APPROVALS,
                "gateway approval broker pending map saturated; failing closed"
            );
            drop(sender);
            return receiver;
        }
        inner.pending.insert(
            key,
            BrokerEntry {
                entry_id,
                session_id,
                approval_id,
                allow_always,
                allow_session,
                audience: audience.into(),
                audience_policy,
                sender,
            },
        );
        receiver
    }

    /// Associate a live `call_id` with this session's parked approval.
    ///
    /// The alias key includes `session_id`, so the same call ID in another
    /// session can never overwrite or answer this prompt. When the request was
    /// parked under the call ID directly the alias targets it; otherwise this
    /// session must have exactly one live prompt, which is then the
    /// unambiguous target.
    pub fn associate_call_id(&self, session_id: &str, call_id: impl Into<String>) {
        let call_id = call_id.into();
        if session_id.is_empty()
            || call_id.is_empty()
            || session_id.eq_ignore_ascii_case("current")
            || call_id.eq_ignore_ascii_case("current")
        {
            return;
        }
        let alias = scoped_approval_key(session_id, &call_id);
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.prune_closed_pending();
        let direct = scoped_approval_key(session_id, &call_id);
        let key = if inner.pending.contains_key(&direct) {
            direct
        } else {
            let mut keys = inner.keys_for_session(session_id);
            if keys.len() != 1 {
                return;
            }
            keys.remove(0)
        };
        if let Some(existing) = inner.aliases.get(&alias)
            && existing != &key
        {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = sanitize_audit_identifier(session_id),
                approval_id = sanitize_audit_identifier(&call_id),
                "refusing to overwrite an approval call_id alias already bound"
            );
            return;
        }
        if !inner.aliases.contains_key(&alias) && inner.aliases.len() >= MAX_APPROVAL_ALIASES {
            inner.prune_closed_pending();
            if inner.aliases.len() >= MAX_APPROVAL_ALIASES {
                let live_keys: std::collections::HashSet<String> =
                    inner.pending.keys().cloned().collect();
                inner.aliases.retain(|_, target| live_keys.contains(target));
            }
            if inner.aliases.len() >= MAX_APPROVAL_ALIASES {
                tracing::warn!(
                    max = MAX_APPROVAL_ALIASES,
                    "gateway approval broker alias map saturated; dropping new alias"
                );
                return;
            }
        }
        inner.aliases.insert(alias, key);
    }

    /// Deliver `choice` to a pending approval identified only by `approval_id`.
    ///
    /// This legacy surface carries no session scope, so it succeeds only when
    /// exactly one live prompt matches the direct approval key, a recorded
    /// `call_id` alias, or the `"current"` shorthand. When two sessions happen
    /// to use the same provider call ID the match is ambiguous and the decision
    /// is rejected instead of stealing another chat's prompt.
    pub fn respond(&self, approval_id: &str, choice: ApprovalChoice) -> bool {
        let safe_approval = sanitize_audit_identifier(approval_id);
        if approval_id.is_empty() || safe_approval == "[invalid]" {
            let safe_session = "[invalid]";
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because its identifier is invalid"
            );
            return false;
        }
        let (entry, session_key, ambiguous) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut candidates = if approval_id.eq_ignore_ascii_case("current") {
                if inner.pending.len() == 1 {
                    inner.pending.keys().cloned().collect::<Vec<_>>()
                } else {
                    Vec::new()
                }
            } else {
                let mut keys = inner.keys_for_approval(approval_id);
                keys.extend(
                    inner
                        .alias_targets_for_call(approval_id)
                        .into_iter()
                        .filter(|target| inner.pending.contains_key(target)),
                );
                keys.sort();
                keys.dedup();
                keys
            };
            let ambiguous = candidates.len() > 1;
            if candidates.len() == 1 {
                let key = candidates.remove(0);
                if inner
                    .pending
                    .get(&key)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(None))
                {
                    (None, None, false)
                } else if let Some(entry) = inner.remove_entry(&key) {
                    let session_id = entry.session_id.clone();
                    (Some(entry), Some(session_id), false)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, ambiguous)
            }
        };
        let safe_session = session_key
            .as_deref()
            .map_or("[unknown]", sanitize_audit_identifier);
        let accepted = entry.is_some_and(|entry| {
            let settled = entry.settled(choice);
            entry.sender.send(settled).is_ok()
        });
        if accepted {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision accepted"
            );
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                ambiguous,
                "Approval decision rejected because no unambiguous prompt is pending"
            );
        }
        accepted
    }

    /// Deliver `choice` only when every matching pending session is allowed.
    pub fn respond_if_allowed<F>(
        &self,
        approval_id: &str,
        choice: ApprovalChoice,
        mut allow_session: F,
    ) -> Result<bool, (i64, String)>
    where
        F: FnMut(&str) -> bool,
    {
        let safe_approval = sanitize_audit_identifier(approval_id);
        if approval_id.is_empty() || safe_approval == "[invalid]" {
            let safe_session = "[invalid]";
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because its identifier is invalid"
            );
            return Ok(false);
        }
        let (entry, session_key, ambiguous) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut candidates = if approval_id.eq_ignore_ascii_case("current") {
                if inner.pending.len() == 1 {
                    inner.pending.keys().cloned().collect::<Vec<_>>()
                } else {
                    Vec::new()
                }
            } else {
                let mut keys = inner.keys_for_approval(approval_id);
                keys.extend(
                    inner
                        .alias_targets_for_call(approval_id)
                        .into_iter()
                        .filter(|target| inner.pending.contains_key(target)),
                );
                keys.sort();
                keys.dedup();
                keys
            };
            for key in &candidates {
                if let Some(entry) = inner.pending.get(key)
                    && !allow_session(&entry.session_id)
                {
                    return Err((-32001, WS_SESSION_OWNERSHIP_ERROR.to_owned()));
                }
            }
            let ambiguous = candidates.len() > 1;
            if candidates.len() == 1 {
                let key = candidates.remove(0);
                if inner
                    .pending
                    .get(&key)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(None))
                {
                    (None, None, false)
                } else if let Some(entry) = inner.remove_entry(&key) {
                    let session_id = entry.session_id.clone();
                    (Some(entry), Some(session_id), false)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, ambiguous)
            }
        };
        let safe_session = session_key
            .as_deref()
            .map_or("[unknown]", sanitize_audit_identifier);
        let accepted = entry.is_some_and(|entry| {
            let settled = entry.settled(choice);
            entry.sender.send(settled).is_ok()
        });
        if accepted {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision accepted"
            );
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                ambiguous,
                "Approval decision rejected because no unambiguous prompt is pending"
            );
        }
        Ok(accepted)
    }

    /// Deliver `choice` only to the approval parked under `(session_id, approval_id)`.
    ///
    /// `approval_id` may be the exact per-request identifier or a call alias
    /// recorded for this session. The global `"current"` shorthand and every
    /// foreign key are rejected, so this can never answer another chat.
    pub fn respond_for_session(
        &self,
        session_id: &str,
        approval_id: &str,
        choice: ApprovalChoice,
    ) -> bool {
        self.respond_for_session_settled(session_id, approval_id, choice)
            .is_some()
    }

    /// Session-scoped settlement that reports the tier actually granted.
    ///
    /// A request that withheld permanent or session approval downgrades the
    /// requested choice, and the caller receives that effective tier so its
    /// acknowledgement can state what really happened.
    pub fn respond_for_session_settled(
        &self,
        session_id: &str,
        approval_id: &str,
        choice: ApprovalChoice,
    ) -> Option<ApprovalChoice> {
        self.respond_for_session_settled_by_actor(session_id, approval_id, choice, None)
            .into_settled()
    }

    pub(crate) fn respond_for_session_settled_by_actor(
        &self,
        session_id: &str,
        approval_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        let safe_session = sanitize_audit_identifier(session_id);
        let safe_approval = sanitize_audit_identifier(approval_id);
        if session_id.is_empty()
            || approval_id.is_empty()
            || session_id.eq_ignore_ascii_case("current")
            || approval_id.eq_ignore_ascii_case("current")
            || safe_session == "[invalid]"
            || safe_approval == "[invalid]"
        {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because the session-scoped identifier is invalid"
            );
            return ApprovalResponse::NotFound;
        }
        let mut actor_denied = false;
        let entry = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let direct = scoped_approval_key(session_id, approval_id);
            let target = if inner.pending.contains_key(&direct) {
                Some(direct)
            } else if approval_id == session_id {
                let keys = inner.keys_for_session(session_id);
                if keys.len() == 1 {
                    keys.into_iter().next()
                } else {
                    None
                }
            } else {
                inner
                    .aliases
                    .get(&scoped_approval_key(session_id, approval_id))
                    .cloned()
            };
            target.and_then(|target| {
                let matches_session = inner
                    .pending
                    .get(&target)
                    .is_some_and(|entry| entry.session_id == session_id);
                if matches_session {
                    if inner
                        .pending
                        .get(&target)
                        .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id))
                    {
                        actor_denied = true;
                        None
                    } else {
                        inner.remove_entry(&target)
                    }
                } else {
                    if !inner.pending.contains_key(&target) {
                        inner.aliases.retain(|_, key| key != &target);
                    }
                    None
                }
            })
        };
        if actor_denied {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision refused by the configured actor allowlist"
            );
            return ApprovalResponse::ActorDenied;
        }
        let settled = entry.and_then(|entry| {
            let settled = entry.settled(choice);
            entry.sender.send(settled).ok().map(|()| settled)
        });
        if let Some(effective) = settled {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                effective = ?effective,
                "Approval decision accepted"
            );
            ApprovalResponse::Settled(effective)
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because the prompt is missing or belongs to another session"
            );
            ApprovalResponse::NotFound
        }
    }

    /// Deliver `choice` to the single pending approval whose session belongs to
    /// the caller-selected scope and whose identifier matches `approval_id`.
    ///
    /// The direct match is scoped by `matches` before ambiguity is considered.
    /// A session-scoped call-ID alias is consulted only when no direct match
    /// exists. Two or more candidates fail closed so one chat member can never
    /// settle an ambiguous prompt.
    pub fn respond_for_sessions_matching_settled<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        approval_id: &str,
        choice: ApprovalChoice,
    ) -> Option<ApprovalChoice> {
        self.respond_for_sessions_matching_settled_by_actor(matches, approval_id, choice, None)
            .into_settled()
    }

    pub(crate) fn respond_for_sessions_matching_settled_by_actor<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        approval_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        let safe_approval = sanitize_audit_identifier(approval_id);
        if approval_id.is_empty()
            || approval_id.eq_ignore_ascii_case("current")
            || safe_approval == "[invalid]"
        {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = "[unknown]",
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision rejected because the scoped-set identifier is invalid"
            );
            return ApprovalResponse::NotFound;
        }
        let mut actor_denied = false;
        let (entry, session_key, ambiguous) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut candidates: Vec<String> = inner
                .pending
                .iter()
                .filter(|(_, entry)| matches(&entry.session_id) && entry.approval_id == approval_id)
                .map(|(key, _)| key.clone())
                .collect();
            if candidates.is_empty() {
                for (alias, target) in &inner.aliases {
                    let (alias_session, alias_call) = split_scoped_approval_key(alias);
                    if alias_call == approval_id
                        && matches(alias_session)
                        && inner
                            .pending
                            .get(target)
                            .is_some_and(|entry| matches(&entry.session_id))
                    {
                        candidates.push(target.clone());
                    }
                }
            }
            candidates.sort();
            candidates.dedup();
            let ambiguous = candidates.len() > 1;
            if candidates.len() == 1 {
                let key = candidates.remove(0);
                actor_denied = inner
                    .pending
                    .get(&key)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id));
                if actor_denied {
                    let session_id = inner
                        .pending
                        .get(&key)
                        .map(|entry| entry.session_id.clone());
                    (None, session_id, false)
                } else if let Some(entry) = inner.remove_entry(&key) {
                    let session_id = entry.session_id.clone();
                    (Some(entry), Some(session_id), false)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, ambiguous)
            }
        };
        let safe_session = session_key
            .as_deref()
            .map_or("[unknown]", sanitize_audit_identifier);
        if actor_denied {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                "Approval decision refused by the configured actor allowlist"
            );
            return ApprovalResponse::ActorDenied;
        }
        let settled = entry.and_then(|entry| {
            let effective = entry.settled(choice);
            entry.sender.send(effective).ok().map(|()| effective)
        });
        if let Some(effective) = settled {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                effective = ?effective,
                "Approval decision accepted"
            );
            ApprovalResponse::Settled(effective)
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_approval,
                decision = ?choice,
                ambiguous,
                "Approval decision rejected because no unambiguous prompt is pending in scope"
            );
            ApprovalResponse::NotFound
        }
    }

    /// Deliver `choice` only to an approval registered under a non-empty `call_id` alias.
    ///
    /// Unlike [`Self::respond`], this never accepts a direct approval key or the
    /// global `"current"` shorthand. It is intended for connector buttons that
    /// carry only the `call_id` exposed when the approval was requested. If two
    /// sessions recorded the same call ID the alias is ambiguous and the
    /// decision is rejected rather than answering a foreign prompt.
    pub fn respond_by_call_id(&self, call_id: &str, choice: ApprovalChoice) -> bool {
        self.respond_by_call_id_for_actor(call_id, choice, None)
            .into_settled()
            .is_some()
    }

    pub(crate) fn respond_by_call_id_for_actor(
        &self,
        call_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<ApprovalChoice> {
        let safe_call = sanitize_audit_identifier(call_id);
        if call_id.is_empty() || call_id.eq_ignore_ascii_case("current") || safe_call == "[invalid]"
        {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = "[unknown]",
                approval_id = safe_call,
                decision = ?choice,
                "Approval decision rejected because the call-ID-only identifier is invalid"
            );
            return ApprovalResponse::NotFound;
        }
        let mut actor_denied = false;
        let (entry, session_key, ambiguous) = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut targets: Vec<String> = inner
                .alias_targets_for_call(call_id)
                .into_iter()
                .filter(|target| inner.pending.contains_key(target))
                .collect();
            targets.dedup();
            let ambiguous = targets.len() > 1;
            if targets.len() == 1 {
                let target = targets.remove(0);
                actor_denied = inner
                    .pending
                    .get(&target)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id));
                if actor_denied {
                    let session_id = inner
                        .pending
                        .get(&target)
                        .map(|entry| entry.session_id.clone());
                    (None, session_id, false)
                } else if let Some(entry) = inner.remove_entry(&target) {
                    let session_id = entry.session_id.clone();
                    (Some(entry), Some(session_id), false)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, ambiguous)
            }
        };
        let safe_session = session_key
            .as_deref()
            .map_or("[unknown]", sanitize_audit_identifier);
        if actor_denied {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_call,
                decision = ?choice,
                "Approval decision refused by the configured actor allowlist"
            );
            return ApprovalResponse::ActorDenied;
        }
        let settled = entry.and_then(|entry| {
            let settled = entry.settled(choice);
            entry.sender.send(settled).ok().map(|()| settled)
        });
        if let Some(effective) = settled {
            tracing::info!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_call,
                decision = ?choice,
                effective = ?effective,
                "Approval decision accepted through a call-ID alias"
            );
            ApprovalResponse::Settled(effective)
        } else {
            tracing::warn!(
                target: "hermes::audit::approval",
                session_key = safe_session,
                approval_id = safe_call,
                decision = ?choice,
                ambiguous,
                "Approval decision rejected because no unambiguous prompt is pending for the call-ID alias"
            );
            ApprovalResponse::NotFound
        }
    }

    /// Fail closed to deny every approval parked under `session_id`.
    pub fn deny_for_session(&self, session_id: &str) -> bool {
        let entries = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner
                .keys_for_session(session_id)
                .into_iter()
                .filter_map(|key| inner.remove_entry(&key))
                .collect::<Vec<_>>()
        };
        let mut denied_any = false;
        for entry in entries {
            denied_any |= entry.sender.send(ApprovalChoice::Deny).is_ok();
        }
        denied_any
    }

    /// Number of currently parked approval requests.
    pub fn pending_count(&self) -> usize {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner.pending.len()
    }

    /// Number of currently parked approval requests belonging to `session_id`.
    pub fn pending_count_for_session(&self, session_id: &str) -> usize {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        inner
            .keys_for_session(session_id)
            .into_iter()
            .filter(|key| {
                inner
                    .pending
                    .get(key)
                    .is_some_and(|entry| !entry.sender.is_closed())
            })
            .count()
    }

    fn pending_summary(&self, mut allow_session: impl FnMut(&str) -> bool) -> Vec<Value> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut summaries = inner
            .pending
            .iter()
            .filter(|(_, entry)| !entry.sender.is_closed() && allow_session(&entry.session_id))
            .map(|(key, entry)| {
                let call_id = inner
                    .aliases
                    .iter()
                    .filter(|(alias, target)| {
                        *target == key
                            && split_scoped_approval_key(alias).0 == entry.session_id.as_str()
                    })
                    .map(|(alias, _)| split_scoped_approval_key(alias).1)
                    .filter(|call_id| !call_id.is_empty())
                    .min()
                    .unwrap_or(entry.approval_id.as_str());
                let mut restricted_approvers =
                    if entry.audience_policy.declares_approver_restriction() {
                        entry
                            .audience_policy
                            .approvers
                            .iter()
                            .map(|approver| approver.trim().to_owned())
                            .filter(|approver| !approver.is_empty())
                            .collect::<Vec<_>>()
                    } else {
                        Vec::new()
                    };
                restricted_approvers.sort();
                restricted_approvers.dedup();
                (
                    entry.entry_id,
                    json!({
                        "approval_id": entry.approval_id,
                        "session_id": entry.session_id,
                        "call_id": call_id,
                        "restricted_approvers": restricted_approvers,
                    }),
                )
            })
            .collect::<Vec<_>>();
        summaries.sort_by_key(|(entry_id, _)| *entry_id);
        summaries.into_iter().map(|(_, summary)| summary).collect()
    }

    /// Return the pinned choices and audience for a call ID in one session.
    pub fn approval_policy_for_call_in_session(
        &self,
        session_id: &str,
        call_id: &str,
    ) -> Option<(bool, bool, String)> {
        let inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let direct = scoped_approval_key(session_id, call_id);
        let key = if inner.pending.contains_key(&direct) {
            direct
        } else {
            inner
                .aliases
                .get(&scoped_approval_key(session_id, call_id))?
                .clone()
        };
        let entry = inner.pending.get(&key)?;
        if entry.session_id != session_id {
            return None;
        }
        Some((
            entry.allow_always,
            entry.allow_session,
            entry.audience.clone(),
        ))
    }

    /// Settle every pending approval in `session_id`, each at its own offered tier.
    ///
    /// Returns the effective choices actually sent, in request order. A request
    /// that withheld `Always` is downgraded to session (or once) without changing
    /// the tier another request in the same batch receives.
    pub fn respond_all_for_session(
        &self,
        session_id: &str,
        choice: ApprovalChoice,
    ) -> Vec<ApprovalChoice> {
        self.respond_all_for_session_by_actor(session_id, choice, None)
            .into_settled()
            .unwrap_or_default()
    }

    pub(crate) fn respond_all_for_session_by_actor(
        &self,
        session_id: &str,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<Vec<ApprovalChoice>> {
        let entries = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let keys = inner.keys_for_session(session_id);
            if keys.iter().any(|key| {
                inner
                    .pending
                    .get(key)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id))
            }) {
                return ApprovalResponse::ActorDenied;
            }
            keys.into_iter()
                .filter_map(|key| inner.remove_entry(&key))
                .collect::<Vec<_>>()
        };
        let mut settled = Vec::with_capacity(entries.len());
        for entry in entries {
            let effective = entry.settled(choice);
            if entry.sender.send(effective).is_ok() {
                settled.push(effective);
            }
        }
        if settled.is_empty() {
            ApprovalResponse::NotFound
        } else {
            ApprovalResponse::Settled(settled)
        }
    }

    /// Settle every pending approval whose session belongs to the caller-selected
    /// scope, each at its own offered tier.
    ///
    /// The predicate is evaluated only against each entry's exact session key, so
    /// a caller can never reach a prompt outside its own scope.
    pub fn respond_all_for_sessions_matching<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        choice: ApprovalChoice,
    ) -> Vec<ApprovalChoice> {
        self.respond_all_for_sessions_matching_by_actor(matches, choice, None)
            .into_settled()
            .unwrap_or_default()
    }

    pub(crate) fn respond_all_for_sessions_matching_by_actor<F: Fn(&str) -> bool>(
        &self,
        matches: F,
        choice: ApprovalChoice,
        actor_id: Option<&str>,
    ) -> ApprovalResponse<Vec<ApprovalChoice>> {
        let entries = {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            let mut keys: Vec<_> = inner
                .pending
                .iter()
                .filter(|(_, entry)| matches(&entry.session_id))
                .map(|(key, entry)| (entry.entry_id, key.clone()))
                .collect();
            keys.sort_by_key(|(entry_id, _)| *entry_id);
            if keys.iter().any(|(_, key)| {
                inner
                    .pending
                    .get(key)
                    .is_some_and(|entry| !entry.audience_policy.actor_allowed(actor_id))
            }) {
                return ApprovalResponse::ActorDenied;
            }
            keys.into_iter()
                .filter_map(|(_, key)| inner.remove_entry(&key))
                .collect::<Vec<_>>()
        };
        let mut settled = Vec::with_capacity(entries.len());
        for entry in entries {
            let effective = entry.settled(choice);
            if entry.sender.send(effective).is_ok() {
                settled.push(effective);
            }
        }
        if settled.is_empty() {
            ApprovalResponse::NotFound
        } else {
            ApprovalResponse::Settled(settled)
        }
    }

    async fn park(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        let session_id = request.session_id.to_string();
        let approval_id = request
            .request_id
            .as_deref()
            .filter(|id| !id.is_empty())
            .map_or_else(|| session_id.clone(), str::to_owned);
        let key = scoped_approval_key(&session_id, &approval_id);
        let allow_always = request.allow_always;
        let allow_session = request.allow_session;
        let audience = request.audience_line();
        let audience_policy = request.audience.clone();
        let entry_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = oneshot::channel();
        {
            let mut inner = match self.inner.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            inner.prune_closed_pending();
            if !inner.pending.contains_key(&key) && inner.pending.len() >= MAX_PENDING_APPROVALS {
                tracing::warn!(
                    max = MAX_PENDING_APPROVALS,
                    "gateway approval broker pending map saturated; denying request"
                );
                return Ok(ApprovalChoice::Deny);
            }
            inner.pending.insert(
                key.clone(),
                BrokerEntry {
                    entry_id,
                    session_id,
                    approval_id,
                    allow_always,
                    allow_session,
                    audience,
                    audience_policy,
                    sender,
                },
            );
        }
        let _guard = PendingApprovalGuard {
            inner: Arc::clone(&self.inner),
            key,
            entry_id,
        };
        match tokio::time::timeout(self.timeout, receiver).await {
            Ok(Ok(choice)) => Ok(choice),
            Ok(Err(_)) | Err(_) => Ok(ApprovalChoice::Deny),
        }
    }
}

#[async_trait]
impl ApprovalHandler for GatewayApprovalBroker {
    async fn request_approval(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        self.park(request).await
    }

    async fn approve(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        self.park(request).await
    }
}

/// Shared state required by every gateway surface.
pub struct GatewayState {
    /// Agent which executes conversation turns.
    pub agent: Arc<AIAgent>,
    /// Persistent session and transcript store.
    pub store: Arc<StateStore>,
    /// Persistent cron scheduler.
    pub cron: Arc<CronScheduler>,
    /// Cross-surface turn coordinator.
    pub coordinator: Arc<crate::guard::SessionTurnCoordinator>,
    /// Shared per-session active-turn cancellation registry across HTTP, WS, and connectors.
    pub controls: Arc<TurnControls>,
    /// Pairing registry for messaging-platform senders.
    pub pairing: Arc<Mutex<PairingGate>>,
    /// Optional bearer credential for HTTP and WebSocket clients.
    pub bearer_token: Option<Zeroizing<String>>,
    /// Optional shared secret for `x-hermes-signature` webhook verification.
    pub webhook_secret: Option<Zeroizing<String>>,
    /// Optional Meta WhatsApp Cloud API app secret for `X-Hub-Signature-256`.
    pub whatsapp_app_secret: Option<Zeroizing<String>>,
    /// Optional Meta WhatsApp webhook subscription `hub.verify_token`.
    pub whatsapp_verify_token: Option<Zeroizing<String>>,
    /// Optional Microsoft Graph notification `clientState` secret.
    pub msgraph_client_state: Option<Zeroizing<String>>,
    /// Optional interactive approval broker shared with the gateway's [`AIAgent`].
    pub approval_broker: Option<Arc<GatewayApprovalBroker>>,
    /// Health of the outbound Telegram poller when that connector is enabled.
    pub telegram_health: Option<Arc<TelegramPollerHealth>>,
    /// Optional directory containing the built React 19 dashboard (`index.html` + static assets).
    pub web_dist_dir: Option<PathBuf>,
    /// Listener and platform configuration.
    pub config: GatewayConfig,
}

impl GatewayState {
    /// Clone the shared per-session active-turn cancellation registry.
    pub fn turn_controls(&self) -> Arc<TurnControls> {
        Arc::clone(&self.controls)
    }
}

pub(crate) struct RuntimeState {
    pub(crate) agent: Arc<dyn GatewayAgent>,
    pub(crate) store: Arc<StateStore>,
    pub(crate) cron: Arc<CronScheduler>,
    _coordinator: Option<Arc<crate::guard::SessionTurnCoordinator>>,
    pub(crate) pairing: Arc<Mutex<PairingGate>>,
    bearer_token: Option<Zeroizing<String>>,
    webhook_secret: Option<Zeroizing<String>>,
    whatsapp_app_secret: Option<Zeroizing<String>>,
    whatsapp_verify_token: Option<Zeroizing<String>>,
    msgraph_client_state: Option<Zeroizing<String>>,
    pub(crate) redaction_secrets: Arc<SecretScope>,
    pub(crate) approval_broker: Option<Arc<GatewayApprovalBroker>>,
    pub(crate) telegram_health: Option<Arc<TelegramPollerHealth>>,
    /// Raw runtime platform entries keyed by platform name or `<profile>:<platform>`.
    pub(crate) gateway_platforms: Map<String, Value>,
    /// Configured platform names; `None` passes plain platform keys through.
    pub(crate) configured_platforms: Option<HashSet<String>>,
    /// Whether the gateway process is currently running for status projection.
    pub(crate) gateway_running: bool,
    /// Current gateway lifecycle state used for status projection.
    pub(crate) gateway_state: Option<String>,
    web_dist_dir: Option<PathBuf>,
    pub(crate) hermes_home: Option<PathBuf>,
    /// Explicit workspace root override used by the dashboard files API.
    ///
    /// When absent, the files API falls back to [`GatewayAgent::workspace_root`].
    pub(crate) workspace_root: Option<PathBuf>,
    pub(crate) config: GatewayConfig,
    pub(crate) controls: Arc<TurnControls>,
    pub(crate) turn_permits: Arc<tokio::sync::Semaphore>,
    read_permits: Arc<tokio::sync::Semaphore>,
    pub(crate) storage_permits: Arc<tokio::sync::Semaphore>,
    ws_control_permits: Arc<tokio::sync::Semaphore>,
    readyz_probes: Arc<tokio::sync::Semaphore>,
    ws_conn_permits: Arc<tokio::sync::Semaphore>,
    ws_preauth_permits: Arc<tokio::sync::Semaphore>,
    pub(crate) shutdown: Option<watch::Receiver<bool>>,
    ws_auth_timeout: Duration,
    max_concurrent_turns_per_conn: usize,
    max_concurrent_ws_controls_per_conn: usize,
    ws_outgoing_capacity: usize,
    sse_output_capacity: usize,
    stream_send_timeout: Duration,
    pub(crate) strict_session_create: bool,
    /// WebSocket-transport session ownership, bounded per connection by [`MAX_OWNED_SESSIONS_PER_CONN`].
    /// Single-bearer HTTP/dashboard routes do not carry a WebSocket connection ID.
    active_ws_session_owners: Arc<Mutex<HashMap<String, u64>>>,
    #[cfg(test)]
    ws_read_hook: Option<Arc<WsReadHook>>,
}

pub(crate) fn ensure_ws_session_access(
    state: &RuntimeState,
    conn_id: u64,
    session_id: &str,
) -> Result<(), (i64, String)> {
    let owners = match state.active_ws_session_owners.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if owners
        .get(session_id)
        .is_some_and(|owner| *owner != conn_id)
    {
        Err((-32001, WS_SESSION_OWNERSHIP_ERROR.to_owned()))
    } else {
        Ok(())
    }
}

pub(crate) struct WsConnectionState {
    pub(crate) conn_id: u64,
    owned_sessions: HashSet<String>,
    owners: Arc<Mutex<HashMap<String, u64>>>,
}

impl WsConnectionState {
    fn new(state: &RuntimeState) -> Self {
        Self {
            conn_id: NEXT_WS_CONNECTION_ID.fetch_add(1, Ordering::Relaxed),
            owned_sessions: HashSet::new(),
            owners: Arc::clone(&state.active_ws_session_owners),
        }
    }

    pub(crate) fn claim(&mut self, session_id: &SessionId) -> Result<bool, (i64, String)> {
        let key = session_id.as_str();
        if self.owned_sessions.contains(key) {
            return Ok(false);
        }
        if self.owned_sessions.len() >= MAX_OWNED_SESSIONS_PER_CONN {
            return Err((
                -32001,
                "per-connection session ownership limit reached".to_owned(),
            ));
        }
        let mut owners = match self.owners.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if owners.get(key).is_some_and(|owner| *owner != self.conn_id) {
            return Err((-32001, WS_SESSION_OWNERSHIP_ERROR.to_owned()));
        }
        self.owned_sessions.insert(key.to_owned());
        owners.insert(key.to_owned(), self.conn_id);
        Ok(true)
    }

    fn release_claim(&mut self, session_id: &SessionId) {
        let key = session_id.as_str();
        let mut owners = match self.owners.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if owners.get(key) == Some(&self.conn_id) {
            owners.remove(key);
        }
        self.owned_sessions.remove(key);
    }
}

impl Drop for WsConnectionState {
    fn drop(&mut self) {
        let mut owners = match self.owners.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        owners.retain(|_, owner| *owner != self.conn_id);
    }
}

impl RuntimeState {
    fn whatsapp_app_secret(&self) -> Option<Zeroizing<String>> {
        self.whatsapp_app_secret.clone()
    }

    fn whatsapp_verify_token(&self) -> Option<Zeroizing<String>> {
        self.whatsapp_verify_token.clone()
    }

    fn msgraph_client_state(&self) -> Option<Zeroizing<String>> {
        self.msgraph_client_state.clone()
    }

    #[allow(clippy::unnecessary_wraps)]
    pub(crate) fn secrets(&self) -> Option<&SecretScope> {
        Some(self.redaction_secrets.as_ref())
    }

    /// True when the profile home carries an active external drain marker.
    pub(crate) fn drain_requested(&self) -> bool {
        let home = self.hermes_home.clone().or_else(|| {
            self.agent
                .hermes_home()
                .map(|home| home.root().to_path_buf())
        });
        match home {
            Some(home) => crate::drain_control::drain_requested(&home),
            None => false,
        }
    }

    /// Build a dispatcher sharing this runtime's storage, semaphores, leases,
    /// and redaction scope.
    pub fn detached_dispatcher(&self) -> DetachedResultDispatcher {
        DetachedResultDispatcher::new(
            Arc::clone(&self.store),
            Arc::clone(&self.storage_permits),
            Arc::clone(&self.controls),
            Arc::clone(&self.redaction_secrets),
        )
    }
}

fn normalize_secret(secret: Option<Zeroizing<String>>) -> Option<Zeroizing<String>> {
    secret.filter(|value| !value.trim().is_empty())
}

fn build_gateway_secret_scope(
    bearer_token: Option<&Zeroizing<String>>,
    webhook_secret: Option<&Zeroizing<String>>,
    whatsapp_app_secret: Option<&Zeroizing<String>>,
    whatsapp_verify_token: Option<&Zeroizing<String>>,
    msgraph_client_state: Option<&Zeroizing<String>>,
) -> SecretScope {
    let mut scope = SecretScope::in_memory();
    for (name, value) in [
        ("HERMES_GATEWAY_BEARER_TOKEN", bearer_token),
        ("HERMES_GATEWAY_WEBHOOK_SECRET", webhook_secret),
        ("HERMES_WHATSAPP_APP_SECRET", whatsapp_app_secret),
        ("HERMES_WHATSAPP_VERIFY_TOKEN", whatsapp_verify_token),
        ("HERMES_MSGRAPH_CLIENT_STATE", msgraph_client_state),
    ] {
        if let Some(secret) = value {
            let _ = scope.set(name, secret.as_str());
        }
    }
    scope
}

/// Result of an agent turn, normalized for all gateway wire formats.
#[derive(Debug, Clone)]
pub(crate) struct TurnOutput {
    pub(crate) content: String,
    pub(crate) usage: TokenUsage,
}

/// Summary returned by `GatewayAgent::compact_session`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactSummary {
    /// Whether the transcript was actually compacted.
    pub compressed: bool,
    /// Message count before compaction.
    pub before_messages: usize,
    /// Message count after compaction.
    pub after_messages: usize,
}

#[async_trait]
pub(crate) trait GatewayAgent: Send + Sync {
    async fn execute_turn(
        &self,
        session_id: &SessionId,
        prompt: &str,
        events: Option<EventSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<TurnOutput>;

    fn fork_session(
        &self,
        store: &StateStore,
        source_id: &SessionId,
        title: Option<&str>,
    ) -> HermesResult<SessionMetadata> {
        let forked = store.fork_session(source_id, title)?;
        self.transfer_preapproved(source_id, &forked.id);
        Ok(forked)
    }

    /// Carry preapproved-only state to a forked session when supported.
    fn transfer_preapproved(&self, _from: &SessionId, _to: &SessionId) {}

    /// Ensure a transport-generated session exists with its real system prompt.
    async fn create_session(&self, _session_id: &SessionId, _platform: &str) -> HermesResult<()> {
        Ok(())
    }

    /// Whether [`Self::create_session_sync`] performs blocking storage work and
    /// should be dispatched onto Tokio's blocking pool by the gateway server.
    fn uses_blocking_create_session(&self) -> bool {
        false
    }

    /// Synchronous counterpart to [`Self::create_session`] for blocking backends.
    fn create_session_sync(&self, _session_id: &SessionId, _platform: &str) -> HermesResult<()> {
        Ok(())
    }

    /// Stop delegation admission and interrupt children for one parent session.
    fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
        Ok(0)
    }

    /// Queue a mid-turn steering instruction for an active session.
    fn steer(&self, _session_id: &SessionId, _text: &str) -> HermesResult<()> {
        Ok(())
    }

    /// Resolve a parked approval prompt handled directly by the agent backend.
    fn respond_approval(&self, _approval_id: &str, _choice: ApprovalChoice) -> bool {
        false
    }

    /// Pin the audience for approvals raised by this session's next turn.
    fn set_approval_audience(&self, _session_id: &SessionId, _audience: ApprovalAudience) {}

    /// Drop any pinned audience so a later surface cannot inherit it.
    fn clear_approval_audience(&self, _session_id: &SessionId) {}

    /// Whether the active profile currently bypasses interactive approvals.
    fn approval_bypass_live(&self) -> bool {
        false
    }

    /// Enable preapproved-only behavior when supported by this backend.
    fn enable_preapproved(
        &self,
        _session_id: &SessionId,
        _bypass_live: bool,
    ) -> Option<PreapprovedEnableOutcome> {
        None
    }

    /// Disable preapproved-only behavior and return its report when supported.
    fn disable_preapproved(&self, _session_id: &SessionId) -> Option<SkippedReport> {
        None
    }

    /// Whether preapproved-only behavior is active for this session.
    fn is_preapproved_active(&self, _session_id: &SessionId) -> bool {
        false
    }

    /// Whether [`GatewayAgent::execute_turn`] forwards live agent events itself.
    fn streams_events(&self) -> bool {
        false
    }

    /// Return the active model identifier advertised by `GET /v1/models`.
    fn current_model(&self) -> String {
        "hermes".to_owned()
    }

    /// Switch the active model identifier used for subsequent turns on this backend.
    fn set_model(&self, _model: &str) -> HermesResult<()> {
        Err(HermesError::Validation(
            "model switching is not supported by this backend".to_owned(),
        ))
    }

    /// Return whether read-only plan mode is configured on this backend.
    fn plan_mode_configured(&self) -> bool {
        false
    }

    /// Return whether read-only plan mode is currently enabled on this backend.
    fn plan_mode_enabled(&self) -> bool {
        false
    }

    /// Enable or disable read-only plan mode for subsequent turns on this backend.
    ///
    /// Because plan mode is shared across sessions on the backend, callers must
    /// ensure no turn is active if mid-turn toggles are disallowed.
    fn set_plan_mode_enabled(&self, _enabled: bool) -> HermesResult<()> {
        Err(HermesError::Validation(
            "mode switching is not supported by this backend".to_owned(),
        ))
    }

    /// Return sorted `(toolset, sorted tool names)` entries exposed by `GET /v1/toolsets`.
    fn toolset_catalog(&self) -> Vec<(String, Vec<String>)> {
        Vec::new()
    }

    /// Return sorted `(name, description, category)` skill entries exposed by `GET /v1/skills`.
    ///
    /// Implementations must omit filesystem paths and skill bodies.
    fn skills_catalog(&self) -> HermesResult<Vec<(String, String, Option<String>)>> {
        Ok(Vec::new())
    }

    /// Borrow the active typed configuration when this backend exposes one.
    fn hermes_config(&self) -> Option<&HermesConfig> {
        None
    }

    /// Return enabled tool definitions without executing any tool.
    fn tool_definitions(&self) -> Vec<(String, String, Value)> {
        Vec::new()
    }

    /// Invalidate cached skills and return the rediscovered catalog size.
    fn reload_skills(&self) -> HermesResult<usize> {
        Err(HermesError::Validation(
            "skill reload is not supported by this backend".to_owned(),
        ))
    }

    /// Return non-sensitive managed-process lifecycle snapshots.
    fn process_status_snapshots(&self) -> Vec<Value> {
        Vec::new()
    }

    /// Return the live delegation registry snapshot when supported.
    fn delegation_status_snapshot(&self) -> Option<Value> {
        None
    }

    /// Compact one session's transcript on demand.
    async fn compact_session(
        &self,
        _session_id: &SessionId,
        _cancel: watch::Receiver<bool>,
    ) -> HermesResult<CompactSummary> {
        Err(HermesError::Validation(
            "session compaction is not supported by this backend".to_owned(),
        ))
    }

    /// Roll back the workspace to the latest checkpoint for `session_id`, returning its turn number.
    async fn rollback_latest_checkpoint(
        &self,
        _session_id: &SessionId,
    ) -> HermesResult<Option<u64>> {
        Err(HermesError::Validation(
            "checkpoint rollback is not supported by this backend".to_owned(),
        ))
    }

    /// List session checkpoints, or `None` when the backend does not checkpoint.
    async fn list_checkpoints(
        &self,
        _session_id: &SessionId,
    ) -> HermesResult<Option<Vec<CheckpointInfo>>> {
        Ok(None)
    }

    /// Return a bounded checkpoint diff without mutating the workspace.
    async fn checkpoint_diff(
        &self,
        _session_id: &SessionId,
        _checkpoint_id: &str,
    ) -> HermesResult<CheckpointDiff> {
        Err(HermesError::Validation(
            "checkpoint diffs are not supported by this backend".to_owned(),
        ))
    }

    /// Return cumulative changes since the session's earliest checkpoint.
    async fn checkpoint_session_diff(
        &self,
        _session_id: &SessionId,
    ) -> HermesResult<Option<CheckpointDiff>> {
        Err(HermesError::Validation(
            "checkpoint diffs are not supported by this backend".to_owned(),
        ))
    }

    /// Restore one checkpoint through the backend's rollback guard.
    async fn rollback_checkpoint_by_id(
        &self,
        _session_id: &SessionId,
        _checkpoint_id: &str,
    ) -> HermesResult<CheckpointInfo> {
        Err(HermesError::Validation(
            "checkpoint rollback is not supported by this backend".to_owned(),
        ))
    }

    /// Kill one process only if the session owns it.
    fn kill_session_process(
        &self,
        _session_id: &SessionId,
        _process_id: &str,
    ) -> HermesResult<bool> {
        Ok(false)
    }

    /// Kill all processes owned by one session.
    fn stop_session_processes(&self, _session_id: &SessionId) -> HermesResult<usize> {
        Ok(0)
    }

    /// Cancel one child after verifying its direct-parent lineage.
    fn cancel_delegated_child(
        &self,
        _parent_session_id: &SessionId,
        _child_session_id: &str,
    ) -> HermesResult<bool> {
        Ok(false)
    }

    /// Return the authoritative workspace root this backend executes tools in.
    ///
    /// The dashboard files API confines every read and write under this root.
    /// Backends that cannot name one keep the default `None`, which makes the
    /// files API fail closed.
    fn workspace_root(&self) -> Option<&std::path::Path> {
        None
    }

    /// Return the authoritative profile-scoped [`HermesHome`] for this backend.
    ///
    /// The dashboard files API and the outbound media guard derive credential
    /// exclusions from this home and its sibling profiles.
    fn hermes_home(&self) -> Option<&HermesHome> {
        None
    }

    /// Return the profile-scoped [`SecretScope`] this backend redacts with.
    ///
    /// Gateways scan outbound file reads against both this scope and their own
    /// platform credential scope. Backends that do not own a profile store keep
    /// the default `None`, so the gateway scope remains authoritative.
    fn profile_secrets(&self) -> Option<Arc<SecretScope>> {
        None
    }
}

struct PromptSubmitChunkedBackend {
    chunks: Vec<String>,
}

#[async_trait]
impl GatewayAgent for PromptSubmitChunkedBackend {
    async fn execute_turn(
        &self,
        _session_id: &SessionId,
        _prompt: &str,
        events: Option<EventSender>,
        _cancel: watch::Receiver<bool>,
    ) -> HermesResult<TurnOutput> {
        if let Some(events) = events {
            for delta in &self.chunks {
                events
                    .send(AgentEvent::TextDelta {
                        delta: delta.clone(),
                    })
                    .await
                    .map_err(|_| {
                        HermesError::Cancelled("scripted stream receiver closed".to_owned())
                    })?;
            }
        }
        Ok(TurnOutput {
            content: self.chunks.concat(),
            usage: TokenUsage::default(),
        })
    }

    fn streams_events(&self) -> bool {
        true
    }
}

#[async_trait]
impl GatewayAgent for AIAgent {
    fn workspace_root(&self) -> Option<&std::path::Path> {
        Some(self.agent_config().workspace_root.as_path())
    }

    fn hermes_home(&self) -> Option<&HermesHome> {
        Some(&self.agent_config().home)
    }

    fn profile_secrets(&self) -> Option<Arc<SecretScope>> {
        Some(self.secrets())
    }

    fn set_approval_audience(&self, session_id: &SessionId, audience: ApprovalAudience) {
        AIAgent::set_approval_audience(self, session_id.clone(), audience);
    }

    fn clear_approval_audience(&self, session_id: &SessionId) {
        AIAgent::clear_approval_audience(self, session_id);
    }

    fn approval_bypass_live(&self) -> bool {
        self.config().approval.mode == ApprovalMode::Yolo
    }

    fn enable_preapproved(
        &self,
        session_id: &SessionId,
        bypass_live: bool,
    ) -> Option<PreapprovedEnableOutcome> {
        Some(AIAgent::enable_preapproved(self, session_id, bypass_live))
    }

    fn disable_preapproved(&self, session_id: &SessionId) -> Option<SkippedReport> {
        AIAgent::disable_preapproved(self, session_id)
    }

    fn is_preapproved_active(&self, session_id: &SessionId) -> bool {
        AIAgent::is_preapproved_active(self, session_id)
    }

    fn fork_session(
        &self,
        _store: &StateStore,
        source_id: &SessionId,
        title: Option<&str>,
    ) -> HermesResult<SessionMetadata> {
        let forked = AIAgent::fork_session(self, source_id, title)?;
        AIAgent::transfer_preapproved(self, source_id, &forked.id);
        Ok(forked)
    }

    async fn execute_turn(
        &self,
        session_id: &SessionId,
        prompt: &str,
        events: Option<EventSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<TurnOutput> {
        let output = if let Some(events) = events {
            let mut receiver = self.subscribe_session(session_id.clone());
            let (done_tx, mut done_rx) = watch::channel(false);
            let mut forward_cancel = cancel.clone();
            let forwarder = tokio::spawn(async move {
                loop {
                    if shutdown_requested(Some(&forward_cancel)) {
                        break;
                    }
                    tokio::select! {
                        () = wait_for_shutdown(&mut forward_cancel) => break,
                        () = wait_for_shutdown(&mut done_rx) => {
                            while let Ok(event) = receiver.try_recv() {
                                if !forward_agent_event(
                                    &events,
                                    event,
                                    &mut forward_cancel,
                                    &mut done_rx,
                                )
                                .await
                                {
                                    break;
                                }
                            }
                            break;
                        }
                        event = receiver.recv() => {
                            match event {
                                Some(event) => {
                                    if !forward_agent_event(
                                        &events,
                                        event,
                                        &mut forward_cancel,
                                        &mut done_rx,
                                    )
                                    .await
                                    {
                                        break;
                                    }
                                }
                                None => break,
                            }
                        }
                    }
                }
            });
            let result = self.run_turn(session_id, prompt, cancel).await;
            let _ = done_tx.send(true);
            if let Err(error) = forwarder.await {
                tracing::warn!(%error, "gateway event forwarder task failed");
            }
            result
        } else {
            self.run_turn(session_id, prompt, cancel).await
        };
        // The audience pin is per turn: never let it leak into a later turn
        // that did not re-pin one, including on failure.
        AIAgent::clear_approval_audience(self, session_id);
        let output = output?;
        Ok(TurnOutput {
            content: output.final_response,
            usage: output.usage,
        })
    }

    async fn create_session(&self, session_id: &SessionId, platform: &str) -> HermesResult<()> {
        AIAgent::ensure_session(self, session_id, platform).map(|_| ())
    }

    fn uses_blocking_create_session(&self) -> bool {
        true
    }

    fn create_session_sync(&self, session_id: &SessionId, platform: &str) -> HermesResult<()> {
        AIAgent::ensure_session(self, session_id, platform).map(|_| ())
    }

    fn stop_session(&self, session_id: &SessionId, reason: &str) -> HermesResult<usize> {
        AIAgent::stop_session(self, session_id, reason).map(|report| report.interrupted_children)
    }

    fn steer(&self, session_id: &SessionId, text: &str) -> HermesResult<()> {
        self.try_steer_session(session_id, text)
    }

    fn streams_events(&self) -> bool {
        true
    }

    fn current_model(&self) -> String {
        AIAgent::current_model(self)
    }

    fn set_model(&self, model: &str) -> HermesResult<()> {
        AIAgent::set_model(self, model)
    }

    fn plan_mode_configured(&self) -> bool {
        self.plan_mode().is_some()
    }

    fn plan_mode_enabled(&self) -> bool {
        AIAgent::plan_mode_enabled(self)
    }

    fn set_plan_mode_enabled(&self, enabled: bool) -> HermesResult<()> {
        AIAgent::set_plan_mode_enabled(self, enabled)
    }

    fn toolset_catalog(&self) -> Vec<(String, Vec<String>)> {
        AIAgent::toolset_catalog(self)
    }

    fn skills_catalog(&self) -> HermesResult<Vec<(String, String, Option<String>)>> {
        AIAgent::skills_catalog(self)
    }

    fn hermes_config(&self) -> Option<&HermesConfig> {
        Some(AIAgent::config(self))
    }

    fn tool_definitions(&self) -> Vec<(String, String, Value)> {
        AIAgent::tool_definition_summaries(self)
    }

    fn reload_skills(&self) -> HermesResult<usize> {
        AIAgent::reload_skills(self)
    }

    fn process_status_snapshots(&self) -> Vec<Value> {
        AIAgent::process_status_snapshots(self)
    }

    fn delegation_status_snapshot(&self) -> Option<Value> {
        Some(AIAgent::delegation_status_snapshot(self))
    }

    async fn compact_session(
        &self,
        session_id: &SessionId,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<CompactSummary> {
        let outcome = AIAgent::compact_session(self, session_id, cancel).await?;
        Ok(CompactSummary {
            compressed: outcome.compressed,
            before_messages: outcome.before_messages,
            after_messages: outcome.after_messages,
        })
    }

    async fn list_checkpoints(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<Vec<CheckpointInfo>>> {
        AIAgent::list_checkpoints(self, session_id).await
    }

    async fn checkpoint_diff(
        &self,
        session_id: &SessionId,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointDiff> {
        AIAgent::checkpoint_diff(self, session_id, checkpoint_id).await
    }

    async fn checkpoint_session_diff(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<CheckpointDiff>> {
        AIAgent::checkpoint_session_diff(self, session_id).await
    }

    async fn rollback_checkpoint_by_id(
        &self,
        session_id: &SessionId,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointInfo> {
        AIAgent::rollback_checkpoint_by_id(self, session_id, checkpoint_id).await
    }

    fn kill_session_process(&self, session_id: &SessionId, process_id: &str) -> HermesResult<bool> {
        AIAgent::kill_session_process(self, session_id, process_id)
    }

    fn stop_session_processes(&self, session_id: &SessionId) -> HermesResult<usize> {
        AIAgent::stop_session_processes(self, session_id)
    }

    fn cancel_delegated_child(
        &self,
        parent_session_id: &SessionId,
        child_session_id: &str,
    ) -> HermesResult<bool> {
        AIAgent::cancel_delegated_child(self, parent_session_id, child_session_id)
    }

    async fn rollback_latest_checkpoint(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<u64>> {
        let Some(checkpoints) = self.checkpoints() else {
            return Err(HermesError::Validation(
                "checkpoints are not configured for this workspace".to_owned(),
            ));
        };
        let latest = checkpoints
            .list(&self.agent_config().workspace_root, session_id.as_str())
            .await?
            .into_iter()
            .max_by(|left, right| {
                left.turn
                    .cmp(&right.turn)
                    .then_with(|| left.created_at_epoch_secs.cmp(&right.created_at_epoch_secs))
                    .then_with(|| left.id.cmp(&right.id))
            });
        let Some(latest) = latest else {
            return Ok(None);
        };
        let restored = self.rollback_checkpoint(session_id, &latest.id).await?;
        Ok(Some(restored.turn))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ControlAction {
    Stop,
    Approve(ApprovalChoice),
    ApproveAll(ApprovalChoice),
    Approvals(String),
    Pair(String),
    None,
}

fn control_approval_choice(raw: Option<&str>) -> Option<ApprovalChoice> {
    match raw {
        None | Some("once" | "1") => Some(ApprovalChoice::ApproveOnce),
        Some("deny" | "no" | "reject") => Some(ApprovalChoice::Deny),
        Some("session") => Some(ApprovalChoice::ApproveSession),
        Some("always") => Some(ApprovalChoice::ApproveAlways),
        Some(_) => None,
    }
}

/// Short, user-facing label for the tier a decision actually settled at.
pub(crate) fn approval_choice_label(choice: ApprovalChoice) -> &'static str {
    match choice {
        ApprovalChoice::ApproveOnce => "approved once",
        ApprovalChoice::ApproveSession => "approved for this session",
        ApprovalChoice::ApproveAlways => "approved permanently",
        ApprovalChoice::Deny => "denied",
    }
}

/// Summarize the effective tiers of a batch settlement.
///
/// A `/approve all always` batch can downgrade individual prompts that withheld
/// `Always`; this names what each one actually received instead of implying
/// every request was approved permanently.
pub(crate) fn summarize_approval_choices(choices: &[ApprovalChoice]) -> String {
    let mut once = 0_usize;
    let mut session = 0_usize;
    let mut always = 0_usize;
    let mut denied = 0_usize;
    for choice in choices {
        match choice {
            ApprovalChoice::ApproveOnce => once += 1,
            ApprovalChoice::ApproveSession => session += 1,
            ApprovalChoice::ApproveAlways => always += 1,
            ApprovalChoice::Deny => denied += 1,
        }
    }
    let mut parts = Vec::new();
    if always > 0 {
        parts.push(format!("{always} permanently"));
    }
    if session > 0 {
        parts.push(format!("{session} for this session"));
    }
    if once > 0 {
        parts.push(format!("{once} once"));
    }
    if denied > 0 {
        parts.push(format!("{denied} denied"));
    }
    if parts.is_empty() {
        "no decisions".to_owned()
    } else {
        parts.join(", ")
    }
}

pub(crate) fn control_action(input: &str) -> ControlAction {
    let trimmed = input.trim();
    let mut words = trimmed.split_whitespace();
    let Some(command) = words.next() else {
        return ControlAction::None;
    };
    match command.to_ascii_lowercase().as_str() {
        "/stop" | "/cancel" => ControlAction::Stop,
        "/approve" => {
            let first = words.next().map(str::to_ascii_lowercase);
            let second = words.next().map(str::to_ascii_lowercase);
            let third = words.next();
            if first.as_deref() == Some("all") && third.is_none() {
                return control_approval_choice(second.as_deref())
                    .map_or(ControlAction::None, ControlAction::ApproveAll);
            }
            if second.is_some() || third.is_some() {
                return ControlAction::None;
            }
            control_approval_choice(first.as_deref())
                .map_or(ControlAction::None, ControlAction::Approve)
        }
        "/deny" | "/reject" => ControlAction::Approve(ApprovalChoice::Deny),
        "/approvals" => ControlAction::Approvals(words.collect::<Vec<_>>().join(" ")),
        "/pair" => words.next().map_or(ControlAction::None, |code| {
            ControlAction::Pair(code.to_owned())
        }),
        _ => ControlAction::None,
    }
}

const APPROVALS_USAGE: &str =
    "Usage: /approvals preapproved | off | disable | ask | safe | smart | yolo";

fn approvals_actor_allowed(
    config_path: Option<&std::path::Path>,
    platform: &str,
    sender_id: &str,
    statically_allowed: bool,
    chat_type: Option<&str>,
    chat_id: Option<&str>,
) -> bool {
    crate::slash_access::is_private_chat(platform, chat_type, chat_id, false)
        && crate::slash_access::is_private_owner_sender(
            config_path,
            platform,
            sender_id,
            statically_allowed,
        )
}

pub(crate) fn approvals_command_reply(
    agent: &dyn GatewayAgent,
    session_id: &SessionId,
    argument: &str,
) -> (bool, String) {
    let normalized = argument.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "preapproved" => {
            let Some(outcome) = agent.enable_preapproved(session_id, agent.approval_bypass_live())
            else {
                return (
                    false,
                    "This chat cannot enable preapproved-only actions. No settings were changed."
                        .to_owned(),
                );
            };
            if outcome.refused {
                return (
                    false,
                    "Preapproved-only was not enabled because the current profile uses YOLO approvals. Choose a non-bypass profile first; no configuration was changed."
                        .to_owned(),
                );
            }
            if outcome.changed {
                (
                    true,
                    "Preapproved-only enabled for this chat. Existing explicit approvals remain allowed; new approval requests will be skipped. No configuration was changed."
                        .to_owned(),
                )
            } else if agent.is_preapproved_active(session_id) {
                (
                    true,
                    "Preapproved-only is already active for this chat. No configuration was changed."
                        .to_owned(),
                )
            } else {
                (
                    false,
                    "Preapproved-only could not be enabled for this chat. No settings were changed."
                        .to_owned(),
                )
            }
        }
        "off" | "disable" | "ask" | "safe" | "smart" | "yolo" => {
            let was_active = agent.is_preapproved_active(session_id);
            let report = agent.disable_preapproved(session_id);
            let mut message = if was_active {
                "Preapproved-only disabled for this chat.".to_owned()
            } else {
                "Preapproved-only was not active for this chat.".to_owned()
            };
            if matches!(normalized.as_str(), "ask" | "safe" | "smart" | "yolo") {
                message.push_str(" The requested profile mode was not applied.");
            }
            message.push_str(" The profile approval mode and config.yaml were not changed.");
            if let Some(report) = report.filter(|report| report.total > 0) {
                message.push_str("\n\n");
                message.push_str(&PreapprovedRegistry::format_human_report(&report));
            }
            (true, message)
        }
        _ => (false, APPROVALS_USAGE.to_owned()),
    }
}

/// Shared per-session active-turn cancellation and steering registry.
#[derive(Default)]
pub struct TurnControls {
    active: Mutex<HashMap<SessionId, ActiveTurnSlot>>,
    shutting_down: AtomicBool,
    next_generation: AtomicU64,
    steering: Mutex<HashMap<SessionId, Vec<String>>>,
}

struct ActiveTurnSlot {
    generation: u64,
    cancel: watch::Sender<bool>,
}

impl TurnControls {
    pub(crate) fn begin(
        self: &Arc<Self>,
        session_id: SessionId,
    ) -> HermesResult<(watch::Receiver<bool>, ActiveTurn)> {
        let mut active = self.active.lock().map_err(|_| {
            HermesError::Storage("turn cancellation registry is poisoned".to_owned())
        })?;
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(HermesError::Cancelled(
                "gateway is shutting down".to_owned(),
            ));
        }
        if active.contains_key(&session_id) {
            return Err(HermesError::Validation(format!(
                "session '{session_id}' already has a running turn"
            )));
        }
        if active.len() >= MAX_ACTIVE_TURNS_TRACKED {
            return Err(HermesError::Conflict(
                "too many concurrent turns".to_owned(),
            ));
        }
        let previous = self
            .next_generation
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |generation| {
                generation.checked_add(1)
            })
            .map_err(|_| HermesError::Storage("turn generation exhausted".to_owned()))?;
        let generation = previous.saturating_add(1);
        let (sender, receiver) = watch::channel(false);
        active.insert(
            session_id.clone(),
            ActiveTurnSlot {
                generation,
                cancel: sender,
            },
        );
        drop(active);
        Ok((
            receiver,
            ActiveTurn {
                controls: Arc::clone(self),
                session_id,
                generation,
            },
        ))
    }

    pub(crate) fn cancel(&self, session_id: &SessionId) -> bool {
        let Ok(active) = self.active.lock() else {
            return false;
        };
        let Some(slot) = active.get(session_id) else {
            return false;
        };
        slot.cancel.send(true).is_ok()
    }

    pub(crate) fn begin_shutdown(&self) {
        let active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.shutting_down.store(true, Ordering::Release);
        for slot in active.values() {
            let _ = slot.cancel.send(true);
        }
    }

    pub(crate) fn cancel_generation(&self, session_id: &SessionId, generation: u64) -> bool {
        let Ok(active) = self.active.lock() else {
            return false;
        };
        let Some(slot) = active.get(session_id) else {
            return false;
        };
        slot.generation == generation && slot.cancel.send(true).is_ok()
    }

    /// Return whether any session currently holds an active turn lease.
    ///
    /// Fails closed (returns `true`) if the internal registry mutex is poisoned.
    pub fn has_any_active_turn(&self) -> bool {
        let Ok(active) = self.active.lock() else {
            return true;
        };
        !active.is_empty()
    }

    /// Return whether `session_id` currently holds an active turn lease.
    ///
    /// Fails closed (returns `true`) if the internal registry mutex is poisoned.
    pub fn has_active_turn(&self, session_id: &SessionId) -> bool {
        self.active
            .lock()
            .map_or(true, |active| active.contains_key(session_id))
    }

    pub(crate) fn ws_control_status(&self, session_id: &SessionId) -> (bool, bool, bool) {
        let shutting_down = self.shutting_down.load(Ordering::Acquire);
        match self.active.lock() {
            Ok(active) => active
                .get(session_id)
                .map_or((false, false, shutting_down), |slot| {
                    (true, *slot.cancel.borrow(), shutting_down)
                }),
            Err(_) => (true, true, shutting_down),
        }
    }

    /// Reserve an active-turn slot for a detached delivery.
    ///
    /// Returns `Ok(None)` when the session already holds a turn so the caller
    /// can defer without treating contention as an error. Shutdown and the
    /// tracked-turn cap fail closed. The returned guard holds the slot until it
    /// is dropped.
    pub(crate) fn try_begin_detached(
        self: &Arc<Self>,
        session_id: SessionId,
    ) -> HermesResult<Option<ActiveTurn>> {
        let mut active = self.active.lock().map_err(|_| {
            HermesError::Storage("turn cancellation registry is poisoned".to_owned())
        })?;
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(HermesError::Cancelled(
                "gateway is shutting down".to_owned(),
            ));
        }
        if active.contains_key(&session_id) {
            return Ok(None);
        }
        if active.len() >= MAX_ACTIVE_TURNS_TRACKED {
            return Err(HermesError::Conflict(
                "too many concurrent turns".to_owned(),
            ));
        }
        let previous = self
            .next_generation
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |generation| {
                generation.checked_add(1)
            })
            .map_err(|_| HermesError::Storage("turn generation exhausted".to_owned()))?;
        let generation = previous.saturating_add(1);
        let (sender, _receiver) = watch::channel(false);
        active.insert(
            session_id.clone(),
            ActiveTurnSlot {
                generation,
                cancel: sender,
            },
        );
        drop(active);
        Ok(Some(ActiveTurn {
            controls: Arc::clone(self),
            session_id,
            generation,
        }))
    }

    fn steer(&self, session_id: SessionId, text: String) -> HermesResult<()> {
        if text.trim().is_empty() {
            return Err(HermesError::Validation(
                "steering instruction must not be empty".to_owned(),
            ));
        }
        if text.len() > MAX_STEERING_BYTES {
            return Err(HermesError::Validation(format!(
                "steering instruction exceeds maximum length of {MAX_STEERING_BYTES} bytes"
            )));
        }
        let mut steering = self
            .steering
            .lock()
            .map_err(|_| HermesError::Storage("turn steering registry is poisoned".to_owned()))?;
        steering.retain(|_, queue| !queue.is_empty());
        if !steering.contains_key(&session_id) && steering.len() >= MAX_STEERING_SESSIONS {
            return Err(HermesError::Validation(
                "too many sessions with queued steering instructions".to_owned(),
            ));
        }
        let queue = steering.entry(session_id).or_default();
        if queue.len() >= MAX_STEERING_PER_SESSION {
            return Err(HermesError::Validation(format!(
                "session already has {MAX_STEERING_PER_SESSION} queued steering instructions"
            )));
        }
        queue.push(text);
        Ok(())
    }

    fn take_steering(&self, session_id: &SessionId) -> Vec<String> {
        self.steering
            .lock()
            .ok()
            .and_then(|mut steering| steering.remove(session_id))
            .unwrap_or_default()
    }
}

/// Commit lineage cancellation before signalling the live root turn.
///
/// Live cancellation is attempted even when the durable write fails. Returning
/// the original error lets RPC callers report that durability was not proven
/// without allowing the running turn and its children to continue.
pub(crate) fn cancel_session(
    agent: &Arc<dyn GatewayAgent>,
    controls: &TurnControls,
    session_id: &SessionId,
) -> HermesResult<bool> {
    let lineage = agent.stop_session(session_id, "session stop requested");
    let active = controls.cancel(session_id);
    match lineage {
        Ok(children) => Ok(active || children > 0),
        Err(HermesError::NotFound(_)) => Ok(active),
        Err(error) => Err(error),
    }
}

pub(crate) async fn run_blocking_storage<T, F>(
    permits: &Arc<tokio::sync::Semaphore>,
    operation: F,
) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> HermesResult<T> + Send + 'static,
{
    let permit = Arc::clone(permits)
        .acquire_owned()
        .await
        .map_err(|_| HermesError::Storage("storage worker pool closed".to_owned()))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        operation()
    })
    .await
    .map_err(|error| HermesError::Storage(format!("storage task failed: {error}")))?
}

async fn cancel_session_blocking(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    session_id: SessionId,
    permits: &Arc<tokio::sync::Semaphore>,
) -> HermesResult<bool> {
    run_blocking_storage(permits, move || {
        cancel_session(&agent, &controls, &session_id)
    })
    .await
}

pub(crate) struct ActiveTurn {
    controls: Arc<TurnControls>,
    session_id: SessionId,
    generation: u64,
}

impl ActiveTurn {
    pub(crate) const fn generation(&self) -> u64 {
        self.generation
    }
}

impl Drop for ActiveTurn {
    fn drop(&mut self) {
        let mut active = self
            .controls
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if active
            .get(&self.session_id)
            .is_some_and(|slot| slot.generation == self.generation)
        {
            active.remove(&self.session_id);
        }
    }
}

/// Execute a turn with both ingress and execution-layer control interception.
#[cfg(test)]
pub(crate) async fn run_controlled_turn(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(agent, controls, None, session_id, prompt, events, None).await
}

/// Execute a turn with explicit approval-broker forwarding for Layer-2 control commands.
pub(crate) async fn run_controlled_turn_with_broker(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(
        agent,
        controls,
        approval_broker,
        session_id,
        prompt,
        events,
        None,
    )
    .await
}

/// Execute a turn using a pre-registered [`ActiveTurn`] handle so cancellation
/// sent on the caller's loop before task scheduling cannot race `begin`.
pub(crate) async fn run_controlled_turn_prebooked(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: (watch::Receiver<bool>, ActiveTurn),
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(
        agent,
        controls,
        None,
        session_id,
        prompt,
        events,
        Some(prebooked),
    )
    .await
}

pub(crate) async fn run_controlled_turn_prebooked_with_broker(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: (watch::Receiver<bool>, ActiveTurn),
) -> HermesResult<TurnOutput> {
    run_controlled_turn_inner(
        agent,
        controls,
        approval_broker,
        session_id,
        prompt,
        events,
        Some(prebooked),
    )
    .await
}

async fn run_controlled_turn_inner(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: Option<(watch::Receiver<bool>, ActiveTurn)>,
) -> HermesResult<TurnOutput> {
    let guard = TurnTraceGuard::new(session_id.to_string());
    let trace = guard.trace();
    trace.inbound();
    scope_turn_trace(
        trace,
        run_controlled_turn_traced(
            agent,
            controls,
            approval_broker,
            session_id,
            prompt,
            events,
            prebooked,
        ),
    )
    .await
}

fn approvals_transport_required_output() -> TurnOutput {
    TurnOutput {
        content: format!(
            "{APPROVALS_USAGE}\nThis command requires an authorized private-chat transport; no approval state was changed."
        ),
        usage: TokenUsage::default(),
    }
}

async fn run_controlled_turn_traced(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    session_id: SessionId,
    prompt: String,
    events: Option<EventSender>,
    prebooked: Option<(watch::Receiver<bool>, ActiveTurn)>,
) -> HermesResult<TurnOutput> {
    match control_action(&prompt) {
        ControlAction::Stop => {
            if let Err(error) = cancel_session_blocking(
                Arc::clone(&agent),
                Arc::clone(&controls),
                session_id.clone(),
                &CONTROL_DB_SEMAPHORE,
            )
            .await
            {
                tracing::warn!(%error, "session stop could not be made durable");
            }
            return Err(HermesError::Cancelled(
                "turn stopped by control command".to_owned(),
            ));
        }
        ControlAction::Approve(choice) => {
            let settled = approval_broker.as_ref().and_then(|broker| {
                broker.respond_for_session_settled(session_id.as_str(), session_id.as_str(), choice)
            });
            let resolved = settled.is_some() || agent.respond_approval(session_id.as_str(), choice);
            let content = if let Some(effective) = settled {
                format!(
                    "Approval decision recorded: {}.",
                    approval_choice_label(effective)
                )
            } else if resolved {
                "Approval decision recorded.".to_owned()
            } else {
                "No approval prompt is pending.".to_owned()
            };
            return Ok(TurnOutput {
                content,
                usage: TokenUsage::default(),
            });
        }
        ControlAction::ApproveAll(choice) => {
            let settled = approval_broker.as_ref().map_or_else(Vec::new, |broker| {
                broker.respond_all_for_session(session_id.as_str(), choice)
            });
            let resolved =
                !settled.is_empty() || agent.respond_approval(session_id.as_str(), choice);
            let content = if settled.is_empty() {
                if resolved {
                    "Approval decision recorded.".to_owned()
                } else {
                    "No approval prompt is pending.".to_owned()
                }
            } else {
                format!(
                    "Approval decisions recorded ({}): {}.",
                    settled.len(),
                    summarize_approval_choices(&settled)
                )
            };
            return Ok(TurnOutput {
                content,
                usage: TokenUsage::default(),
            });
        }
        ControlAction::Approvals(_) => return Ok(approvals_transport_required_output()),
        ControlAction::Pair(_) | ControlAction::None => {}
    }

    let queued = controls.take_steering(&session_id);
    let prompt = if queued.is_empty() {
        prompt
    } else {
        format!(
            "{prompt}\n\nAdditional user steering:\n{}",
            queued.join("\n")
        )
    };
    let (mut cancel, _active) = match prebooked {
        Some(pair) => pair,
        None => controls.begin(session_id.clone())?,
    };
    if *cancel.borrow() {
        return Err(HermesError::Cancelled(
            "turn cancelled before execution".to_owned(),
        ));
    }
    if let Some(trace) = current_turn_trace() {
        trace.admitted();
    }
    if !agent.streams_events() {
        let _ = emit(
            events.as_ref(),
            &mut cancel,
            AgentEvent::TurnStarted {
                session_id: session_id.clone(),
                turn: 1,
            },
        )
        .await;
    }

    let turn_session_id = session_id.clone();
    let output = match agent
        .execute_turn(&turn_session_id, &prompt, events.clone(), cancel.clone())
        .await
    {
        Ok(output) => output,
        Err(error @ HermesError::Cancelled(_)) => {
            if let Some(events) = events.as_ref() {
                let _ = events.try_send(AgentEvent::Status {
                    level: "warn".to_owned(),
                    message: "Turn cancelled.".to_owned(),
                });
            }
            return Err(error);
        }
        Err(error) => return Err(error),
    };

    if !agent.streams_events() {
        for chunk in stable_chunks(&output.content) {
            if !emit(
                events.as_ref(),
                &mut cancel,
                AgentEvent::TextDelta { delta: chunk },
            )
            .await
            {
                break;
            }
        }
        let _ = emit(
            events.as_ref(),
            &mut cancel,
            AgentEvent::TurnCompleted {
                session_id,
                final_response: output.content.clone(),
                usage: output.usage,
            },
        )
        .await;
    }
    Ok(output)
}

pub(crate) fn stable_chunks(text: &str) -> Vec<String> {
    const MAX_CHUNK_CHARS: usize = 96;
    let mut chunks = Vec::new();
    let mut remaining = text;
    while remaining.chars().count() > MAX_CHUNK_CHARS {
        let boundary = remaining
            .char_indices()
            .nth(MAX_CHUNK_CHARS)
            .map_or(remaining.len(), |(index, _)| index);
        let split = remaining[..boundary]
            .rfind(|character: char| character.is_ascii_whitespace())
            .map_or(boundary, |index| index + 1);
        chunks.push(remaining[..split].to_owned());
        remaining = &remaining[split..];
    }
    if !remaining.is_empty() {
        chunks.push(remaining.to_owned());
    }
    chunks
}

async fn forward_agent_event(
    events: &EventSender,
    event: AgentEvent,
    cancel: &mut watch::Receiver<bool>,
    done: &mut watch::Receiver<bool>,
) -> bool {
    if shutdown_requested(Some(cancel)) {
        return false;
    }
    match events.try_send(event) {
        Ok(()) => true,
        Err(mpsc::error::TrySendError::Closed(_)) => false,
        Err(mpsc::error::TrySendError::Full(event)) => {
            if shutdown_requested(Some(done)) {
                return tokio::select! {
                    () = wait_for_shutdown(cancel) => false,
                    result = tokio::time::timeout(STREAM_SEND_TIMEOUT, events.send(event)) => {
                        matches!(result, Ok(Ok(())))
                    }
                };
            }
            let send = events.send(event);
            tokio::pin!(send);
            tokio::select! {
                () = wait_for_shutdown(cancel) => return false,
                result = &mut send => return result.is_ok(),
                () = wait_for_shutdown(done) => {}
            }
            tokio::select! {
                () = wait_for_shutdown(cancel) => false,
                result = tokio::time::timeout(STREAM_SEND_TIMEOUT, &mut send) => {
                    matches!(result, Ok(Ok(())))
                }
            }
        }
    }
}

async fn emit(
    events: Option<&EventSender>,
    cancel: &mut watch::Receiver<bool>,
    event: AgentEvent,
) -> bool {
    let Some(events) = events else {
        return true;
    };
    if *cancel.borrow() {
        return false;
    }
    tokio::select! {
        result = events.send(event) => result.is_ok(),
        () = wait_for_shutdown(cancel) => false,
    }
}

/// Construct all gateway routes around shared state without an explicit
/// `HERMES_HOME` directory.
///
/// Dashboard mutating endpoints fail closed with `409 Conflict` unless a
/// managed-lock home directory is supplied via [`build_router_with_home`].
pub fn build_router(state: Arc<GatewayState>) -> Router {
    build_router_with_home(state, None)
}

/// Build a router whose scripted prompt-submit turns emit the supplied chunks.
#[doc(hidden)]
pub fn build_router_with_prompt_submit_chunks_for_test(
    state: &Arc<GatewayState>,
    chunks: Vec<String>,
) -> Router {
    let mut runtime = runtime_from_gateway(state, None, None, false);
    if let Some(runtime) = Arc::get_mut(&mut runtime) {
        runtime.agent = Arc::new(PromptSubmitChunkedBackend { chunks });
    }
    router_from_runtime(runtime)
}

/// Construct the gateway routes and mount the opt-in A2A adapter.
///
/// The A2A router is merged after the gateway router is fully constructed so
/// gateway response-header layers cannot replace A2A's own
/// `Cache-Control`, `WWW-Authenticate`, and `X-Content-Type-Options` headers.
/// A2A authentication and request-body limits remain independent of the
/// gateway bearer token; see [`crate::a2a::build_a2a_router`].
pub fn build_router_with_a2a(
    state: Arc<GatewayState>,
    card: crate::a2a::A2AAgentCard,
    auth: crate::a2a::A2AAuthConfig,
    backend: Arc<dyn crate::a2a::A2AExecutionBackend>,
) -> Router {
    merge_a2a_router(build_router(state), card, auth, backend)
}

fn merge_a2a_router(
    router: Router,
    card: crate::a2a::A2AAgentCard,
    auth: crate::a2a::A2AAuthConfig,
    backend: Arc<dyn crate::a2a::A2AExecutionBackend>,
) -> Router {
    router.merge(crate::a2a::build_a2a_router(card, auth, backend))
}

/// Construct all gateway routes around shared state with an optional explicit
/// `HERMES_HOME` root used by the dashboard `.managed` write guard.
#[allow(clippy::needless_pass_by_value)]
pub fn build_router_with_home(state: Arc<GatewayState>, hermes_home: Option<PathBuf>) -> Router {
    router_from_runtime(runtime_from_gateway(&state, hermes_home, None, false))
}

/// Construct all gateway routes around shared state with strict
/// `session.create` parameter validation.
///
/// Strict mode rejects unexpected params, non-object params, invalid or
/// conflicting `session_id`/`sessionId`, and invalid `cols`/`gui`/`source`
/// values with JSON-RPC `-32602` instead of silently regenerating the
/// session or ignoring them. `model` is not part of that strict-only
/// contract: a non-null, non-string, oversized, or control-character `model` is
/// rejected with `-32602` in both modes. The `cols` and `gui` aliases are
/// accepted in both modes: `gui: true` maps the session source to `"gui"`
/// unless an explicit `source` is provided, and an explicit `source` is
/// preserved instead of being forced to `"ws"`.
#[allow(clippy::needless_pass_by_value)]
pub fn build_router_strict_session_create(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
) -> Router {
    router_from_runtime(runtime_from_gateway(&state, hermes_home, None, true))
}

fn runtime_from_gateway(
    state: &Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: Option<watch::Receiver<bool>>,
    strict_session_create: bool,
) -> Arc<RuntimeState> {
    let bearer_token = normalize_secret(state.bearer_token.clone());
    let webhook_secret = normalize_secret(state.webhook_secret.clone());
    let whatsapp_app_secret = normalize_secret(state.whatsapp_app_secret.clone());
    let whatsapp_verify_token = normalize_secret(state.whatsapp_verify_token.clone());
    let msgraph_client_state = normalize_secret(state.msgraph_client_state.clone());
    let redaction_secrets = Arc::new(build_gateway_secret_scope(
        bearer_token.as_ref(),
        webhook_secret.as_ref(),
        whatsapp_app_secret.as_ref(),
        whatsapp_verify_token.as_ref(),
        msgraph_client_state.as_ref(),
    ));
    Arc::new(RuntimeState {
        agent: state.agent.clone(),
        store: state.store.clone(),
        cron: state.cron.clone(),
        _coordinator: Some(state.coordinator.clone()),
        pairing: state.pairing.clone(),
        bearer_token,
        webhook_secret,
        whatsapp_app_secret,
        whatsapp_verify_token,
        msgraph_client_state,
        redaction_secrets,
        approval_broker: state.approval_broker.clone(),
        telegram_health: state.telegram_health.clone(),
        gateway_platforms: Map::new(),
        configured_platforms: None,
        gateway_running: true,
        gateway_state: Some("running".to_owned()),
        web_dist_dir: state.web_dist_dir.clone(),
        hermes_home,
        workspace_root: None,
        config: state.config.clone(),
        controls: Arc::clone(&state.controls),
        turn_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_TURNS_GLOBAL)),
        read_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_READS_GLOBAL)),
        storage_permits: Arc::new(tokio::sync::Semaphore::new(
            MAX_CONCURRENT_STORAGE_OPS_GLOBAL,
        )),
        ws_control_permits: Arc::new(tokio::sync::Semaphore::new(
            MAX_CONCURRENT_WS_CONTROLS_GLOBAL,
        )),
        readyz_probes: Arc::new(tokio::sync::Semaphore::new(READYZ_MAX_CONCURRENT_PROBES)),
        ws_conn_permits: Arc::new(tokio::sync::Semaphore::new(MAX_WS_CONNECTIONS_TOTAL)),
        ws_preauth_permits: Arc::new(tokio::sync::Semaphore::new(MAX_WS_CONNECTIONS_PREAUTH)),
        shutdown,
        ws_auth_timeout: WS_AUTH_TIMEOUT,
        max_concurrent_turns_per_conn: MAX_CONCURRENT_TURNS_PER_CONN,
        max_concurrent_ws_controls_per_conn: MAX_CONCURRENT_WS_CONTROLS_PER_CONN,
        ws_outgoing_capacity: WS_OUTGOING_CHANNEL_CAPACITY,
        sse_output_capacity: SSE_OUTPUT_CHANNEL_CAPACITY,
        stream_send_timeout: STREAM_SEND_TIMEOUT,
        strict_session_create,
        active_ws_session_owners: Arc::new(Mutex::new(HashMap::new())),
        #[cfg(test)]
        ws_read_hook: None,
    })
}

#[cfg(test)]
pub(crate) fn runtime_controls_for_gateway(state: &Arc<GatewayState>) -> Arc<TurnControls> {
    Arc::clone(&runtime_from_gateway(state, None, None, false).controls)
}

struct GatewayA2ABackend {
    runtime: Arc<RuntimeState>,
}

impl GatewayA2ABackend {
    fn new(runtime: Arc<RuntimeState>) -> Self {
        Self { runtime }
    }
}

fn sanitize_a2a_backend_error(error: HermesError) -> HermesError {
    let sanitized = sanitize_hermes_error_message(&error);
    match error {
        HermesError::Storage(_) => HermesError::Storage(sanitized),
        HermesError::Config(_) => HermesError::Config(sanitized),
        HermesError::Io(io) => HermesError::Io(std::io::Error::new(io.kind(), sanitized)),
        HermesError::Serialization(_) => HermesError::Serialization(sanitized),
        other => other,
    }
}

#[async_trait]
impl crate::a2a::A2AExecutionBackend for GatewayA2ABackend {
    async fn execute_task(&self, task_id: &str, prompt: &str) -> HermesResult<String> {
        let _turn_permit = Arc::clone(&self.runtime.turn_permits)
            .try_acquire_owned()
            .map_err(|_| HermesError::Conflict("too many concurrent turns".to_owned()))?;
        let session_id = a2a_session_id(task_id);
        let model = self.runtime.agent.current_model();
        ensure_session_for_agent(&self.runtime, &session_id, "a2a", &model)
            .await
            .map_err(sanitize_a2a_backend_error)?;
        let (cancel, _active) = self
            .runtime
            .controls
            .begin(session_id.clone())
            .map_err(sanitize_a2a_backend_error)?;
        let output = self
            .runtime
            .agent
            .execute_turn(&session_id, prompt, None, cancel)
            .await
            .map_err(sanitize_a2a_backend_error)?;
        Ok(output.content)
    }
}

fn a2a_session_id(task_id: &str) -> SessionId {
    let digest = Sha256::digest(task_id.as_bytes());
    SessionId(format!("a2a-{}", &hex::encode(digest)[..32]))
}

fn router_from_runtime_with_a2a(
    runtime: Arc<RuntimeState>,
    a2a: crate::a2a::A2ARuntimeConfig,
) -> Router {
    let backend: Arc<dyn crate::a2a::A2AExecutionBackend> =
        Arc::new(GatewayA2ABackend::new(Arc::clone(&runtime)));
    merge_a2a_router(router_from_runtime(runtime), a2a.card, a2a.auth, backend)
}

fn router_from_runtime(state: Arc<RuntimeState>) -> Router {
    let web_dist_dir = state.web_dist_dir.clone();
    let v1_routes = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            v1_request_guard,
        ));
    let mut router = Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .merge(v1_routes)
        .merge(crate::responses_api::routes(Arc::clone(&state)))
        .merge(crate::dashboard_api::routes(Arc::clone(&state)))
        .route("/ws", get(websocket_upgrade))
        .route("/api/ws", get(websocket_upgrade))
        .route(
            "/webhooks/whatsapp",
            get(whatsapp_webhook_verify).post(whatsapp_webhook_post),
        )
        .route("/webhooks/msgraph", post(msgraph_webhook))
        .route("/webhooks/{platform}", post(webhook))
        .with_state(state);

    if let Some(dir) = web_dist_dir {
        let index_file = dir.join("index.html");
        if index_file.is_file() {
            let spa_service = ServeDir::new(dir).fallback(ServeFile::new(index_file));
            let dashboard = Router::new().fallback_service(spa_service).layer(
                SetResponseHeaderLayer::overriding(
                    HeaderName::from_static("content-security-policy"),
                    HeaderValue::from_static(DASHBOARD_CSP),
                ),
            );
            router = router.fallback_service(dashboard);
        }
    }

    router
        .layer(SetResponseHeaderLayer::overriding(
            HeaderName::from_static("x-content-type-options"),
            HeaderValue::from_static("nosniff"),
        ))
        .layer(SetResponseHeaderLayer::overriding(
            HeaderName::from_static("x-frame-options"),
            HeaderValue::from_static("DENY"),
        ))
        .layer(SetResponseHeaderLayer::overriding(
            HeaderName::from_static("referrer-policy"),
            HeaderValue::from_static("no-referrer"),
        ))
}

async fn healthz() -> impl IntoResponse {
    axum::Json(json!({
        "status": "ok",
        "protocol": PROTOCOL_VERSION,
        "version": crate::CRATE_VERSION
    }))
}

/// Maximum time `/readyz` waits for the blocking SQLite readiness query.
const READYZ_DB_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum number of concurrent `/readyz` blocking SQLite probes permitted so
/// an unauthenticated probe flood during a DB stall cannot exhaust Tokio's
/// shared blocking thread pool.
const READYZ_MAX_CONCURRENT_PROBES: usize = 2;

async fn probe_ready_blocking<F>(
    permits: &Arc<tokio::sync::Semaphore>,
    timeout: Duration,
    check: F,
) -> bool
where
    F: FnOnce() -> HermesResult<()> + Send + 'static,
{
    let Ok(permit) = Arc::clone(permits).try_acquire_owned() else {
        tracing::warn!("gateway readiness probe saturated");
        return false;
    };
    let mut task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        check()
    });
    match tokio::time::timeout(timeout, &mut task).await {
        Ok(Ok(Ok(()))) => true,
        Ok(Ok(Err(error))) => {
            tracing::warn!(%error, "gateway readiness probe failed");
            false
        }
        Ok(Err(error)) => {
            tracing::warn!(%error, "gateway readiness probe task failed");
            false
        }
        Err(_) => {
            task.abort();
            tracing::warn!(
                timeout_ms = timeout.as_millis(),
                "gateway readiness probe timed out"
            );
            false
        }
    }
}

async fn readyz(State(state): State<Arc<RuntimeState>>) -> Response {
    let store = Arc::clone(&state.store);
    let sqlite_ok = probe_ready_blocking(&state.readyz_probes, READYZ_DB_TIMEOUT, move || {
        store.check_ready()
    })
    .await;
    let Some(health) = state.telegram_health.as_ref() else {
        return if sqlite_ok {
            (
                StatusCode::OK,
                axum::Json(json!({
                    "status": "ok",
                    "sqlite": "ready"
                })),
            )
                .into_response()
        } else {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                axum::Json(json!({
                    "status": "unavailable",
                    "sqlite": "unavailable"
                })),
            )
                .into_response()
        };
    };
    let tg = health.status();
    let ready = sqlite_ok && tg.is_ready();
    (
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        axum::Json(json!({
            "status": if ready { "ok" } else { "unavailable" },
            "sqlite": if sqlite_ok { "ready" } else { "unavailable" },
            "telegram": tg.as_str()
        })),
    )
        .into_response()
}

/// Check bearer credentials with constant-time equality.
pub fn bearer_authorized(headers: &HeaderMap, expected: Option<&Zeroizing<String>>) -> bool {
    let Some(expected) = expected else {
        return true;
    };
    let Some(header) = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let mut fields = header.split_whitespace();
    let (Some(scheme), Some(token), None) = (fields.next(), fields.next(), fields.next()) else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer")
        && Redactor::constant_time_eq(token.as_bytes(), expected.as_bytes())
}

pub(crate) fn require_auth(state: &RuntimeState, headers: &HeaderMap) -> Result<(), Response> {
    if bearer_authorized(headers, state.bearer_token.as_ref()) {
        Ok(())
    } else {
        Err(error_response(StatusCode::UNAUTHORIZED, "Unauthorized"))
    }
}

pub(crate) fn has_json_content_type(headers: &HeaderMap) -> bool {
    let mut values = headers.get_all(CONTENT_TYPE).iter();
    let (Some(value), None) = (values.next(), values.next()) else {
        return false;
    };
    let Ok(raw) = value.to_str() else {
        return false;
    };
    let mut parts = raw.split(';');
    let Some(essence) = parts.next() else {
        return false;
    };
    if !essence.trim().eq_ignore_ascii_case("application/json") {
        return false;
    }
    parts.all(|param| {
        let param = param.trim();
        if param.is_empty() {
            return true;
        }
        match param.split_once('=') {
            Some((name, value)) if name.trim().eq_ignore_ascii_case("charset") => {
                value.trim().trim_matches('"').eq_ignore_ascii_case("utf-8")
            }
            _ => true,
        }
    })
}

pub(crate) async fn v1_request_guard(
    State(state): State<Arc<RuntimeState>>,
    request: Request,
    next: Next,
) -> Response {
    if let Err(response) = require_auth(&state, request.headers()) {
        return response;
    }
    if !request_origin_allowed(request.headers(), &state) {
        return error_response(StatusCode::FORBIDDEN, "Forbidden origin");
    }
    if request.method() == Method::POST && !has_json_content_type(request.headers()) {
        return error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    next.run(request).await
}

async fn models(State(state): State<Arc<RuntimeState>>) -> Response {
    let model = Redactor::redact_text(&state.agent.current_model(), state.secrets());
    (
        StatusCode::OK,
        axum::Json(json!({
            "object": "list",
            "data": [{
                "id": model,
                "object": "model",
                "created": 0,
                "owned_by": "hermes"
            }]
        })),
    )
        .into_response()
}

async fn chat_completions(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    payload: Bytes,
) -> Response {
    if shutdown_requested(state.shutdown.as_ref()) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "Gateway is shutting down");
    }
    if !state.config.enable_openai_api {
        return error_response(StatusCode::NOT_FOUND, "OpenAI API is disabled");
    }
    let Ok(request) = serde_json::from_slice::<Value>(&payload) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON request body",
            state.secrets(),
        );
    };
    let validating: Result<crate::protocol::OpenAiChatRequest, _> =
        serde_json::from_value(request.clone());
    if validating.is_err() {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid chat completion request",
            state.secrets(),
        );
    }
    let raw_model = request.get("model").and_then(Value::as_str);
    if let Some(model) = raw_model
        && let Err(message) = validate_model_name(model)
    {
        return error_response_with_secrets(StatusCode::BAD_REQUEST, message, state.secrets());
    }
    let model = raw_model
        .filter(|model| !model.trim().is_empty())
        .unwrap_or("hermes")
        .to_owned();
    let prompt = match openai_prompt(&request) {
        Ok(prompt) => prompt,
        Err(message) => {
            return error_response_with_secrets(StatusCode::BAD_REQUEST, message, state.secrets());
        }
    };
    let immediate_control = matches!(
        control_action(&prompt),
        ControlAction::Stop
            | ControlAction::Approve(_)
            | ControlAction::ApproveAll(_)
            | ControlAction::Approvals(_)
    );
    let turn_permit = if immediate_control {
        None
    } else {
        match Arc::clone(&state.turn_permits).try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                return error_response_with_secrets(
                    StatusCode::TOO_MANY_REQUESTS,
                    "Too many concurrent turns",
                    state.secrets(),
                );
            }
        }
    };
    let session_id = headers
        .get("x-hermes-session-id")
        .and_then(|value| value.to_str().ok())
        .filter(|value| valid_session_id(value))
        .map_or_else(SessionId::generate, |value| SessionId(value.to_owned()));
    if !immediate_control
        && let Err(error) = ensure_session_for_agent(&state, &session_id, "openai", &model).await
    {
        return hermes_error(&error, state.secrets());
    }
    let response_id = format!("chatcmpl-{}", Uuid::new_v4());
    if request.get("stream").and_then(Value::as_bool) == Some(true) {
        stream_chat(state, session_id, prompt, &model, &response_id, turn_permit)
    } else {
        let _turn_permit = turn_permit;
        match run_controlled_turn_with_broker(
            state.agent.clone(),
            state.controls.clone(),
            state.approval_broker.clone(),
            session_id,
            prompt,
            None,
        )
        .await
        {
            Ok(output) => {
                let value = openai_response_value(&response_id, &model, &output);
                match serde_json::from_value::<OpenAiChatResponse>(value) {
                    Ok(response) => (StatusCode::OK, axum::Json(response)).into_response(),
                    Err(_) => error_response_with_secrets(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Internal serialization error",
                        state.secrets(),
                    ),
                }
            }
            Err(error) => hermes_error(&error, state.secrets()),
        }
    }
}

/// Build a prompt containing prior conversation context and a clear final user
/// request, or return a validation message for an empty transcript.
pub(crate) fn openai_prompt(request: &Value) -> Result<String, String> {
    let messages = request
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "messages must be an array".to_owned())?;
    let contents: Vec<(&str, String)> = messages
        .iter()
        .filter_map(|message| {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            let content = message_content(message.get("content"));
            (!content.is_empty()).then_some((role, content))
        })
        .collect();
    let final_index = contents
        .iter()
        .rposition(|(role, _)| *role == "user")
        .or_else(|| contents.len().checked_sub(1))
        .ok_or_else(|| "at least one message with textual content is required".to_owned())?;
    let (_, final_request) = &contents[final_index];
    let context = contents[..final_index]
        .iter()
        .map(|(role, content)| format!("{role}: {content}"))
        .collect::<Vec<_>>()
        .join("\n");
    if context.is_empty() {
        Ok(final_request.clone())
    } else {
        Ok(format!(
            "Conversation context:\n{context}\n\nCurrent user request:\n{final_request}"
        ))
    }
}

fn message_content(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn stream_chat(
    state: Arc<RuntimeState>,
    session_id: SessionId,
    prompt: String,
    model: &str,
    response_id: &str,
    turn_permit: Option<tokio::sync::OwnedSemaphorePermit>,
) -> Response {
    let immediate_control = matches!(
        control_action(&prompt),
        ControlAction::Stop
            | ControlAction::Approve(_)
            | ControlAction::ApproveAll(_)
            | ControlAction::Approvals(_)
    );
    let prebooked = if immediate_control {
        None
    } else {
        match state.controls.begin(session_id.clone()) {
            Ok(prebooked) => Some(prebooked),
            Err(error) => return hermes_error(&error, state.secrets()),
        }
    };
    let generation = prebooked.as_ref().map(|(_, active)| active.generation);
    let (events_tx, events_rx) = mpsc::channel::<AgentEvent>(TURN_EVENT_CHANNEL_CAPACITY);
    let (result_tx, result_rx) = oneshot::channel::<HermesResult<TurnOutput>>();
    let turn_completed = Arc::new(AtomicBool::new(false));
    let controls = Arc::clone(&state.controls);
    let redaction_secrets = Arc::clone(&state.redaction_secrets);
    let shutdown = state.shutdown.clone();
    let sse_capacity = state.sse_output_capacity;
    let send_timeout = state.stream_send_timeout;
    let turn_task = {
        let turn_session_id = session_id.clone();
        let turn_completed = Arc::clone(&turn_completed);
        tokio::spawn(async move {
            let _turn_permit = turn_permit;
            let result = if let Some(prebooked) = prebooked {
                run_controlled_turn_prebooked_with_broker(
                    state.agent.clone(),
                    state.controls.clone(),
                    state.approval_broker.clone(),
                    turn_session_id,
                    prompt,
                    Some(events_tx),
                    prebooked,
                )
                .await
            } else {
                run_controlled_turn_with_broker(
                    state.agent.clone(),
                    state.controls.clone(),
                    state.approval_broker.clone(),
                    turn_session_id,
                    prompt,
                    Some(events_tx),
                )
                .await
            };
            turn_completed.store(true, Ordering::Release);
            let _ = result_tx.send(result);
        })
    };
    let (done_tx, done_rx) = mpsc::channel::<String>(sse_capacity);
    let cancel_target =
        generation.map(|gen_id| (Arc::clone(&controls), session_id.clone(), gen_id));
    let forward_task = tokio::spawn(forward_openai_events(
        events_rx,
        result_rx,
        done_tx,
        response_id.to_owned(),
        model.to_owned(),
        shutdown,
        send_timeout,
        cancel_target,
        redaction_secrets,
    ));
    let guard = SseStreamGuard {
        controls,
        session_id,
        generation,
        turn: turn_task.abort_handle(),
        forward: forward_task.abort_handle(),
        turn_completed,
        completed: false,
    };
    let initial = Some(openai_chunk(
        response_id,
        model,
        Some("assistant"),
        None,
        None,
    ));
    let body = stream::unfold(
        (initial, done_rx, false, guard),
        |(initial, mut receiver, finished, mut guard)| async move {
            if finished {
                return None;
            }
            if let Some(initial) = initial {
                return Some((
                    Ok::<Event, Infallible>(sse(initial)),
                    (None, receiver, false, guard),
                ));
            }
            receiver.recv().await.map(|data| {
                let finished = data == "[DONE]";
                guard.completed = finished;
                (
                    Ok::<Event, Infallible>(sse(data)),
                    (None, receiver, finished, guard),
                )
            })
        },
    );
    Sse::new(body).into_response()
}

struct SseStreamGuard {
    controls: Arc<TurnControls>,
    session_id: SessionId,
    generation: Option<u64>,
    turn: tokio::task::AbortHandle,
    forward: tokio::task::AbortHandle,
    turn_completed: Arc<AtomicBool>,
    completed: bool,
}

impl Drop for SseStreamGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        if !self.turn_completed.load(Ordering::Acquire) {
            if let Some(generation) = self.generation {
                let _ = self
                    .controls
                    .cancel_generation(&self.session_id, generation);
            }
            self.turn.abort();
        }
        self.forward.abort();
    }
}

async fn send_bounded<T>(
    sender: &mpsc::Sender<T>,
    item: T,
    shutdown: &mut Option<watch::Receiver<bool>>,
    send_timeout: Duration,
) -> bool {
    if shutdown_requested(shutdown.as_ref()) {
        return false;
    }
    tokio::select! {
        () = wait_for_optional_shutdown(shutdown), if shutdown.is_some() => false,
        result = tokio::time::timeout(send_timeout, sender.send(item)) => {
            matches!(result, Ok(Ok(())))
        }
    }
}

type TurnCancelTarget = (Arc<TurnControls>, SessionId, u64);

fn cancel_turn_target(target: Option<&TurnCancelTarget>) {
    if let Some((controls, session_id, generation)) = target {
        let _ = controls.cancel_generation(session_id, *generation);
    }
}

#[allow(clippy::too_many_arguments)]
async fn forward_openai_events(
    mut events: mpsc::Receiver<AgentEvent>,
    result: oneshot::Receiver<HermesResult<TurnOutput>>,
    output: mpsc::Sender<String>,
    id: String,
    model: String,
    mut shutdown: Option<watch::Receiver<bool>>,
    send_timeout: Duration,
    cancel_target: Option<TurnCancelTarget>,
    redaction_secrets: Arc<SecretScope>,
) {
    let mut reply_id = id;
    let mut reply_stream = crate::stream::ReplySegmentTracker::default();
    while let Some(event) = tokio::select! {
        () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => None,
        event = events.recv() => event,
    } {
        match event {
            AgentEvent::TextDelta { delta } => {
                let _ = reply_stream.record_delta(&delta);
                let chunk = openai_chunk(&reply_id, &model, None, Some(&delta), None);
                if !send_bounded(&output, chunk, &mut shutdown, send_timeout).await {
                    cancel_turn_target(cancel_target.as_ref());
                    return;
                }
            }
            AgentEvent::ReplySegmentSealed { next_segment, .. } => {
                if let Some(sealed) = reply_stream.seal_before_follow_up(next_segment) {
                    let stop_chunk = openai_chunk(&reply_id, &model, None, None, Some("stop"));
                    if !send_bounded(&output, stop_chunk, &mut shutdown, send_timeout).await {
                        cancel_turn_target(cancel_target.as_ref());
                        return;
                    }
                    reply_id = format!("{reply_id}-reply-{}", sealed.next_segment);
                    let start_chunk =
                        openai_chunk(&reply_id, &model, Some("assistant"), None, None);
                    if !send_bounded(&output, start_chunk, &mut shutdown, send_timeout).await {
                        cancel_turn_target(cancel_target.as_ref());
                        return;
                    }
                }
            }
            _ => {}
        }
    }
    if shutdown_requested(shutdown.as_ref()) {
        cancel_turn_target(cancel_target.as_ref());
        return;
    }
    let terminal = match tokio::select! {
        () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => None,
        outcome = result => outcome.ok(),
    } {
        Some(Ok(_)) => openai_chunk(&reply_id, &model, None, None, Some("stop")),
        Some(Err(error)) => {
            let message = Redactor::redact_text(
                &sanitize_hermes_error_message(&error),
                Some(redaction_secrets.as_ref()),
            );
            json!({ "error": { "message": message, "type": "agent_error" } }).to_string()
        }
        None if shutdown_requested(shutdown.as_ref()) => {
            cancel_turn_target(cancel_target.as_ref());
            return;
        }
        None => json!({ "error": { "message": "agent turn ended without a result", "type": "agent_error" } }).to_string(),
    };
    if send_bounded(&output, terminal, &mut shutdown, send_timeout).await {
        let _ = send_bounded(&output, "[DONE]".to_owned(), &mut shutdown, send_timeout).await;
    } else {
        cancel_turn_target(cancel_target.as_ref());
    }
}

fn sse(data: String) -> Event {
    Event::default().data(data)
}

fn openai_chunk(
    id: &str,
    model: &str,
    role: Option<&str>,
    content: Option<&str>,
    finish: Option<&str>,
) -> String {
    let mut delta = json!({});
    if let Some(role) = role {
        delta["role"] = json!(role);
    }
    if let Some(content) = content {
        delta["content"] = json!(content);
    }
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": OffsetDateTime::now_utc().unix_timestamp(),
        "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
    })
    .to_string()
}

fn openai_response_value(id: &str, model: &str, output: &TurnOutput) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": OffsetDateTime::now_utc().unix_timestamp(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": output.content },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": output.usage.input_tokens,
            "completion_tokens": output.usage.output_tokens,
            "total_tokens": output.usage.total()
        }
    })
}

fn is_loopback_host(host: &str) -> bool {
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);
    host.eq_ignore_ascii_case("localhost")
        || unbracketed
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

pub(crate) fn request_origin_allowed(headers: &HeaderMap, state: &RuntimeState) -> bool {
    let mut origins = headers.get_all(axum::http::header::ORIGIN).iter();
    let Some(origin) = origins.next() else {
        return true;
    };
    if origins.next().is_some() {
        return false;
    }
    let mut hosts = headers.get_all(axum::http::header::HOST).iter();
    let (Some(host), None) = (hosts.next(), hosts.next()) else {
        return false;
    };
    let (Ok(origin_str), Ok(host_str)) = (origin.to_str(), host.to_str()) else {
        return false;
    };
    let Some((scheme, rest)) = origin_str.split_once("://") else {
        return false;
    };
    let Some(default_port) = (match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }) else {
        return false;
    };
    if rest.is_empty() || rest.contains(['/', '?', '#', '@']) || host_str.contains('@') {
        return false;
    }
    let (Ok(authority), Ok(host)) = (
        rest.parse::<axum::http::uri::Authority>(),
        host_str.parse::<axum::http::uri::Authority>(),
    ) else {
        return false;
    };
    if !authority.host().eq_ignore_ascii_case(host.host())
        || authority.port_u16().unwrap_or(default_port) != host.port_u16().unwrap_or(default_port)
    {
        return false;
    }
    if state.bearer_token.is_none() {
        if is_loopback_host(&state.config.bind) {
            return is_loopback_host(authority.host());
        }
        if is_loopback_host(authority.host()) {
            return true;
        }
        return state
            .config
            .bind
            .parse::<IpAddr>()
            .ok()
            .filter(|ip| !ip.is_unspecified())
            .is_some_and(|bound_ip| {
                let unbracketed = authority
                    .host()
                    .strip_prefix('[')
                    .and_then(|inner| inner.strip_suffix(']'))
                    .unwrap_or_else(|| authority.host());
                unbracketed.parse::<IpAddr>().ok() == Some(bound_ip)
            });
    }
    true
}

fn is_valid_json_rpc_id(id: &Value) -> bool {
    match id {
        Value::Null => true,
        Value::Number(number) => {
            number.is_i64() || number.is_u64() || number.as_f64().is_some_and(f64::is_finite)
        }
        Value::String(text) => text.len() <= MAX_JSON_RPC_ID_BYTES,
        Value::Bool(_) | Value::Array(_) | Value::Object(_) => false,
    }
}

async fn websocket_upgrade(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    if shutdown_requested(state.shutdown.as_ref()) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "Gateway is shutting down");
    }
    if !request_origin_allowed(&headers, &state) {
        return error_response(StatusCode::FORBIDDEN, "Forbidden WebSocket origin");
    }
    let authenticated = if let Some(expected) = state.bearer_token.as_ref() {
        if headers.contains_key(AUTHORIZATION) {
            if bearer_authorized(&headers, Some(expected)) {
                true
            } else {
                return error_response(StatusCode::UNAUTHORIZED, "Unauthorized");
            }
        } else {
            // Browser WebSocket clients cannot attach custom Authorization headers;
            // allow upgrade into an unauthenticated state gated by a first-frame `auth` RPC.
            false
        }
    } else {
        true
    };
    let Ok(conn_permit) = Arc::clone(&state.ws_conn_permits).try_acquire_owned() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Too many WebSocket connections",
        );
    };
    let preauth_permit = if authenticated {
        None
    } else {
        match Arc::clone(&state.ws_preauth_permits).try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                return error_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Too many unauthenticated WebSocket connections",
                );
            }
        }
    };
    upgrade
        .max_message_size(WS_MAX_MESSAGE_BYTES)
        .max_frame_size(WS_MAX_FRAME_BYTES)
        .on_upgrade(move |socket| {
            serve_websocket(state, socket, authenticated, conn_permit, preauth_permit)
        })
        .into_response()
}

fn verify_ws_auth_token(params: &Value, state: &RuntimeState) -> bool {
    let Some(expected) = state.bearer_token.as_ref() else {
        return true;
    };
    params
        .get("token")
        .and_then(Value::as_str)
        .is_some_and(|provided| {
            Redactor::constant_time_eq(provided.as_bytes(), expected.as_bytes())
        })
}

fn handle_ws_auth_frame(value: &Value, state: &RuntimeState) -> (bool, Value) {
    let response_id = value.get("id").cloned().unwrap_or(Value::Null);
    if value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return (
            false,
            ws_rpc_error(response_id, -32001, "Unauthorized", None, state.secrets()),
        );
    }
    if value.get("method").and_then(Value::as_str) != Some("auth") {
        return (
            false,
            ws_rpc_error(response_id, -32001, "Unauthorized", None, state.secrets()),
        );
    }
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));
    if verify_ws_auth_token(&params, state) {
        (
            true,
            ws_rpc_result(response_id, json!({ "authenticated": true })),
        )
    } else {
        (
            false,
            ws_rpc_error(response_id, -32001, "Unauthorized", None, state.secrets()),
        )
    }
}

#[allow(clippy::too_many_lines)]
async fn serve_websocket(
    state: Arc<RuntimeState>,
    socket: WebSocket,
    mut authenticated: bool,
    _conn_permit: tokio::sync::OwnedSemaphorePermit,
    mut preauth_permit: Option<tokio::sync::OwnedSemaphorePermit>,
) {
    let mut connection = WsConnectionState::new(&state);
    let (mut writer, mut reader) = socket.split();
    let (outgoing_tx, mut outgoing_rx) = mpsc::channel::<WsMessage>(state.ws_outgoing_capacity);
    let (writer_closed_tx, mut writer_closed_rx) = oneshot::channel::<()>();
    let mut writer_shutdown = state.shutdown.clone();
    let writer_send_timeout = state.stream_send_timeout;
    let mut writer_task = tokio::spawn(async move {
        loop {
            if shutdown_requested(writer_shutdown.as_ref()) {
                break;
            }
            let next = tokio::select! {
                () = wait_for_optional_shutdown(&mut writer_shutdown), if writer_shutdown.is_some() => None,
                message = outgoing_rx.recv() => message,
            };
            let Some(message) = next else {
                break;
            };
            let sent = tokio::select! {
                () = wait_for_optional_shutdown(&mut writer_shutdown), if writer_shutdown.is_some() => false,
                result = tokio::time::timeout(writer_send_timeout, writer.send(message)) => {
                    matches!(result, Ok(Ok(())))
                }
            };
            if !sent {
                break;
            }
        }
        drop(outgoing_rx);
        let _ = writer_closed_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(2), writer.close()).await;
    });

    let mut tasks = JoinSet::new();
    let mut shutdown = state.shutdown.clone();
    let conn_turn_permits = Arc::new(tokio::sync::Semaphore::new(
        state.max_concurrent_turns_per_conn,
    ));
    let conn_control_permits = Arc::new(tokio::sync::Semaphore::new(
        state.max_concurrent_ws_controls_per_conn,
    ));
    let read_admission = Arc::new(tokio::sync::Semaphore::new(
        WS_CONCURRENT_READ_LIMIT.saturating_add(WS_WAITING_READ_LIMIT),
    ));
    let read_running = Arc::new(tokio::sync::Semaphore::new(WS_CONCURRENT_READ_LIMIT));
    let auth_deadline = tokio::time::Instant::now() + state.ws_auth_timeout;
    loop {
        if shutdown_requested(shutdown.as_ref()) {
            break;
        }
        tokio::select! {
            () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => {
                break;
            }
            _ = &mut writer_closed_rx => {
                break;
            }
            () = tokio::time::sleep_until(auth_deadline), if !authenticated => {
                let response = ws_rpc_error(
                    Value::Null,
                    -32001,
                    "Unauthorized: authentication timeout",
                    None,
                    state.secrets(),
                );
                let _ = outgoing_tx.try_send(ws_text(&response));
                break;
            }
            incoming = reader.next() => {
                match incoming {
                    Some(Ok(WsMessage::Text(text))) => {
                        if !authenticated && text.len() > WS_PREAUTH_MAX_FRAME_BYTES {
                            let response = ws_rpc_error(
                                Value::Null,
                                -32600,
                                "Invalid Request: pre-auth frame exceeds size limit",
                                None,
                                state.secrets(),
                            );
                            let _ = outgoing_tx.try_send(ws_text(&response));
                            break;
                        }
                        let Ok(value) = serde_json::from_str::<Value>(text.as_str()) else {
                            let response = ws_rpc_error(
                                Value::Null,
                                -32700,
                                "Parse error",
                                None,
                                state.secrets(),
                            );
                            if outgoing_tx.try_send(ws_text(&response)).is_err() || !authenticated {
                                break;
                            }
                            continue;
                        };
                        if value.get("id").is_some_and(|id| !is_valid_json_rpc_id(id)) {
                            let response = ws_rpc_error(
                                Value::Null,
                                -32600,
                                "Invalid Request: id must be null, a finite number, or a string of at most 256 bytes",
                                None,
                                state.secrets(),
                            );
                            if outgoing_tx.try_send(ws_text(&response)).is_err() || !authenticated {
                                break;
                            }
                            continue;
                        }
                        if !authenticated {
                            let (ok, response) = handle_ws_auth_frame(&value, &state);
                            if outgoing_tx.try_send(ws_text(&response)).is_err() || !ok {
                                break;
                            }
                            authenticated = true;
                            drop(preauth_permit.take());
                            continue;
                        }
                        // Live dispatch executes turns immediately rather than
                        // queueing them for a successor owner, so `prompt.submit`
                        // is refused during a drain even though upstream's
                        // restart-wait allowlist keeps it open.
                        if let Some(method) = value.get("method").and_then(Value::as_str)
                            && value.get("jsonrpc").and_then(Value::as_str) == Some("2.0")
                            && crate::drain_control::ws_method_refused_in_live_drain(
                                state.drain_requested(),
                                method,
                                false,
                            )
                        {
                            let response_id = match value.get("id") {
                                Some(id) => id.clone(),
                                None => Value::Null,
                            };
                            let response = ws_rpc_error(
                                response_id,
                                4001,
                                "runtime_draining",
                                Some(json!({ "reason": "runtime_draining" })),
                                state.secrets(),
                            );
                            if outgoing_tx.try_send(ws_text(&response)).is_err() {
                                break;
                            }
                            continue;
                        }
                        if dispatch_ws_read(
                            &value,
                            &state,
                            &outgoing_tx,
                            &read_admission,
                            &read_running,
                            &mut tasks,
                            connection.conn_id,
                        ) {
                            continue;
                        }
                        if let Some(response) = handle_ws_request(
                            &value,
                            &state,
                            &outgoing_tx,
                            &conn_turn_permits,
                            &conn_control_permits,
                            &mut tasks,
                            &mut connection,
                        )
                        .await
                            && outgoing_tx.try_send(ws_text(&response)).is_err()
                        {
                            break;
                        }
                    }
                    Some(Ok(WsMessage::Ping(payload))) => {
                        if outgoing_tx.try_send(WsMessage::Pong(payload)).is_err() {
                            break;
                        }
                    }
                    Some(Ok(WsMessage::Close(_)) | Err(_)) | None => break,
                    Some(Ok(_)) => {
                        let response = if authenticated {
                            ws_rpc_error(
                                Value::Null,
                                -32600,
                                "Binary frames are not JSON-RPC",
                                None,
                                state.secrets(),
                            )
                        } else {
                            ws_rpc_error(Value::Null, -32001, "Unauthorized", None, state.secrets())
                        };
                        if outgoing_tx.try_send(ws_text(&response)).is_err() || !authenticated {
                            break;
                        }
                    }
                }
            }
            completed = tasks.join_next(), if !tasks.is_empty() => {
                if let Some(Err(error)) = completed
                    && !error.is_cancelled()
                {
                    tracing::warn!(%error, "WebSocket request task failed");
                }
            }
        }
    }
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
    drop(outgoing_tx);
    let _ = tokio::time::timeout(Duration::from_secs(3), &mut writer_task).await;
    writer_task.abort();
}

fn is_concurrent_ws_read(value: &Value) -> bool {
    if value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return false;
    }
    value
        .get("method")
        .and_then(Value::as_str)
        .is_some_and(|method| {
            matches!(
                method,
                "health"
                    | "session.list"
                    | "session.history"
                    | "session.status"
                    | "session.most_recent"
                    | "session.active_list"
                    | "approval.pending"
                    | "cron.list"
            ) || crate::ws_rpc::is_ws_rpc_read_method(method)
        })
}

fn dispatch_ws_read(
    value: &Value,
    state: &Arc<RuntimeState>,
    outgoing: &SharedSender,
    admission: &Arc<tokio::sync::Semaphore>,
    running: &Arc<tokio::sync::Semaphore>,
    tasks: &mut JoinSet<()>,
    conn_id: u64,
) -> bool {
    if !is_concurrent_ws_read(value) {
        return false;
    }
    let Ok(admission_permit) = Arc::clone(admission).try_acquire_owned() else {
        if let Some(id) = value.get("id").cloned() {
            let response = ws_rpc_error(
                id,
                -32029,
                "Too many concurrent read requests",
                None,
                state.secrets(),
            );
            let _ = outgoing.try_send(ws_text(&response));
        }
        return true;
    };
    let asynchronous = value
        .get("method")
        .and_then(Value::as_str)
        .is_some_and(crate::ws_rpc::is_async_ws_rpc_read_method);
    let value = value.clone();
    let state = Arc::clone(state);
    let outgoing = outgoing.clone();
    let running = Arc::clone(running);
    tasks.spawn(async move {
        let _admission_permit = admission_permit;
        let Ok(running_permit) = running.acquire_owned().await else {
            return;
        };
        let Ok(global_read_permit) = Arc::clone(&state.read_permits).acquire_owned().await else {
            return;
        };
        let mut shutdown = state.shutdown.clone();
        let send_timeout = state.stream_send_timeout;
        if asynchronous {
            let _running_permit = running_permit;
            let _global_read_permit = global_read_permit;
            if let Some(response) =
                crate::ws_rpc::handle_ws_rpc_read_async(&value, &state, conn_id).await
            {
                let _ =
                    send_bounded(&outgoing, ws_text(&response), &mut shutdown, send_timeout).await;
            }
            return;
        }
        match tokio::task::spawn_blocking(move || {
            let _running_permit = running_permit;
            let _global_read_permit = global_read_permit;
            handle_ws_read_request(&value, &state, conn_id)
        })
        .await
        {
            Ok(Some(response)) => {
                let _ =
                    send_bounded(&outgoing, ws_text(&response), &mut shutdown, send_timeout).await;
            }
            Ok(None) => {}
            Err(error) => tracing::warn!(%error, "WebSocket read task failed"),
        }
    });
    true
}

fn handle_ws_read_request(value: &Value, state: &Arc<RuntimeState>, conn_id: u64) -> Option<Value> {
    if !is_concurrent_ws_read(value) {
        return None;
    }
    let method = value.get("method")?.as_str()?;
    let response_id = value.get("id").cloned().unwrap_or(Value::Null);
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));
    #[cfg(test)]
    if let Some(hook) = state.ws_read_hook.as_ref() {
        hook(method);
    }
    if crate::ws_rpc::is_ws_rpc_read_method(method) {
        return crate::ws_rpc::handle_ws_rpc_read(value, state, conn_id);
    }
    if let Some(result) = handle_ws_session_read_request(method, &params, state, conn_id) {
        return Some(match result {
            Ok(result) => ws_rpc_result(response_id, result),
            Err((code, message)) => {
                ws_rpc_error(response_id, code, &message, None, state.secrets())
            }
        });
    }
    let result = match method {
        "health" => Ok(json!({
            "status": "ok",
            "protocol": PROTOCOL_VERSION,
            "version": crate::CRATE_VERSION
        })),
        "session.list" => {
            let limit = params
                .get("limit")
                .and_then(Value::as_u64)
                .map_or(50, |limit| limit.min(100) as usize);
            match parse_ws_offset(&params) {
                Ok(offset) => match state.store.list_sessions(limit, offset) {
                    Ok(sessions) => {
                        let owners = match state.active_ws_session_owners.lock() {
                            Ok(guard) => guard,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        let visible = sessions
                            .into_iter()
                            .filter(|session| {
                                owners
                                    .get(session.id.as_str())
                                    .is_none_or(|owner| *owner == conn_id)
                            })
                            .collect::<Vec<_>>();
                        to_value(&visible)
                    }
                    Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
                },
                Err(error) => Err(error),
            }
        }
        "session.history" => match required_ws_session(&params) {
            Ok(session_id) => match ensure_ws_session_access(state, conn_id, session_id.as_str()) {
                Err(error) => Err(error),
                Ok(()) => match parse_ws_offset(&params) {
                    Ok(offset) => {
                        let limit = params.get("limit").and_then(Value::as_u64).map_or(
                            SESSION_HISTORY_DEFAULT_LIMIT,
                            |value| {
                                usize::try_from(value)
                                    .unwrap_or(SESSION_HISTORY_MAX_LIMIT)
                                    .min(SESSION_HISTORY_MAX_LIMIT)
                            },
                        );
                        let after_seq = params.get("after_seq").and_then(Value::as_i64);
                        let paginated = params.get("paginated").and_then(Value::as_bool)
                            == Some(true)
                            || params.get("limit").is_some()
                            || params.get("after_seq").is_some()
                            || params.get("offset").is_some();
                        match state.store.load_messages_page_bounded(
                            &session_id,
                            after_seq,
                            offset,
                            limit,
                            SESSION_HISTORY_MAX_BYTES,
                        ) {
                            Ok(page) if paginated => to_value(&page),
                            Ok(page) => to_value(&page.messages),
                            Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
                        }
                    }
                    Err(error) => Err(error),
                },
            },
            Err(error) => Err(error),
        },
        "cron.list" => match state.cron.list_jobs() {
            Ok(jobs) => to_value(&jobs),
            Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
        },
        _ => return None,
    };
    Some(match result {
        Ok(result) => ws_rpc_result(response_id, result),
        Err((code, message)) => ws_rpc_error(response_id, code, &message, None, state.secrets()),
    })
}

fn handle_ws_session_read_request(
    method: &str,
    params: &Value,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<Result<Value, (i64, String)>> {
    let result = match method {
        "session.status" => match required_ws_session(params) {
            Ok(session_id) => {
                let owned_by_connection = {
                    let owners = match state.active_ws_session_owners.lock() {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    match owners.get(session_id.as_str()).copied() {
                        Some(owner) if owner != conn_id => {
                            return Some(Err((-32001, WS_SESSION_OWNERSHIP_ERROR.to_owned())));
                        }
                        Some(_) => true,
                        None => false,
                    }
                };
                match state.store.get_session(&session_id) {
                    Ok(metadata) => {
                        let active = state.controls.has_active_turn(&session_id);
                        Ok(json!({
                            "session_id": session_id,
                            "exists": metadata.is_some(),
                            "active": active,
                            "owned_by_connection": owned_by_connection,
                            "metadata": metadata,
                        }))
                    }
                    Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
                }
            }
            Err(error) => Err(error),
        },
        "session.most_recent" => match state.store.list_sessions(256, 0) {
            Ok(sessions) => {
                let owners = match state.active_ws_session_owners.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let most_recent = sessions.into_iter().find(|session| {
                    owners
                        .get(session.id.as_str())
                        .is_none_or(|owner| *owner == conn_id)
                });
                to_value(&most_recent)
            }
            Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
        },
        "session.active_list" => {
            let mut session_ids = {
                let active = match state.controls.active.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                active
                    .keys()
                    .map(|session_id| session_id.as_str().to_owned())
                    .collect::<Vec<_>>()
            };
            session_ids.sort();
            let owners = match state.active_ws_session_owners.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            session_ids
                .retain(|session_id| owners.get(session_id).is_none_or(|owner| *owner == conn_id));
            session_ids.truncate(MAX_ACTIVE_TURNS_TRACKED);
            to_value(&session_ids)
        }
        "approval.pending" => Ok(Value::Array(state.approval_broker.as_ref().map_or_else(
            Vec::new,
            |broker| {
                broker.pending_summary(|session_id| {
                    ensure_ws_session_access(state, conn_id, session_id).is_ok()
                })
            },
        ))),
        _ => return None,
    };
    Some(result)
}

const PROMPT_SUBMIT_PARAM_KEYS: &[&str] = &[
    "session_id",
    "profile",
    "text",
    "goal_resume",
    "display_kind",
    "interrupted",
    "queued",
    "surface",
    "voice_context",
    "voice_turn",
    "voice_aside",
    "title_preview",
    "reply_to",
    "truncate_before_user_ordinal",
    "truncate_before_row_id",
    "truncate_before_message_id",
    "confirm_truncate",
    "confirm_empty_truncate",
    "confirm_deep_truncate",
    "rebind_survivor_row_ids",
];
const SESSION_INTERRUPT_PARAM_KEYS: &[&str] =
    &["session_id", "profile", "expected_hosted_task_id", "resume"];
const SESSION_STEER_PARAM_KEYS: &[&str] = &[
    "session_id",
    "profile",
    "text",
    "voice_aside",
    "attachments",
];
const SESSION_TEXT_PARAM_KEYS: &[&str] = &["session_id", "text"];
const SESSION_ONLY_PARAM_KEYS: &[&str] = &["session_id"];

fn validate_upstream_params(
    params: &Value,
    method: &str,
    contract_keys: &[&str],
    implemented_keys: &[&str],
) -> Result<(), (i64, String)> {
    let Some(object) = params.as_object() else {
        return Err((-32602, format!("{method} params must be an object")));
    };
    for (key, value) in object {
        if implemented_keys.contains(&key.as_str())
            || (value.is_null() && contract_keys.contains(&key.as_str()))
        {
            continue;
        }
        return Err((
            -32602,
            format!("{method} rejects unsupported parameter '{key}'"),
        ));
    }
    Ok(())
}

fn parse_upstream_text_params(
    params: &Value,
    method: &str,
    contract_keys: &[&str],
) -> Result<(SessionId, String), (i64, String)> {
    validate_upstream_params(params, method, contract_keys, SESSION_TEXT_PARAM_KEYS)?;
    let session_id = required_ws_session(params)?;
    match params.get("text").and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => Ok((session_id, text.to_owned())),
        _ => Err((-32602, format!("{method} requires non-empty string text"))),
    }
}

fn parse_upstream_session_params(
    params: &Value,
    method: &str,
    contract_keys: &[&str],
) -> Result<SessionId, (i64, String)> {
    validate_upstream_params(params, method, contract_keys, SESSION_ONLY_PARAM_KEYS)?;
    required_ws_session(params)
}

fn queue_ws_steering(state: &RuntimeState, session_id: &SessionId, text: &str) -> HermesResult<()> {
    if state.agent.streams_events() {
        state.agent.steer(session_id, text)
    } else {
        state
            .agent
            .steer(session_id, text)
            .and_then(|()| state.controls.steer(session_id.clone(), text.to_owned()))
    }
}

async fn ws_session_is_stored(state: &RuntimeState, session_id: &SessionId) -> HermesResult<bool> {
    let store = Arc::clone(&state.store);
    let session_id = session_id.clone();
    run_blocking_storage(&state.storage_permits, move || {
        store
            .get_session(&session_id)
            .map(|session| session.is_some())
    })
    .await
}

async fn handle_session_steer(
    state: &RuntimeState,
    conn_control_permits: &Arc<tokio::sync::Semaphore>,
    session_id: &SessionId,
    text: &str,
) -> Result<Value, (i64, String)> {
    let Ok(_conn_permit) = Arc::clone(conn_control_permits).try_acquire_owned() else {
        return Err((
            -32029,
            "Too many concurrent control commands on this connection".to_owned(),
        ));
    };
    let active = state.controls.has_active_turn(session_id);
    if !active {
        let stored = ws_session_is_stored(state, session_id)
            .await
            .map_err(|error| (-32603, sanitize_hermes_error_message(&error)))?;
        if !stored {
            return Err((-32004, "Session not found".to_owned()));
        }
    }
    let oversized = text.len() > MAX_STEERING_BYTES;
    let rejected_text = if oversized { "" } else { text };
    let shutdown = shutdown_requested(state.shutdown.as_ref());
    if shutdown || !active || oversized {
        return Ok(json!({ "status": "rejected", "text": rejected_text }));
    }
    match queue_ws_steering(state, session_id, text) {
        Ok(()) => Ok(json!({ "status": "queued", "text": text })),
        Err(HermesError::Validation(_)) => {
            Ok(json!({ "status": "rejected", "text": rejected_text }))
        }
        Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
    }
}

async fn cancel_ws_turn(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
) -> Result<bool, (i64, String)> {
    cancel_session_blocking(
        Arc::clone(&state.agent),
        Arc::clone(&state.controls),
        session_id.clone(),
        &CONTROL_DB_SEMAPHORE,
    )
    .await
    .map_err(|error| (-32603, sanitize_hermes_error_message(&error)))
}

pub(crate) fn ensure_ws_request_ownership(
    method: &str,
    params: &Value,
    state: &RuntimeState,
    conn_id: u64,
) -> Result<(), (i64, String)> {
    if matches!(
        method,
        "session.interrupt"
            | "session.steer"
            | "session.title"
            | "session.close"
            | "session.delete"
            | "session.resume"
            | "session.usage"
            | "session.context_breakdown"
            | "session.events.since"
            | "session.events.stats"
            | "session.control.read"
            | "process.list"
            | "process.kill"
            | "process.stop"
            | "delegation.status"
            | "subagent.list"
            | "subagent.roster"
            | "subagent.tail"
            | "subagent.interrupt"
            | "subagent.steer"
            | "rollback.list"
            | "rollback.diff"
            | "rollback.session_diff"
            | "rollback.restore"
            | "turn.send"
            | "turn.steer"
            | "turn.cancel"
            | "prompt.submit"
            | "approval.respond"
            | "detached.deliver"
    ) && let Some(session_id) = optional_session(params)
    {
        ensure_ws_session_access(state, conn_id, session_id.as_str())?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn handle_ws_request(
    value: &Value,
    state: &Arc<RuntimeState>,
    outgoing: &SharedSender,
    conn_turn_permits: &Arc<tokio::sync::Semaphore>,
    conn_control_permits: &Arc<tokio::sync::Semaphore>,
    tasks: &mut JoinSet<()>,
    connection: &mut WsConnectionState,
) -> Option<Value> {
    let id = value.get("id").cloned();
    let response_id = id.clone().unwrap_or(Value::Null);
    let has_id = id.is_some();
    if value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return has_id.then(|| {
            ws_rpc_error(
                response_id,
                -32600,
                "jsonrpc must be '2.0'",
                None,
                state.secrets(),
            )
        });
    }
    let Some(method) = value.get("method").and_then(Value::as_str) else {
        return has_id.then(|| {
            ws_rpc_error(
                response_id,
                -32600,
                "method is required",
                None,
                state.secrets(),
            )
        });
    };
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));
    if let Err((code, message)) =
        ensure_ws_request_ownership(method, &params, state, connection.conn_id)
    {
        return Some(ws_rpc_error(
            response_id,
            code,
            &message,
            None,
            state.secrets(),
        ));
    }
    if matches!(
        method,
        "session.interrupt"
            | "session.steer"
            | "turn.send"
            | "turn.steer"
            | "turn.cancel"
            | "prompt.submit"
            | "detached.deliver"
            | "process.kill"
            | "process.stop"
            | "rollback.restore"
            | "subagent.steer"
            | "subagent.interrupt"
    ) && let Some(session_id) = optional_session(&params)
        && let Err((code, message)) = connection.claim(&session_id)
    {
        return Some(ws_rpc_error(
            response_id,
            code,
            &message,
            None,
            state.secrets(),
        ));
    }
    if crate::ws_rpc::is_ws_rpc_write_method(method) {
        return crate::ws_rpc::handle_ws_rpc_write(value, state, connection).await;
    }
    let result = match method {
        "auth" => {
            if verify_ws_auth_token(&params, state) {
                Ok(json!({ "authenticated": true }))
            } else {
                Err((-32001, "Unauthorized".to_owned()))
            }
        }
        "session.create" => {
            let request = match parse_session_create_params(&params, state.strict_session_create) {
                Ok(request) => request,
                Err((code, message)) => {
                    return Some(ws_rpc_error(
                        response_id.clone(),
                        code,
                        &message,
                        None,
                        state.secrets(),
                    ));
                }
            };
            let model_param = params.get("model");
            if let Some(model) = model_param.and_then(Value::as_str)
                && let Err(message) = validate_model_name(model)
            {
                Err((-32602, message.to_owned()))
            } else if model_param.is_some_and(|value| !value.is_null() && !value.is_string()) {
                Err((-32602, "model must be a string".to_owned()))
            } else {
                let model = model_param
                    .and_then(Value::as_str)
                    .filter(|model| !model.trim().is_empty())
                    .unwrap_or("hermes");
                let session_id = request.session_id.unwrap_or_else(SessionId::generate);
                let newly_claimed = match connection.claim(&session_id) {
                    Ok(claimed) => claimed,
                    Err((code, message)) => {
                        return Some(ws_rpc_error(
                            response_id.clone(),
                            code,
                            &message,
                            None,
                            state.secrets(),
                        ));
                    }
                };
                match ensure_session_for_agent(state, &session_id, &request.source, model).await {
                    Ok(metadata) => to_value(&metadata),
                    Err(error) => {
                        if newly_claimed {
                            connection.release_claim(&session_id);
                        }
                        Err((-32603, sanitize_hermes_error_message(&error)))
                    }
                }
            }
        }
        "session.title" => match parse_ws_session_title_params(&params) {
            Ok((session_id, title)) => match connection.claim(&session_id) {
                Ok(newly_claimed) => {
                    let store = Arc::clone(&state.store);
                    let stored_session_id = session_id.clone();
                    match run_blocking_storage(&state.storage_permits, move || {
                        store.rename_session(&stored_session_id, &title)
                    })
                    .await
                    {
                        Ok(updated) => Ok(json!({
                            "session_id": session_id,
                            "updated": updated,
                        })),
                        Err(error) => {
                            if newly_claimed {
                                connection.release_claim(&session_id);
                            }
                            Err((-32603, sanitize_hermes_error_message(&error)))
                        }
                    }
                }
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        },
        "session.close" => match required_ws_session(&params) {
            Ok(session_id) => match connection.claim(&session_id) {
                Ok(newly_claimed) => match cancel_ws_turn(state, &session_id).await {
                    Ok(_) => {
                        connection.release_claim(&session_id);
                        Ok(json!({ "session_id": session_id, "closed": true }))
                    }
                    Err(error) => {
                        if newly_claimed {
                            connection.release_claim(&session_id);
                        }
                        Err(error)
                    }
                },
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        },
        "session.delete" => match required_ws_session(&params) {
            Ok(session_id) => match connection.claim(&session_id) {
                Ok(newly_claimed) => match cancel_ws_turn(state, &session_id).await {
                    Ok(_) => {
                        let store = Arc::clone(&state.store);
                        let stored_session_id = session_id.clone();
                        match run_blocking_storage(&state.storage_permits, move || {
                            store.delete_session(&stored_session_id)
                        })
                        .await
                        {
                            Ok(deleted) => {
                                connection.release_claim(&session_id);
                                Ok(json!({
                                    "session_id": session_id,
                                    "deleted": deleted,
                                }))
                            }
                            Err(error) => {
                                if newly_claimed {
                                    connection.release_claim(&session_id);
                                }
                                Err((-32603, sanitize_hermes_error_message(&error)))
                            }
                        }
                    }
                    Err(error) => {
                        if newly_claimed {
                            connection.release_claim(&session_id);
                        }
                        Err(error)
                    }
                },
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        },
        "turn.send" => match required_ws_session(&params) {
            Ok(session_id) => match params
                .get("prompt")
                .or_else(|| params.get("text"))
                .and_then(Value::as_str)
            {
                Some(prompt) if !prompt.trim().is_empty() => {
                    return spawn_ws_turn(
                        state,
                        outgoing,
                        conn_turn_permits,
                        conn_control_permits,
                        tasks,
                        session_id.clone(),
                        prompt.to_owned(),
                        response_id.clone(),
                        WsTurnMode::Native,
                    )
                    .await;
                }
                _ => Err((
                    -32602,
                    "turn.send requires non-empty prompt text".to_owned(),
                )),
            },
            Err(error) => Err(error),
        },
        "prompt.submit" => {
            match parse_upstream_text_params(&params, "prompt.submit", PROMPT_SUBMIT_PARAM_KEYS) {
                Ok((session_id, text)) => {
                    return spawn_ws_turn(
                        state,
                        outgoing,
                        conn_turn_permits,
                        conn_control_permits,
                        tasks,
                        session_id,
                        text,
                        response_id.clone(),
                        WsTurnMode::PromptSubmit,
                    )
                    .await;
                }
                Err(error) => Err(error),
            }
        }
        "turn.steer" => match required_ws_session(&params) {
            Ok(session_id) => match params
                .get("prompt")
                .or_else(|| params.get("text"))
                .and_then(Value::as_str)
            {
                Some(text) if !text.trim().is_empty() => {
                    match queue_ws_steering(state, &session_id, text) {
                        Ok(()) => Ok(json!({ "session_id": session_id, "queued": true })),
                        Err(error @ HermesError::Validation(_)) => {
                            Err((-32602, sanitize_hermes_error_message(&error)))
                        }
                        Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
                    }
                }
                _ => Err((
                    -32602,
                    "turn.steer requires non-empty prompt text".to_owned(),
                )),
            },
            Err(error) => Err(error),
        },
        "session.steer" => {
            match parse_upstream_text_params(&params, "session.steer", SESSION_STEER_PARAM_KEYS) {
                Ok((session_id, text)) => {
                    handle_session_steer(state, conn_control_permits, &session_id, &text).await
                }
                Err(error) => Err(error),
            }
        }
        "turn.cancel" => match required_ws_session(&params) {
            Ok(session_id) => match cancel_ws_turn(state, &session_id).await {
                Ok(cancelled) => Ok(json!({ "session_id": session_id, "cancelled": cancelled })),
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        },
        "session.interrupt" => match parse_upstream_session_params(
            &params,
            "session.interrupt",
            SESSION_INTERRUPT_PARAM_KEYS,
        ) {
            Ok(session_id) => match Arc::clone(conn_control_permits).try_acquire_owned() {
                Ok(_conn_permit) => match cancel_ws_turn(state, &session_id).await {
                    Ok(true) => Ok(json!({ "status": "interrupted" })),
                    Ok(false) => Ok(json!({ "status": "not_interrupted" })),
                    Err(error) => Err(error),
                },
                Err(_) => Err((
                    -32029,
                    "Too many concurrent control commands on this connection".to_owned(),
                )),
            },
            Err(error) => Err(error),
        },
        "detached.deliver" => match parse_detached_delivery_params(&params) {
            Ok(request) => match state.detached_dispatcher().deliver(request).await {
                Ok(DetachedDeliveryOutcome::Recorded {
                    message_id,
                    payload_sha256,
                    truncated,
                }) => Ok(json!({
                    "status": "recorded",
                    "message_id": message_id,
                    "payload_sha256": payload_sha256,
                    "truncated": truncated
                })),
                Ok(DetachedDeliveryOutcome::Duplicate { payload_sha256 }) => Ok(json!({
                    "status": "duplicate",
                    "payload_sha256": payload_sha256
                })),
                Ok(DetachedDeliveryOutcome::DigestConflict { .. }) => Err((
                    -32009,
                    "Detached result key already recorded with different session or payload"
                        .to_owned(),
                )),
                Ok(DetachedDeliveryOutcome::DeferredActiveTurn) => Err((
                    -32009,
                    "Session has an active turn; retry detached delivery later".to_owned(),
                )),
                Err(HermesError::NotFound(_)) => Err((-32004, "Session not found".to_owned())),
                Err(HermesError::Validation(message)) => Err((-32602, message)),
                Err(error) => Err((-32603, sanitize_hermes_error_message(&error))),
            },
            Err(error) => Err(error),
        },
        "approval.respond" => handle_ws_approval_respond(&params, state, connection.conn_id),
        _ => Err((-32601, "Method not found".to_owned())),
    };
    let response = match result {
        Ok(result) => ws_rpc_result(response_id, result),
        Err((code, message)) => ws_rpc_error(response_id, code, &message, None, state.secrets()),
    };
    Some(response)
}

fn parse_detached_delivery_params(
    params: &Value,
) -> Result<DetachedDeliveryRequest, (i64, String)> {
    const ALLOWED_KEYS: [&str; 5] = [
        "result_key",
        "session_id",
        "sessionId",
        "display_kind",
        "content",
    ];
    let Some(object) = params.as_object() else {
        return Err((
            -32602,
            "detached.deliver params must be an object".to_owned(),
        ));
    };
    if object
        .keys()
        .any(|key| !ALLOWED_KEYS.contains(&key.as_str()))
    {
        return Err((
            -32602,
            "detached.deliver contains an unknown parameter".to_owned(),
        ));
    }
    if object.contains_key("session_id") && object.contains_key("sessionId") {
        return Err((
            -32602,
            "detached.deliver accepts only one of session_id or sessionId".to_owned(),
        ));
    }
    let required = |name: &str| {
        object
            .get(name)
            .and_then(Value::as_str)
            .ok_or_else(|| (-32602, format!("detached.deliver requires string {name}")))
    };
    let result_key = required("result_key")?;
    let session_id = object
        .get("session_id")
        .or_else(|| object.get("sessionId"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            (
                -32602,
                "detached.deliver requires string session_id".to_owned(),
            )
        })?;
    let display_kind = required("display_kind")?;
    let content = required("content")?;
    Ok(DetachedDeliveryRequest {
        result_key: result_key.to_owned(),
        session_id: SessionId(session_id.to_owned()),
        display_kind: DetachedDisplayKind::parse(display_kind)
            .map_err(|_| (-32602, "detached display_kind is invalid".to_owned()))?,
        content: content.to_owned(),
        recorded_at: None,
    })
}

fn handle_ws_approval_respond(
    params: &Value,
    state: &RuntimeState,
    conn_id: u64,
) -> Result<Value, (i64, String)> {
    let has_session_param = params
        .get("session_id")
        .or_else(|| params.get("sessionId"))
        .is_some();
    let session_id = optional_session(params);
    if has_session_param && session_id.is_none() {
        return Err((-32602, "session_id is invalid".to_owned()));
    }
    let approval_param = params
        .get("approval_id")
        .or_else(|| params.get("approvalId"));
    let raw_approval_id = match approval_param {
        None => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| (-32602, "approval_id must be a string".to_owned()))?,
        ),
    };
    let choice = params
        .get("choice")
        .or_else(|| params.get("decision"))
        .and_then(Value::as_str)
        .and_then(parse_approval_choice)
        .ok_or_else(|| {
            (
                -32602,
                "choice must be approve_once, approve_session, approve_always, or deny".to_owned(),
            )
        })?;
    if raw_approval_id == Some("") {
        return Err((-32602, "approval_id must not be empty".to_owned()));
    }
    let is_current = raw_approval_id.is_none_or(|id| id.eq_ignore_ascii_case("current"));
    if session_id.is_none()
        && !is_current
        && let Some(approval_id) = raw_approval_id
    {
        ensure_ws_session_access(state, conn_id, approval_id)?;
    }
    if is_current {
        let Some(session) = session_id else {
            let message = if raw_approval_id.is_some() {
                "approval_id 'current' requires session_id"
            } else {
                "approval_id or session_id is required"
            };
            return Err((-32602, message.to_owned()));
        };
        let accepted = state.approval_broker.as_ref().is_some_and(|broker| {
            broker.respond_for_session(session.as_str(), session.as_str(), choice)
        }) || state.agent.respond_approval(session.as_str(), choice);
        return Ok(json!({ "approval_id": session.as_str(), "accepted": accepted }));
    }
    let Some(approval_id) = raw_approval_id else {
        return Err((-32602, "approval_id is required".to_owned()));
    };
    let accepted =
        if let Some(session) = session_id {
            state.approval_broker.as_ref().is_some_and(|broker| {
                broker.respond_for_session(session.as_str(), approval_id, choice)
            }) || (approval_id == session.as_str()
                && state.agent.respond_approval(session.as_str(), choice))
        } else {
            (if let Some(broker) = state.approval_broker.as_ref() {
                broker.respond_if_allowed(approval_id, choice, |sid| {
                    ensure_ws_session_access(state, conn_id, sid).is_ok()
                })?
            } else {
                false
            }) || state.agent.respond_approval(approval_id, choice)
        };
    Ok(json!({ "approval_id": approval_id, "accepted": accepted }))
}

struct WsTurnGuard {
    controls: Arc<TurnControls>,
    session_id: SessionId,
    generation: Option<u64>,
    forwarder: tokio::task::AbortHandle,
    _permits: (
        Option<tokio::sync::OwnedSemaphorePermit>,
        Option<tokio::sync::OwnedSemaphorePermit>,
    ),
    completed: bool,
}

impl Drop for WsTurnGuard {
    fn drop(&mut self) {
        if !self.completed
            && let Some(generation) = self.generation
        {
            let _ = self
                .controls
                .cancel_generation(&self.session_id, generation);
        }
        self.forwarder.abort();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WsTurnMode {
    Native,
    PromptSubmit,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn spawn_ws_turn(
    state: &Arc<RuntimeState>,
    outgoing: &SharedSender,
    conn_turn_permits: &Arc<tokio::sync::Semaphore>,
    conn_control_permits: &Arc<tokio::sync::Semaphore>,
    tasks: &mut JoinSet<()>,
    session_id: SessionId,
    prompt: String,
    response_id: Value,
    mode: WsTurnMode,
) -> Option<Value> {
    let immediate_control = mode == WsTurnMode::Native
        && matches!(
            control_action(&prompt),
            ControlAction::Stop
                | ControlAction::Approve(_)
                | ControlAction::ApproveAll(_)
                | ControlAction::Approvals(_)
        );
    let permits = if immediate_control {
        let Ok(conn_permit) = Arc::clone(conn_control_permits).try_acquire_owned() else {
            return Some(ws_rpc_error(
                response_id,
                -32029,
                "Too many concurrent control commands on this connection",
                None,
                state.secrets(),
            ));
        };
        let Ok(global_permit) = Arc::clone(&state.ws_control_permits).try_acquire_owned() else {
            return Some(ws_rpc_error(
                response_id,
                -32029,
                "Too many concurrent control commands",
                None,
                state.secrets(),
            ));
        };
        (Some(conn_permit), Some(global_permit))
    } else {
        let Ok(conn_permit) = Arc::clone(conn_turn_permits).try_acquire_owned() else {
            return Some(ws_rpc_error(
                response_id,
                -32029,
                "Too many concurrent turns on this connection",
                None,
                state.secrets(),
            ));
        };
        let Ok(global_permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
            return Some(ws_rpc_error(
                response_id,
                -32029,
                "Too many concurrent turns",
                None,
                state.secrets(),
            ));
        };
        (Some(conn_permit), Some(global_permit))
    };
    if !immediate_control
        && let Err(error) = ensure_session_for_agent(state, &session_id, "ws", "hermes").await
    {
        return Some(ws_rpc_error(
            response_id,
            -32603,
            &sanitize_hermes_error_message(&error),
            None,
            state.secrets(),
        ));
    }
    // Pre-book the active-turn slot synchronously so an immediately following
    // cancellation frame can never race the spawned `begin()` call.
    let prebooked = if immediate_control {
        None
    } else {
        match state.controls.begin(session_id.clone()) {
            Ok(pair) => Some(pair),
            Err(error) => {
                let code = if mode == WsTurnMode::PromptSubmit
                    && matches!(&error, HermesError::Validation(_))
                {
                    // `prompt.submit` intentionally refuses concurrent turns on
                    // one session instead of claiming `queued`; no turn queue exists.
                    -32029
                } else {
                    -32603
                };
                return Some(ws_rpc_error(
                    response_id,
                    code,
                    &sanitize_hermes_error_message(&error),
                    None,
                    state.secrets(),
                ));
            }
        }
    };
    let generation = prebooked.as_ref().map(|(_, active)| active.generation);
    let state = Arc::clone(state);
    let outgoing = outgoing.clone();
    tasks.spawn(async move {
        let (events_tx, events_rx) = mpsc::channel::<AgentEvent>(TURN_EVENT_CHANNEL_CAPACITY);
        let cancel_target =
            generation.map(|gen_id| (Arc::clone(&state.controls), session_id.clone(), gen_id));
        let forwarder = match mode {
            WsTurnMode::Native => spawn_ws_event_forwarder_inner(
                events_rx,
                &outgoing,
                session_id.clone(),
                state.approval_broker.clone(),
                state.shutdown.clone(),
                state.stream_send_timeout,
                cancel_target.clone(),
            ),
            WsTurnMode::PromptSubmit => spawn_upstream_ws_event_forwarder(
                events_rx,
                &outgoing,
                session_id.clone(),
                state.approval_broker.clone(),
                state.shutdown.clone(),
                state.stream_send_timeout,
                cancel_target.clone(),
                state.secrets().cloned(),
            ),
        };
        let mut guard = WsTurnGuard {
            controls: Arc::clone(&state.controls),
            session_id: session_id.clone(),
            generation,
            forwarder: forwarder.abort_handle(),
            _permits: permits,
            completed: false,
        };
        let mut shutdown = state.shutdown.clone();
        if mode == WsTurnMode::PromptSubmit {
            let acknowledgement =
                ws_rpc_result(response_id.clone(), json!({ "status": "streaming" }));
            if !send_bounded(
                &outgoing,
                ws_text(&acknowledgement),
                &mut shutdown,
                state.stream_send_timeout,
            )
            .await
            {
                return;
            }
            if !send_upstream_ws_event(
                &outgoing,
                &session_id,
                "message.start",
                json!({}),
                &mut shutdown,
                state.stream_send_timeout,
            )
            .await
            {
                cancel_turn_target(cancel_target.as_ref());
                return;
            }
        }
        let result = if let Some(prebooked) = prebooked {
            run_controlled_turn_prebooked_with_broker(
                state.agent.clone(),
                state.controls.clone(),
                state.approval_broker.clone(),
                session_id.clone(),
                prompt,
                Some(events_tx),
                prebooked,
            )
            .await
        } else {
            run_controlled_turn_with_broker(
                state.agent.clone(),
                state.controls.clone(),
                state.approval_broker.clone(),
                session_id.clone(),
                prompt,
                Some(events_tx),
            )
            .await
        };
        guard.completed = true;
        let _ = forwarder.await;
        if mode == WsTurnMode::PromptSubmit {
            let payload = match result {
                Ok(output) => json!({
                    "text": Redactor::redact_text(&output.content, state.secrets()),
                    "usage": upstream_usage(output.usage),
                    "status": "complete"
                }),
                Err(HermesError::Cancelled(_)) => {
                    json!({ "text": "", "status": "interrupted" })
                }
                Err(error) => json!({
                    "text": "",
                    "status": "error",
                    "error": Redactor::redact_text(
                        &sanitize_hermes_error_message(&error),
                        state.secrets()
                    )
                }),
            };
            let _ = send_upstream_ws_event(
                &outgoing,
                &session_id,
                "message.complete",
                payload,
                &mut shutdown,
                state.stream_send_timeout,
            )
            .await;
            return;
        }
        let response = match result {
            Ok(output) => ws_rpc_result(
                response_id,
                json!({
                    "session_id": session_id,
                    "response": output.content,
                    "usage": output.usage
                }),
            ),
            Err(error) => ws_rpc_error(
                response_id,
                -32603,
                &sanitize_hermes_error_message(&error),
                None,
                state.secrets(),
            ),
        };
        let _ = send_bounded(
            &outgoing,
            ws_text(&response),
            &mut shutdown,
            state.stream_send_timeout,
        )
        .await;
    });
    None
}

fn upstream_usage(usage: TokenUsage) -> Value {
    json!({
        "input": usage.input_tokens,
        "output": usage.output_tokens,
        "reasoning": usage.reasoning_tokens,
        "prompt": usage.input_tokens,
        "completion": usage.output_tokens,
        "total": usage.total(),
        "cache_read": usage.cache_read_tokens,
        "cache_write": usage.cache_write_tokens
    })
}

async fn send_upstream_ws_event(
    outgoing: &SharedSender,
    session_id: &SessionId,
    event: &str,
    payload: Value,
    shutdown: &mut Option<watch::Receiver<bool>>,
    send_timeout: Duration,
) -> bool {
    let notification = json!({
        "jsonrpc": "2.0",
        "method": "event",
        "params": {
            "type": event,
            "session_id": session_id,
            "payload": payload
        }
    });
    send_bounded(outgoing, ws_text(&notification), shutdown, send_timeout).await
}

const STREAMING_REDACTION_MIN_CARRY_BYTES: usize = 128;
const STREAMING_REDACTION_MAX_BUFFER_BYTES: usize = 64 * 1024;

fn clamp_split_outside_pem_blocks(pending: &str, split: usize) -> usize {
    if pending.len() > STREAMING_REDACTION_MAX_BUFFER_BYTES {
        return split;
    }
    let mut split = split;
    let mut search_from = 0_usize;
    while let Some(relative_begin) = pending[search_from..].find("-----BEGIN ") {
        let begin_idx = search_from + relative_begin;
        let block_end = if let Some(relative_end) = pending[begin_idx..].find("-----END ") {
            let end_idx = begin_idx + relative_end;
            pending
                .get(end_idx + 9..)
                .and_then(|after_end| after_end.find("-----"))
                .map_or(pending.len(), |relative_close| {
                    end_idx + 9 + relative_close + 5
                })
        } else {
            pending.len()
        };
        if split > begin_idx && split < block_end {
            split = split.min(begin_idx);
        }
        search_from = begin_idx + "-----BEGIN ".len();
    }
    split
}

struct StreamingDeltaRedactor {
    pending: String,
    carry_bytes: usize,
}

impl StreamingDeltaRedactor {
    fn new(secrets: Option<&SecretScope>) -> Self {
        let longest_secret = secrets.map_or(0, SecretScope::max_secret_len);
        Self {
            pending: String::new(),
            carry_bytes: longest_secret.clamp(
                STREAMING_REDACTION_MIN_CARRY_BYTES,
                STREAMING_REDACTION_MAX_BUFFER_BYTES,
            ),
        }
    }

    fn push(&mut self, delta: &str, secrets: Option<&SecretScope>) -> Option<String> {
        self.pending.push_str(delta);
        if self.pending.len() <= self.carry_bytes {
            return None;
        }

        let mut split = self
            .pending
            .floor_char_boundary(self.pending.len() - self.carry_bytes);
        split = clamp_split_outside_pem_blocks(&self.pending, split);

        while split > 0
            && !matches!(
                self.pending.as_bytes()[split - 1],
                b'\n' | b'\r' | b'\t' | b' '
            )
        {
            split -= 1;
        }

        let mut lookback_steps = 0_usize;
        while split > 0 && lookback_steps < 3 {
            let mut word_end = split;
            while word_end > 0
                && matches!(
                    self.pending.as_bytes()[word_end - 1],
                    b'\n' | b'\r' | b'\t' | b' '
                )
            {
                word_end -= 1;
            }
            let mut word_start = word_end;
            while word_start > 0
                && !matches!(
                    self.pending.as_bytes()[word_start - 1],
                    b'\n' | b'\r' | b'\t' | b' '
                )
            {
                word_start -= 1;
            }
            if word_start == word_end {
                break;
            }

            let preceding_word = &self.pending[word_start..word_end];
            let separator = preceding_word == "=" || preceding_word == ":";
            let assignment_word = preceding_word.eq_ignore_ascii_case("bearer")
                || preceding_word.eq_ignore_ascii_case("authorization:")
                || preceding_word.ends_with(':')
                || preceding_word.ends_with('=');
            if !separator && !assignment_word {
                break;
            }

            let mut next_split = word_start;
            if separator {
                // Keep a spaced assignment key with its separator and value.
                let mut key_end = word_start;
                while key_end > 0
                    && matches!(
                        self.pending.as_bytes()[key_end - 1],
                        b'\n' | b'\r' | b'\t' | b' '
                    )
                {
                    key_end -= 1;
                }
                let mut key_start = key_end;
                while key_start > 0
                    && !matches!(
                        self.pending.as_bytes()[key_start - 1],
                        b'\n' | b'\r' | b'\t' | b' '
                    )
                {
                    key_start -= 1;
                }
                if key_start < key_end {
                    next_split = key_start;
                }
            }

            if next_split >= split {
                break;
            }
            split = next_split;
            lookback_steps += 1;
        }

        split = clamp_split_outside_pem_blocks(&self.pending, split);
        if let Some(scope) = secrets {
            split = scope.clamp_split_for_secrets(&self.pending, split);
            split = clamp_split_outside_pem_blocks(&self.pending, split);
        }

        if split == 0 && self.pending.len() > STREAMING_REDACTION_MAX_BUFFER_BYTES {
            split = self
                .pending
                .floor_char_boundary(self.pending.len().saturating_sub(self.carry_bytes));
        }
        if split == 0 {
            return None;
        }

        let tail = self.pending.split_off(split);
        let head = std::mem::replace(&mut self.pending, tail);
        let redacted = Redactor::redact_text(&head, secrets);
        (!redacted.is_empty()).then_some(redacted)
    }

    fn finish(mut self, secrets: Option<&SecretScope>) -> Option<String> {
        let pending = std::mem::take(&mut self.pending);
        if pending.is_empty() {
            None
        } else {
            Some(Redactor::redact_text(&pending, secrets))
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod streaming_delta_redactor_tests {
    use super::*;

    fn run_stream<'a>(
        chunks: impl IntoIterator<Item = &'a str>,
        secrets: Option<&SecretScope>,
    ) -> (Vec<String>, String) {
        let mut redactor = StreamingDeltaRedactor::new(secrets);
        let mut frames = Vec::new();
        for chunk in chunks {
            if let Some(frame) = redactor.push(chunk, secrets) {
                frames.push(frame);
            }
        }
        frames.extend(redactor.finish(secrets));
        let streamed = frames.concat();
        (frames, streamed)
    }

    fn character_chunks(text: &str, characters_per_chunk: usize) -> Vec<String> {
        text.chars()
            .collect::<Vec<_>>()
            .chunks(characters_per_chunk)
            .map(|chunk| chunk.iter().collect())
            .collect()
    }

    fn assert_fragments_absent(frames: &[String], streamed: &str, fragments: &[&str]) {
        for fragment in fragments {
            assert!(
                !streamed.contains(fragment),
                "streamed text contained a secret fragment"
            );
            assert!(
                frames.iter().all(|frame| !frame.contains(fragment)),
                "a streamed frame contained a secret fragment"
            );
        }
    }

    #[test]
    fn pattern_secret_is_not_redacted_until_its_token_is_complete() {
        let chunks = [
            "ordinary streaming text ".repeat(12),
            "sk-test-split-secret".to_owned(),
            "-value-99".to_owned(),
            " suffix with more ordinary streaming text.".to_owned(),
        ];
        assert!(chunks.concat().len() > 256);

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);
        let expected = Redactor::redact_text(&chunks.concat(), None);

        assert!(frames.len() >= 2);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_eq!(streamed, expected);
        for fragment in ["sk-test-split-secret", "-value-99"] {
            assert!(!streamed.contains(fragment));
            assert!(frames.iter().all(|frame| !frame.contains(fragment)));
        }
    }

    #[test]
    fn split_slack_cookie_and_rotating_token_never_leak() {
        let tokens = [
            (
                format!("xoxd-%2F{}", "ABCDEFghijkl%2FMNOPqrst%2Bwx%3D".repeat(2)),
                6,
            ),
            (format!("xoxe.xoxp-1-{}", "Mi0yLTEyMzQ1Njc4".repeat(4)), 5),
        ];

        for (token, split) in tokens {
            let trailing = " trailing words keep flowing onward".repeat(6);
            assert!(trailing.len() > 180);
            let chunks = [
                "ordinary streaming text ".repeat(12),
                token[..split].to_owned(),
                token[split..].to_owned(),
                trailing,
            ];
            let full = chunks.concat();

            let mut redactor = StreamingDeltaRedactor::new(None);
            let mut frames = Vec::new();
            for chunk in &chunks {
                frames.extend(redactor.push(chunk, None));
            }
            let streamed = frames.concat();

            assert!(frames.len() >= 2);
            assert!(streamed.contains("[REDACTED]"));
            assert!(!streamed.contains("xox"));
            for start in 0..=token.len().saturating_sub(8) {
                assert_fragments_absent(&frames, &streamed, &[&token[start..start + 8]]);
            }

            frames.extend(redactor.finish(None));
            let joined = frames.concat();

            assert!(joined.contains("[REDACTED]"));
            assert_eq!(joined.matches("[REDACTED]").count(), 1);
            assert_eq!(joined, Redactor::redact_text(&full, None));
            for start in 0..=token.len().saturating_sub(8) {
                assert_fragments_absent(&frames, &joined, &[&token[start..start + 8]]);
            }
        }
    }

    #[test]
    fn bearer_scheme_stays_with_a_split_token() {
        let token = "a1".repeat(20);
        let chunks = [
            "request metadata ".repeat(16),
            "Authorization: Bearer ".to_owned(),
            token[..20].to_owned(),
            token[20..].to_owned(),
            " response complete".to_owned(),
        ];

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);
        let expected = Redactor::redact_text(&chunks.concat(), None);

        assert!(frames.len() >= 2);
        assert!(streamed.contains("Bearer [REDACTED]"));
        assert_eq!(streamed, expected);
        for fragment in [&token[..], &token[..20], &token[20..]] {
            assert!(!streamed.contains(fragment));
            assert!(frames.iter().all(|frame| !frame.contains(fragment)));
        }
    }

    #[test]
    fn private_key_block_is_held_until_complete() {
        let body = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo".repeat(50);
        assert!(body.len() > 1500);
        let header = "-----BEGIN PRIVATE KEY-----\n";
        let footer = "\n-----END PRIVATE KEY-----";
        let prefix = "before key ".repeat(24);
        let suffix = " after key".repeat(24);
        let chunks = [
            prefix,
            header.to_owned(),
            body[..body.len() / 2].to_owned(),
            body[body.len() / 2..].to_owned(),
            format!("{footer}{suffix}"),
        ];

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);
        let expected = Redactor::redact_text(&chunks.concat(), None);

        assert!(frames.len() >= 2);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_eq!(streamed, expected);
        for fragment in [
            header,
            &body[..32],
            &body[body.len() / 2..body.len() / 2 + 32],
            footer,
        ] {
            assert!(!streamed.contains(fragment));
            assert!(frames.iter().all(|frame| !frame.contains(fragment)));
        }
    }

    #[test]
    fn registered_secret_sets_the_carry_length() {
        let secret = format!("registered-{}", "xy".repeat(650));
        assert!(secret.len() > 1200);
        let mut scope = SecretScope::in_memory();
        scope.set("STREAMING_TEST_SECRET", secret.clone()).unwrap();
        assert_eq!(
            StreamingDeltaRedactor::new(Some(&scope)).carry_bytes,
            scope.max_secret_len()
        );
        assert_eq!(scope.max_secret_len(), secret.len().div_ceil(3) * 4);
        let chunks = [
            "registered value follows ".repeat(12),
            secret[..600].to_owned(),
            secret[600..1100].to_owned(),
            format!("{} ordinary suffix", &secret[1100..]),
        ];

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), Some(&scope));
        let expected = Redactor::redact_text(&chunks.concat(), Some(&scope));

        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_eq!(streamed, expected);
        for fragment in [&secret[..], &secret[..600], &secret[600..1100]] {
            assert!(!streamed.contains(fragment));
            assert!(frames.iter().all(|frame| !frame.contains(fragment)));
        }
    }

    #[test]
    fn multibyte_boundaries_preserve_lossless_text() {
        let text = "préface € 漢字 and café\n".repeat(24);
        let chunks = character_chunks(&text, 19);
        assert!(chunks.len() > 4);

        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);

        assert!(frames.len() > 1);
        assert_eq!(streamed, text);
        assert_eq!(streamed, Redactor::redact_text(&text, None));
    }

    #[test]
    fn unbroken_input_flushes_at_the_buffer_limit() {
        let input = "x".repeat(STREAMING_REDACTION_MAX_BUFFER_BYTES + 8192);
        let mut redactor = StreamingDeltaRedactor::new(None);
        let mut frames = Vec::new();
        let mut maximum_pending = 0;

        for bytes in input.as_bytes().chunks(4096) {
            let chunk = std::str::from_utf8(bytes).unwrap();
            if let Some(frame) = redactor.push(chunk, None) {
                frames.push(frame);
            }
            maximum_pending = maximum_pending.max(redactor.pending.len());
            assert!(redactor.pending.len() <= STREAMING_REDACTION_MAX_BUFFER_BYTES);
        }

        assert_ne!(frames.len(), 0);
        assert!(maximum_pending <= STREAMING_REDACTION_MAX_BUFFER_BYTES);
        frames.extend(redactor.finish(None));
        assert!(frames.len() >= 2);
        assert_eq!(frames.concat(), input);
    }

    #[test]
    fn closed_private_key_with_short_suffix_is_never_split() {
        let line = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo";
        let body = format!("{line}\n").repeat(30);
        let header = "-----BEGIN PRIVATE KEY-----\n";
        let footer = "\n-----END PRIVATE KEY-----";
        let suffix = " hope this helps";
        assert!(body.len() > 512);
        assert!(suffix.len() < STREAMING_REDACTION_MIN_CARRY_BYTES);

        let prefix = "before key ".repeat(24);
        let chunks = [
            prefix,
            header.to_owned(),
            body[..body.len() / 2].to_owned(),
            body[body.len() / 2..].to_owned(),
            format!("{footer}{suffix}"),
        ];
        let full = chunks.concat();
        let (frames, streamed) = run_stream(chunks.iter().map(String::as_str), None);
        let expected = Redactor::redact_text(&full, None);

        assert!(frames.len() >= 2);
        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_fragments_absent(
            &frames,
            &streamed,
            &[header, footer, line, &body[..32], &body[body.len() - 32..]],
        );
    }

    fn assert_assignment_value_stays_with_key(key_prefix: &str) {
        let value = "synthetic-value-1234567890-abcdefghijklmnop";
        let key_and_value = format!("{key_prefix}{value}");
        let chunk_len = STREAMING_REDACTION_MIN_CARRY_BYTES + 32;
        assert!(key_and_value.len() < chunk_len);
        let suffix = format!(" {}", "z".repeat(chunk_len - key_and_value.len() - 1));
        let chunk = format!("{key_and_value}{suffix}");
        assert_eq!(chunk.len(), chunk_len);

        let filler = "x".repeat(STREAMING_REDACTION_MIN_CARRY_BYTES);
        let full = format!("{filler}{chunk}");
        let split = full.len() - STREAMING_REDACTION_MIN_CARRY_BYTES;
        assert!(split > filler.len() + key_prefix.len());
        assert!(split < filler.len() + key_and_value.len());

        let (frames, streamed) = run_stream([filler.as_str(), chunk.as_str()], None);
        let expected = Redactor::redact_text(&full, None);
        let midpoint = value.len() / 2;

        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_fragments_absent(
            &frames,
            &streamed,
            &[value, &value[..midpoint], &value[midpoint..]],
        );
    }

    #[test]
    fn assignment_key_and_value_are_never_split() {
        assert_assignment_value_stays_with_key("password: ");
        assert_assignment_value_stays_with_key("\"api_key\": \"");
    }

    #[test]
    fn registered_secret_with_internal_whitespace_is_never_split() {
        let secret = format!("{}\n beta gamma\ndelta epsilon zeta", "a".repeat(31));
        assert!(secret.len() > 48);
        assert!(secret.contains('\n'));
        assert_eq!(secret.as_bytes().get(31).copied(), Some(b'\n'));
        assert!(
            secret
                .as_bytes()
                .get(32)
                .is_some_and(u8::is_ascii_whitespace)
        );

        let mut scope = SecretScope::in_memory();
        assert!(scope.set("MULTILINE_TEST_SECRET", secret.as_str()).is_ok());
        assert_eq!(scope.max_secret_len(), secret.len().div_ceil(3) * 4);

        let chunk_len = STREAMING_REDACTION_MIN_CARRY_BYTES + 32;
        assert!(secret.len() < chunk_len);
        let suffix = format!(" {}", "y".repeat(chunk_len - secret.len() - 1));
        let chunk = format!("{secret}{suffix}");
        assert_eq!(chunk.len(), chunk_len);

        let filler = "x".repeat(STREAMING_REDACTION_MIN_CARRY_BYTES);
        let full = format!("{filler}{chunk}");
        let split = full.len() - STREAMING_REDACTION_MIN_CARRY_BYTES;
        assert!(split > filler.len());
        assert!(split < filler.len() + secret.len());

        let (frames, streamed) = run_stream([filler.as_str(), chunk.as_str()], Some(&scope));
        let expected = Redactor::redact_text(&full, Some(&scope));

        assert_eq!(streamed, expected);
        assert_eq!(streamed.matches("[REDACTED]").count(), 1);
        assert_fragments_absent(
            &frames,
            &streamed,
            &[
                secret.as_str(),
                &secret[..16],
                &secret[16..32],
                &secret[32..48],
                &secret[48..],
            ],
        );
    }
}

fn spawn_upstream_ws_event_forwarder(
    mut events: mpsc::Receiver<AgentEvent>,
    outgoing: &SharedSender,
    session_id: SessionId,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    mut shutdown: Option<watch::Receiver<bool>>,
    send_timeout: Duration,
    cancel_target: Option<TurnCancelTarget>,
    secrets: Option<SecretScope>,
) -> tokio::task::JoinHandle<()> {
    let outgoing = outgoing.clone();
    tokio::spawn(async move {
        let mut redactor = StreamingDeltaRedactor::new(secrets.as_ref());
        while let Some(event) = tokio::select! {
            () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => None,
            event = events.recv() => event,
        } {
            if let AgentEvent::ApprovalRequested { ref call_id, .. } = event
                && let Some(broker) = approval_broker.as_ref()
            {
                broker.associate_call_id(session_id.as_str(), call_id.clone());
            }
            let payload = match event {
                AgentEvent::TextDelta { delta } => {
                    let Some(text) = redactor.push(&delta, secrets.as_ref()) else {
                        continue;
                    };
                    json!({ "text": text })
                }
                AgentEvent::Status { message, .. } => {
                    let text = Redactor::redact_text(&message, secrets.as_ref());
                    if text.trim().is_empty() {
                        continue;
                    }
                    json!({ "text": text })
                }
                AgentEvent::ReplySegmentSealed { .. } => json!({ "text": Value::Null }),
                _ => continue,
            };
            if !send_upstream_ws_event(
                &outgoing,
                &session_id,
                "message.delta",
                payload,
                &mut shutdown,
                send_timeout,
            )
            .await
            {
                cancel_turn_target(cancel_target.as_ref());
                return;
            }
        }
        if let Some(text) = redactor.finish(secrets.as_ref()) {
            let _ = send_upstream_ws_event(
                &outgoing,
                &session_id,
                "message.delta",
                json!({ "text": text }),
                &mut shutdown,
                send_timeout,
            )
            .await;
        }
    })
}

#[cfg(test)]
pub(crate) fn spawn_ws_event_forwarder(
    events: mpsc::Receiver<AgentEvent>,
    outgoing: &SharedSender,
    session_id: SessionId,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
) {
    drop(spawn_ws_event_forwarder_inner(
        events,
        outgoing,
        session_id,
        approval_broker,
        None,
        STREAM_SEND_TIMEOUT,
        None,
    ));
}

fn spawn_ws_event_forwarder_inner(
    mut events: mpsc::Receiver<AgentEvent>,
    outgoing: &SharedSender,
    session_id: SessionId,
    approval_broker: Option<Arc<GatewayApprovalBroker>>,
    mut shutdown: Option<watch::Receiver<bool>>,
    send_timeout: Duration,
    cancel_target: Option<TurnCancelTarget>,
) -> tokio::task::JoinHandle<()> {
    let outgoing = outgoing.clone();
    tokio::spawn(async move {
        let mut reply_stream = crate::stream::ReplySegmentTracker::default();
        while let Some(event) = tokio::select! {
            () = wait_for_optional_shutdown(&mut shutdown), if shutdown.is_some() => None,
            event = events.recv() => event,
        } {
            if let AgentEvent::ApprovalRequested { ref call_id, .. } = event
                && let Some(broker) = approval_broker.as_ref()
            {
                broker.associate_call_id(session_id.as_str(), call_id.clone());
            }
            let event_payload = match &event {
                AgentEvent::TextDelta { delta } => {
                    let streamed = reply_stream.record_delta(delta);
                    json!({
                        "type": "text_delta",
                        "delta": delta,
                        "segment": streamed.segment,
                        "offset": streamed.offset
                    })
                }
                AgentEvent::ReplySegmentSealed { next_segment, .. } => reply_stream
                    .seal_before_follow_up(*next_segment)
                    .map_or_else(
                        || json!(&event),
                        |sealed| {
                            json!({
                                "type": "reply_segment_sealed",
                                "sealed_segment": sealed.sealed_segment,
                                "next_segment": sealed.next_segment
                            })
                        },
                    ),
                _ => json!(&event),
            };
            let notification = json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": { "session_id": session_id, "event": event_payload }
            });
            if !send_bounded(
                &outgoing,
                ws_text(&notification),
                &mut shutdown,
                send_timeout,
            )
            .await
            {
                cancel_turn_target(cancel_target.as_ref());
                break;
            }
        }
    })
}

fn ws_text(value: &Value) -> WsMessage {
    WsMessage::Text(value.to_string().into())
}

pub(crate) fn ws_rpc_result(id: Value, result: Value) -> Value {
    let id = if is_valid_json_rpc_id(&id) {
        id
    } else {
        Value::Null
    };
    let mut map = serde_json::Map::with_capacity(4);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert(
        "protocol".to_owned(),
        Value::String(PROTOCOL_VERSION.to_owned()),
    );
    map.insert("result".to_owned(), result);
    Value::Object(map)
}

/// Recursively redact every string in a JSON error payload.
pub(crate) fn redact_json_value(value: Value) -> Value {
    redact_json_value_with_secrets(value, None)
}

pub(crate) fn redact_json_value_with_secrets(value: Value, secrets: Option<&SecretScope>) -> Value {
    match value {
        Value::String(text) => Value::String(Redactor::redact_text(&text, secrets)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| redact_json_value_with_secrets(item, secrets))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    (
                        Redactor::redact_text(&key, secrets),
                        redact_json_value_with_secrets(value, secrets),
                    )
                })
                .collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value,
    }
}

pub(crate) fn ws_rpc_error(
    id: Value,
    code: i64,
    message: &str,
    data: Option<Value>,
    secrets: Option<&SecretScope>,
) -> Value {
    let id = if is_valid_json_rpc_id(&id) {
        id
    } else {
        Value::Null
    };
    let message = Redactor::redact_text(message, secrets);
    let mut error = json!({ "code": code, "message": message });
    if let Some(data) = data {
        error["data"] = redact_json_value_with_secrets(data, secrets);
    }
    let mut map = serde_json::Map::with_capacity(4);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert(
        "protocol".to_owned(),
        Value::String(PROTOCOL_VERSION.to_owned()),
    );
    map.insert("error".to_owned(), error);
    Value::Object(map)
}

fn validate_model_name(model: &str) -> Result<(), &'static str> {
    if model.chars().count() > MAX_MODEL_NAME_CHARS {
        return Err("model must be at most 256 characters");
    }
    if model.chars().any(char::is_control) {
        return Err("model must not contain control characters");
    }
    Ok(())
}

/// Parameter keys accepted by `session.create`.
///
/// Beyond the gateway-native `session_id`/`sessionId`, `model`, `cols`, `gui`,
/// and `source` keys, the upstream `SessionCreateParams` contract keys are
/// tolerated so strict mode does not reject callers following the upstream
/// schema even where the gateway has no consumer for them yet.
const SESSION_CREATE_PARAM_KEYS: &[&str] = &[
    "session_id",
    "sessionId",
    "model",
    "cols",
    "gui",
    "source",
    "cwd",
    "cwd_explicit",
    "messages",
    "parent_session_id",
    "title",
    "provider",
    "reasoning_effort",
    "fast",
    "service_tier",
    "close_on_disconnect",
    "hidden",
    "room_plumbing",
    "follow_profile_config",
    "idempotency_key",
];

/// Upper bound for a `session.create` `source` value.
const MAX_SOURCE_NAME_CHARS: usize = 64;

/// Validate a `session.create` `source` value.
fn validate_source_name(source: &str) -> Result<(), &'static str> {
    if source.trim().is_empty() {
        return Err("source must not be empty");
    }
    if source.chars().count() > MAX_SOURCE_NAME_CHARS {
        return Err("source must be at most 64 characters");
    }
    if source.chars().any(char::is_control) {
        return Err("source must not contain control characters");
    }
    Ok(())
}

/// Upper bound for an echoed unknown `session.create` parameter name.
const MAX_UNKNOWN_PARAM_KEY_CHARS: usize = 64;

/// Sanitize an unknown `session.create` parameter name for a `-32602` echo.
///
/// Control characters are stripped and the name is truncated to at most
/// [`MAX_UNKNOWN_PARAM_KEY_CHARS`] Unicode scalar values (with a trailing
/// `...` marker when truncated), so the error message stays bounded and
/// control-character free while still naming ordinary keys verbatim.
fn sanitize_unknown_param_key(key: &str) -> String {
    let mut name = String::new();
    for (kept, ch) in key.chars().filter(|ch| !ch.is_control()).enumerate() {
        if kept == MAX_UNKNOWN_PARAM_KEY_CHARS {
            name.push_str("...");
            break;
        }
        name.push(ch);
    }
    name
}

/// Validated `session.create` parameters resolved from a WebSocket RPC request.
struct SessionCreateRequest {
    session_id: Option<SessionId>,
    source: String,
}

/// Parse `session.create` params into a validated request.
///
/// Lenient mode (the default) ignores every unexpected or invalid value,
/// matching the historical behavior; strict mode rejects each of them with
/// `-32602` instead of silently regenerating the session or ignoring it.
fn parse_session_create_params(
    params: &Value,
    strict_session_create: bool,
) -> Result<SessionCreateRequest, (i64, String)> {
    if strict_session_create && !params.is_null() && !params.is_object() {
        return Err((-32602, "session.create params must be an object".to_owned()));
    }
    if strict_session_create
        && let Some(map) = params.as_object()
        && let Some(key) = map
            .keys()
            .find(|key| !SESSION_CREATE_PARAM_KEYS.contains(&key.as_str()))
    {
        return Err((
            -32602,
            format!(
                "unknown session.create parameter '{}'",
                sanitize_unknown_param_key(key)
            ),
        ));
    }
    let session_id = parse_session_create_session_id(params, strict_session_create)?;
    parse_session_create_cols(params, strict_session_create)?;
    let source = parse_session_create_source(params, strict_session_create)?;
    Ok(SessionCreateRequest { session_id, source })
}

/// Resolve the `session_id`/`sessionId` pair for `session.create`.
///
/// Lenient mode regenerates a fresh id when neither key yields a valid one;
/// strict mode rejects non-string, invalid, or conflicting values instead of
/// silently regenerating.
fn parse_session_create_session_id(
    params: &Value,
    strict_session_create: bool,
) -> Result<Option<SessionId>, (i64, String)> {
    let snake = params.get("session_id").filter(|value| !value.is_null());
    let camel = params.get("sessionId").filter(|value| !value.is_null());
    if strict_session_create {
        for (key, raw) in [("session_id", snake), ("sessionId", camel)] {
            if let Some(raw) = raw {
                let id = raw
                    .as_str()
                    .ok_or_else(|| (-32602, format!("{key} must be a string")))?;
                if !valid_session_id(id) {
                    return Err((-32602, format!("{key} is invalid")));
                }
            }
        }
        if let (Some(snake), Some(camel)) = (snake, camel)
            && snake != camel
        {
            return Err((
                -32602,
                "session_id and sessionId must match when both are provided".to_owned(),
            ));
        }
    }
    Ok(optional_session(params))
}

/// Validate the `cols` alias for `session.create`.
///
/// `cols` is accepted for upstream compatibility but has no gateway-side
/// consumer yet; strict mode still enforces the integer `>= 1` shape.
fn parse_session_create_cols(
    params: &Value,
    strict_session_create: bool,
) -> Result<(), (i64, String)> {
    let Some(raw) = params.get("cols").filter(|value| !value.is_null()) else {
        return Ok(());
    };
    if raw.as_i64().is_some_and(|cols| cols >= 1) {
        return Ok(());
    }
    if strict_session_create {
        return Err((-32602, "cols must be an integer >= 1".to_owned()));
    }
    Ok(())
}

/// Resolve the `source` for `session.create` honoring the `gui` alias.
///
/// An explicit valid `source` always wins; otherwise `gui: true` maps the
/// source to `"gui"`; the default stays `"ws"` when neither is supplied.
/// Lenient mode falls back to those same defaults for invalid values instead
/// of rejecting them.
fn parse_session_create_source(
    params: &Value,
    strict_session_create: bool,
) -> Result<String, (i64, String)> {
    let explicit = params.get("source").filter(|value| !value.is_null());
    if let Some(raw) = explicit {
        match raw.as_str() {
            Some(source) => match validate_source_name(source) {
                Ok(()) => return Ok(source.to_owned()),
                Err(message) if strict_session_create => {
                    return Err((-32602, message.to_owned()));
                }
                Err(_) => {}
            },
            None if strict_session_create => {
                return Err((-32602, "source must be a string".to_owned()));
            }
            None => {}
        }
    }
    if let Some(raw) = params.get("gui").filter(|value| !value.is_null()) {
        match raw.as_bool() {
            Some(true) if explicit.is_none() => return Ok("gui".to_owned()),
            None if strict_session_create => {
                return Err((-32602, "gui must be a boolean".to_owned()));
            }
            // The merged catch-all stays last so the strict arm above keeps
            // rejecting non-boolean `gui` values.
            Some(_) | None => {}
        }
    }
    Ok("ws".to_owned())
}

fn parse_ws_offset(params: &Value) -> Result<usize, (i64, String)> {
    let Some(raw) = params.get("offset") else {
        return Ok(0);
    };
    if raw.is_null() {
        return Ok(0);
    }
    let Some(value) = raw.as_u64() else {
        return Err((-32602, "offset must be a non-negative integer".to_owned()));
    };
    let offset = usize::try_from(value).map_err(|_| {
        (
            -32602,
            format!("offset must be at most {MAX_WS_PAGINATION_OFFSET}"),
        )
    })?;
    if offset > MAX_WS_PAGINATION_OFFSET {
        return Err((
            -32602,
            format!("offset must be at most {MAX_WS_PAGINATION_OFFSET}"),
        ));
    }
    Ok(offset)
}

fn required_ws_session(params: &Value) -> Result<SessionId, (i64, String)> {
    optional_session(params).ok_or_else(|| (-32602, "session_id is required".to_owned()))
}

fn parse_ws_session_title_params(params: &Value) -> Result<(SessionId, String), (i64, String)> {
    let session_id = required_ws_session(params)?;
    let raw_title = params
        .get("title")
        .and_then(Value::as_str)
        .ok_or_else(|| (-32602, "session.title requires string title".to_owned()))?;
    if raw_title.len() > MAX_SESSION_TITLE_BYTES {
        return Err((
            -32602,
            format!("session.title title must be at most {MAX_SESSION_TITLE_BYTES} bytes"),
        ));
    }
    if raw_title.chars().any(is_forbidden_session_title_char) {
        return Err((
            -32602,
            "session.title title must not contain control or bidi formatting characters".to_owned(),
        ));
    }
    let title = raw_title.trim();
    if title.is_empty() {
        return Err((-32602, "session.title title must not be empty".to_owned()));
    }
    if title.chars().count() > MAX_SESSION_TITLE_CHARS {
        return Err((
            -32602,
            format!("session.title title must be at most {MAX_SESSION_TITLE_CHARS} characters"),
        ));
    }
    Ok((session_id, title.to_owned()))
}

const fn is_forbidden_session_title_char(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn optional_session(params: &Value) -> Option<SessionId> {
    params
        .get("session_id")
        .or_else(|| params.get("sessionId"))
        .and_then(Value::as_str)
        .filter(|id| valid_session_id(id))
        .map(|id| SessionId(id.to_owned()))
}

fn parse_approval_choice(raw: &str) -> Option<ApprovalChoice> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "approve" | "approve_once" | "once" | "yes" => Some(ApprovalChoice::ApproveOnce),
        "approve_session" | "session" => Some(ApprovalChoice::ApproveSession),
        "approve_always" | "always" => Some(ApprovalChoice::ApproveAlways),
        "deny" | "reject" | "no" => Some(ApprovalChoice::Deny),
        _ => None,
    }
}

fn to_value<T: Serialize>(value: &T) -> Result<Value, (i64, String)> {
    serde_json::to_value(value).map_err(|_| (-32603, "Internal serialization error".to_owned()))
}

fn validate_plain_echo_token(raw: &str, label: &str) -> Result<String, Response> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("{label} must not be empty"),
        ));
    }
    if trimmed.chars().count() > MAX_WEBHOOK_ECHO_TOKEN_CHARS {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("{label} must be at most {MAX_WEBHOOK_ECHO_TOKEN_CHARS} characters"),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("{label} must not contain control characters"),
        ));
    }
    if trimmed
        .chars()
        .any(|ch| matches!(ch, '<' | '>' | '&' | '"' | '\'' | '`'))
    {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("{label} must not contain HTML-significant characters"),
        ));
    }
    Ok(trimmed.to_owned())
}

fn plain_text_ok(body: String) -> Response {
    (
        StatusCode::OK,
        [
            (
                CONTENT_TYPE,
                HeaderValue::from_static("text/plain; charset=utf-8"),
            ),
            (
                HeaderName::from_static("x-content-type-options"),
                HeaderValue::from_static("nosniff"),
            ),
        ],
        body,
    )
        .into_response()
}

async fn whatsapp_webhook_verify(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let Some(secret) = state.whatsapp_verify_token() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let mode = query.get("hub.mode").map_or("", |value| value.trim());
    if !mode.eq_ignore_ascii_case("subscribe") {
        return error_response(StatusCode::FORBIDDEN, "Invalid hub.mode");
    }
    let verify_token = query.get("hub.verify_token").map_or("", String::as_str);
    if !Redactor::constant_time_eq(verify_token.as_bytes(), secret.as_bytes()) {
        return error_response(StatusCode::FORBIDDEN, "Invalid hub.verify_token");
    }
    let Some(raw_challenge) = query.get("hub.challenge") else {
        return error_response(StatusCode::BAD_REQUEST, "hub.challenge is required");
    };
    match validate_plain_echo_token(raw_challenge, "hub.challenge") {
        Ok(challenge) => plain_text_ok(challenge),
        Err(response) => response,
    }
}

async fn whatsapp_webhook_post(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(secret) = state.whatsapp_app_secret() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let hub_sig = match optional_single_header(&headers, "x-hub-signature-256") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let hermes_sig = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let valid_hermes_sig = if let Some(hub_sig) = hub_sig {
        if !verify_whatsapp_hub_signature(secret.as_bytes(), &body, hub_sig) {
            return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
        }
        false
    } else if let Some(hermes_sig) = hermes_sig {
        if let Err(response) = verify_hermes_webhook_headers(
            "whatsapp",
            timestamp,
            header_event_id,
            hermes_sig,
            &body,
            &[secret.as_bytes()],
        ) {
            return response;
        }
        true
    } else {
        return error_response(StatusCode::UNAUTHORIZED, "Invalid webhook signature");
    };
    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let expected_phone = state
        .config
        .whatsapp_phone_number_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    if let Some(messages) = extract_whatsapp_cloud_messages(&payload, expected_phone) {
        if messages.is_empty() {
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
        return process_webhook_messages(&state, "whatsapp", messages).await;
    }
    if let Some(expected_phone) = expected_phone {
        let reporting_phone = payload
            .pointer("/entry/0/changes/0/value/metadata/phone_number_id")
            .or_else(|| payload.get("phone_number_id"))
            .and_then(Value::as_str)
            .map(str::trim);
        if reporting_phone != Some(expected_phone) {
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
    }
    let payload_event_id = webhook_payload_event_id("whatsapp", &payload);
    let event_id = if valid_hermes_sig {
        match resolve_webhook_event_id(header_event_id, payload_event_id) {
            Ok(event_id) => event_id,
            Err(response) => return response,
        }
    } else {
        payload_event_id
    };
    process_webhook_message(
        &state,
        "whatsapp",
        WebhookMessage {
            origin: webhook_origin("whatsapp", &payload),
            event_id,
            text: webhook_text(&payload).unwrap_or_default(),
            chat_type: webhook_chat_type("whatsapp", &payload),
        },
    )
    .await
}

async fn msgraph_webhook(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<HashMap<String, String>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(raw_token) = query.get("validationToken") {
        return match validate_plain_echo_token(raw_token, "validationToken") {
            Ok(token) => plain_text_ok(token),
            Err(response) => response,
        };
    }
    let Some(client_state_secret) = state.msgraph_client_state() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let hermes_sig = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let valid_hermes_sig = if let Some(sig) = hermes_sig {
        let mut secrets = Vec::with_capacity(2);
        secrets.push(client_state_secret.as_bytes());
        if let Some(secret) = state.webhook_secret.as_ref() {
            secrets.push(secret.as_bytes());
        }
        if let Err(response) = verify_hermes_webhook_headers(
            "msgraph",
            timestamp,
            header_event_id,
            sig,
            &body,
            &secrets,
        ) {
            return response;
        }
        true
    } else {
        false
    };
    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let expected_tenant = state
        .config
        .msgraph_tenant_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    if let Some(items) = payload.get("value").and_then(Value::as_array) {
        if items.is_empty() {
            if !valid_hermes_sig {
                return error_response(
                    StatusCode::UNAUTHORIZED,
                    "Missing Microsoft Graph clientState",
                );
            }
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
        let any_client_state = items.iter().any(|item| item.get("clientState").is_some());
        let all_client_states_match = items.iter().all(|item| {
            item.get("clientState")
                .and_then(Value::as_str)
                .is_some_and(|provided| {
                    Redactor::constant_time_eq(provided.as_bytes(), client_state_secret.as_bytes())
                })
        });
        if !all_client_states_match && (any_client_state || !valid_hermes_sig) {
            return error_response(
                StatusCode::UNAUTHORIZED,
                "Invalid Microsoft Graph clientState",
            );
        }
        let messages = extract_msgraph_messages(items, expected_tenant);
        if messages.is_empty() {
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
        return process_webhook_messages(&state, "msgraph", messages).await;
    }
    if !valid_hermes_sig {
        return error_response(
            StatusCode::UNAUTHORIZED,
            "Missing Microsoft Graph clientState",
        );
    }
    if let Some(expected_tenant) = expected_tenant {
        let reporting_tenant = payload
            .get("tenantId")
            .and_then(Value::as_str)
            .map(str::trim);
        if !reporting_tenant.is_some_and(|tenant| tenant.eq_ignore_ascii_case(expected_tenant)) {
            return (
                StatusCode::ACCEPTED,
                axum::Json(json!({ "accepted": true, "processed": 0 })),
            )
                .into_response();
        }
    }
    let event_id = match resolve_webhook_event_id(
        header_event_id,
        webhook_payload_event_id("msgraph", &payload),
    ) {
        Ok(event_id) => event_id,
        Err(response) => return response,
    };
    process_webhook_message(
        &state,
        "msgraph",
        WebhookMessage {
            origin: webhook_origin("msgraph", &payload),
            event_id,
            text: webhook_text(&payload).unwrap_or_default(),
            chat_type: webhook_chat_type("msgraph", &payload),
        },
    )
    .await
}

async fn webhook(
    State(state): State<Arc<RuntimeState>>,
    Path(platform): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    webhook_inner(state, &platform, headers, body).await
}

/// Build the canonical length-prefixed HMAC input for `x-hermes-signature`.
///
/// Format: `v1:<plat_len>:<platform>:<ts_len>:<timestamp>:<has_id>:<id_len>:<event_id>:<body>`.
pub(crate) fn canonical_webhook_signing_bytes(
    platform: &str,
    timestamp: &str,
    event_id: Option<&str>,
    body: &[u8],
) -> Vec<u8> {
    let (has_id, id_str) = match event_id {
        Some(id) => ('1', id),
        None => ('0', ""),
    };
    let header = format!(
        "v1:{}:{platform}:{}:{timestamp}:{has_id}:{}:{id_str}:",
        platform.len(),
        timestamp.len(),
        id_str.len(),
    );
    let mut signed = Vec::with_capacity(header.len() + body.len());
    signed.extend_from_slice(header.as_bytes());
    signed.extend_from_slice(body);
    signed
}

fn validate_webhook_timestamp(ts: &str) -> Result<(), Response> {
    if ts.is_empty() || !ts.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Invalid webhook timestamp",
        ));
    }
    let Ok(timestamp_secs) = ts.parse::<i64>() else {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Invalid webhook timestamp",
        ));
    };
    if OffsetDateTime::now_utc()
        .unix_timestamp()
        .abs_diff(timestamp_secs)
        > WEBHOOK_TIMESTAMP_MAX_SKEW_SECS
    {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Expired webhook timestamp",
        ));
    }
    Ok(())
}

fn verify_hermes_webhook_headers(
    platform: &str,
    timestamp: Option<&str>,
    header_event_id: Option<&str>,
    signature: &str,
    body: &[u8],
    secrets: &[&[u8]],
) -> Result<(), Response> {
    if let Some(event_id) = header_event_id
        && !is_valid_webhook_event_id(event_id)
    {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "Invalid webhook event id",
        ));
    }
    let Some(ts) = timestamp else {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Missing webhook timestamp",
        ));
    };
    validate_webhook_timestamp(ts)?;
    let signed = canonical_webhook_signing_bytes(platform, ts, header_event_id, body);
    if !secrets
        .iter()
        .any(|secret| verify_webhook_signature(secret, &signed, signature))
    {
        return Err(error_response(
            StatusCode::UNAUTHORIZED,
            "Invalid webhook signature",
        ));
    }
    Ok(())
}

fn resolve_webhook_event_id(
    header_event_id: Option<&str>,
    payload_event_id: Option<String>,
) -> Result<Option<String>, Response> {
    match (header_event_id, payload_event_id) {
        (Some(header_id), Some(payload_id)) if header_id != payload_id => Err(error_response(
            StatusCode::BAD_REQUEST,
            "Conflicting webhook event id between header and payload",
        )),
        (Some(header_id), _) => Ok(Some(header_id.to_owned())),
        (None, payload_id) => Ok(payload_id),
    }
}

async fn webhook_inner(
    state: Arc<RuntimeState>,
    platform: &str,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !matches!(
        platform,
        "telegram" | "discord" | "slack" | "whatsapp" | "msgraph" | "webhook"
    ) {
        return error_response(StatusCode::NOT_FOUND, "Unsupported webhook platform");
    }
    let Some(secret) = state.webhook_secret.as_ref() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook authentication is not configured",
        );
    };
    let signature = match optional_single_header(&headers, "x-hermes-signature") {
        Ok(value) => value.unwrap_or(""),
        Err(response) => return response,
    };
    let timestamp = match optional_single_header(&headers, "x-webhook-timestamp") {
        Ok(value) => value,
        Err(response) => return response,
    };
    let header_event_id = match optional_single_header(&headers, "x-event-id") {
        Ok(value) => value,
        Err(response) => return response,
    };
    if let Err(response) = verify_hermes_webhook_headers(
        platform,
        timestamp,
        header_event_id,
        signature,
        &body,
        &[secret.as_bytes()],
    ) {
        return response;
    }
    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return error_response_with_secrets(
            StatusCode::BAD_REQUEST,
            "Invalid JSON payload",
            state.secrets(),
        );
    };
    let event_id = match resolve_webhook_event_id(
        header_event_id,
        webhook_payload_event_id(platform, &payload),
    ) {
        Ok(event_id) => event_id,
        Err(response) => return response,
    };
    process_webhook_message(
        &state,
        platform,
        WebhookMessage {
            origin: webhook_origin(platform, &payload),
            event_id,
            text: webhook_text(&payload).unwrap_or_default(),
            chat_type: webhook_chat_type(platform, &payload),
        },
    )
    .await
}

struct WebhookMessage {
    origin: SessionOrigin,
    event_id: Option<String>,
    text: String,
    /// Chat kind reported by the platform payload, when it exposes one.
    chat_type: Option<String>,
}

/// Pins one turn's approval audience and clears it even on early return.
struct ApprovalAudiencePin {
    agent: Arc<dyn GatewayAgent>,
    session_id: SessionId,
}

impl ApprovalAudiencePin {
    fn new(
        agent: Arc<dyn GatewayAgent>,
        session_id: SessionId,
        audience: ApprovalAudience,
    ) -> Self {
        agent.set_approval_audience(&session_id, audience);
        Self { agent, session_id }
    }
}

impl Drop for ApprovalAudiencePin {
    fn drop(&mut self) {
        self.agent.clear_approval_audience(&self.session_id);
    }
}

async fn process_webhook_messages(
    state: &Arc<RuntimeState>,
    platform: &str,
    mut messages: Vec<WebhookMessage>,
) -> Response {
    if messages.len() > MAX_WEBHOOK_BATCH_MESSAGES {
        return error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Webhook batch exceeds maximum of {MAX_WEBHOOK_BATCH_MESSAGES} messages"),
        );
    }
    if messages.len() == 1 {
        return process_webhook_message(state, platform, messages.remove(0)).await;
    }
    let processed = messages.len();
    let mut accepted = 0_usize;
    let mut duplicate = 0_usize;
    let mut rejected = 0_usize;
    let mut error = 0_usize;
    let mut results = Vec::with_capacity(processed);
    for message in messages {
        let event_id = message.event_id.clone();
        let (status, value) = match dispatch_webhook_message(state, platform, &message).await {
            Ok((_status, value)) => {
                let outcome = if value.get("duplicate").and_then(Value::as_bool) == Some(true) {
                    duplicate += 1;
                    "duplicate"
                } else {
                    accepted += 1;
                    "accepted"
                };
                (
                    StatusCode::OK,
                    with_webhook_outcome(event_id.as_deref(), outcome, value),
                )
            }
            Err(response) => {
                let status = response.status();
                let outcome = if status.is_server_error() {
                    error += 1;
                    "error"
                } else {
                    rejected += 1;
                    "rejected"
                };
                (
                    status,
                    json!({
                        "event_id": event_id,
                        "outcome": outcome,
                        "status": status.as_u16(),
                    }),
                )
            }
        };
        results.push((status, value));
    }
    let has_503 = results
        .iter()
        .any(|(status, _)| *status == StatusCode::SERVICE_UNAVAILABLE);
    let has_429 = results
        .iter()
        .any(|(status, _)| *status == StatusCode::TOO_MANY_REQUESTS);
    let status = if has_503 {
        StatusCode::SERVICE_UNAVAILABLE
    } else if has_429 {
        StatusCode::TOO_MANY_REQUESTS
    } else if accepted + duplicate == 0 && error > 0 {
        StatusCode::INTERNAL_SERVER_ERROR
    } else if accepted + duplicate > 0 {
        StatusCode::OK
    } else {
        results
            .first()
            .map_or(StatusCode::OK, |(status, _)| *status)
    };
    let responses = results
        .into_iter()
        .map(|(_, value)| value)
        .collect::<Vec<_>>();
    (
        status,
        axum::Json(json!({
            "processed": processed,
            "summary": {
                "accepted": accepted,
                "duplicate": duplicate,
                "rejected": rejected,
                "error": error,
            },
            "responses": responses,
        })),
    )
        .into_response()
}

async fn process_webhook_message(
    state: &Arc<RuntimeState>,
    platform: &str,
    message: WebhookMessage,
) -> Response {
    let event_id = message.event_id.clone();
    match dispatch_webhook_message(state, platform, &message).await {
        Ok((status, value)) => {
            let outcome = if value.get("duplicate").and_then(Value::as_bool) == Some(true) {
                "duplicate"
            } else {
                "accepted"
            };
            (
                status,
                axum::Json(with_webhook_outcome(event_id.as_deref(), outcome, value)),
            )
                .into_response()
        }
        Err(response) => response,
    }
}

fn with_webhook_outcome(event_id: Option<&str>, outcome: &str, mut value: Value) -> Value {
    if let Some(object) = value.as_object_mut() {
        object.insert("event_id".to_owned(), json!(event_id));
        object.insert("outcome".to_owned(), json!(outcome));
    }
    value
}

#[allow(clippy::too_many_lines)]
async fn dispatch_webhook_message(
    state: &Arc<RuntimeState>,
    platform: &str,
    message: &WebhookMessage,
) -> Result<(StatusCode, Value), Response> {
    let Some(sender_id) = message.origin.user_id.as_deref() else {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "Webhook sender id is required",
        ));
    };
    let Some(event_id) = message
        .event_id
        .as_deref()
        .filter(|id| is_valid_webhook_event_id(id))
    else {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "Webhook event id must be 1-256 non-whitespace bytes without control characters",
        ));
    };
    let text = message.text.as_str();
    if let ControlAction::Pair(code) = control_action(text) {
        if shutdown_requested(state.shutdown.as_ref()) {
            return Err(error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "Gateway is shutting down",
            ));
        }
        let sender_locked = match state.pairing.lock() {
            Ok(gate) => gate.is_locked() || gate.is_sender_locked(platform, sender_id),
            Err(_) => {
                return Err(error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Pairing registry is unavailable",
                ));
            }
        };
        if sender_locked {
            return Err(error_response(
                StatusCode::FORBIDDEN,
                "Sender is temporarily locked out after too many failed pairing attempts",
            ));
        }
        if !claim_webhook_or_duplicate(state, platform, event_id).await? {
            return Ok((StatusCode::OK, json!({ "duplicate": true })));
        }
        let mut claim_guard = WebhookClaimGuard::new(Arc::clone(&state.store), platform, event_id);
        let pair_attempt = state
            .pairing
            .lock()
            .ok()
            .map(|mut gate| gate.pair(platform, sender_id, &code));
        let Some(pair_outcome) = pair_attempt else {
            return Err(release_webhook_claim(
                state,
                &mut claim_guard,
                error_response_with_secrets(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Pairing registry is unavailable",
                    state.secrets(),
                ),
            )
            .await);
        };
        if let Err(error) =
            finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
        {
            return Err(hermes_error(&error, state.secrets()));
        }
        return match pair_outcome {
            Ok(()) => Ok((StatusCode::OK, json!({ "paired": true }))),
            Err(error) => Err(error_response_with_secrets(
                StatusCode::FORBIDDEN,
                sanitize_hermes_error_message(&error),
                state.secrets(),
            )),
        };
    }
    let qualified_sender = format!("{platform}:{sender_id}");
    let configured_sender = state
        .config
        .allow_from
        .iter()
        .any(|allowed| allowed == &qualified_sender);
    let paired_sender = match state.pairing.lock() {
        Ok(gate) => gate.is_authorized(platform, sender_id),
        Err(_) => {
            return Err(error_response_with_secrets(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Pairing registry is unavailable",
                state.secrets(),
            ));
        }
    };
    if !configured_sender && !paired_sender {
        return Err(error_response_with_secrets(
            StatusCode::FORBIDDEN,
            "Sender is not paired",
            state.secrets(),
        ));
    }
    if !claim_webhook_or_duplicate(state, platform, event_id).await? {
        return Ok((StatusCode::OK, json!({ "duplicate": true })));
    }
    let mut claim_guard = WebhookClaimGuard::new(Arc::clone(&state.store), platform, event_id);
    let session_id = webhook_session(
        platform,
        sender_id,
        message.origin.chat_id.as_deref(),
        message.origin.chat_type.as_deref(),
    );
    match control_action(text) {
        ControlAction::Stop => {
            let outcome = cancel_session_blocking(
                Arc::clone(&state.agent),
                Arc::clone(&state.controls),
                session_id.clone(),
                &CONTROL_DB_SEMAPHORE,
            )
            .await;
            if let Err(error) =
                finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            return match outcome {
                Ok(cancelled) => Ok((
                    StatusCode::OK,
                    json!({ "session_id": session_id, "cancelled": cancelled }),
                )),
                Err(error) => Err(hermes_error(&error, state.secrets())),
            };
        }
        _ if shutdown_requested(state.shutdown.as_ref()) => {
            return Err(release_webhook_claim(
                state,
                &mut claim_guard,
                error_response_with_secrets(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Gateway is shutting down",
                    state.secrets(),
                ),
            )
            .await);
        }
        ControlAction::Approvals(argument) => {
            let config_path = state.agent.hermes_home().map(HermesHome::config_file);
            let actor_allowed = approvals_actor_allowed(
                config_path.as_deref(),
                platform,
                sender_id,
                configured_sender,
                message.origin.chat_type.as_deref(),
                message.origin.chat_id.as_deref(),
            );
            if !actor_allowed {
                if let Err(error) =
                    finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed)
                        .await
                {
                    return Err(hermes_error(&error, state.secrets()));
                }
                return Ok((
                    StatusCode::FORBIDDEN,
                    json!({
                        "accepted": false,
                        "error": "Only gateway admins in private chats may change approval state"
                    }),
                ));
            }
            let (accepted, reply) =
                approvals_command_reply(state.agent.as_ref(), &session_id, &argument);
            if let Err(error) =
                finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            return Ok((
                StatusCode::OK,
                json!({
                    "accepted": accepted,
                    "message": reply,
                    "session_id": session_id,
                }),
            ));
        }
        ControlAction::Approve(choice) => {
            let response =
                state
                    .approval_broker
                    .as_ref()
                    .map_or(ApprovalResponse::NotFound, |broker| {
                        broker.respond_for_session_settled_by_actor(
                            session_id.as_str(),
                            session_id.as_str(),
                            choice,
                            Some(sender_id),
                        )
                    });
            let actor_denied = matches!(&response, ApprovalResponse::ActorDenied);
            let effective = response.into_settled();
            let resolved = !actor_denied
                && (effective.is_some()
                    || state.agent.respond_approval(session_id.as_str(), choice));
            if let Err(error) =
                finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            if actor_denied {
                return Ok((
                    StatusCode::FORBIDDEN,
                    json!({
                        "accepted": false,
                        "resolved": false,
                        "error": "Only configured approvers may answer this approval"
                    }),
                ));
            }
            return Ok((
                StatusCode::OK,
                json!({ "accepted": true, "resolved": resolved, "effective": effective }),
            ));
        }
        ControlAction::ApproveAll(choice) => {
            let response =
                state
                    .approval_broker
                    .as_ref()
                    .map_or(ApprovalResponse::NotFound, |broker| {
                        broker.respond_all_for_session_by_actor(
                            session_id.as_str(),
                            choice,
                            Some(sender_id),
                        )
                    });
            let actor_denied = matches!(&response, ApprovalResponse::ActorDenied);
            let effective = response.into_settled().unwrap_or_default();
            let resolved = !actor_denied
                && (!effective.is_empty()
                    || state.agent.respond_approval(session_id.as_str(), choice));
            if let Err(error) =
                finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
            {
                return Err(hermes_error(&error, state.secrets()));
            }
            if actor_denied {
                return Ok((
                    StatusCode::FORBIDDEN,
                    json!({
                        "accepted": false,
                        "resolved": false,
                        "settled": 0,
                        "error": "Only configured approvers may answer this approval"
                    }),
                ));
            }
            return Ok((
                StatusCode::OK,
                json!({
                    "accepted": true,
                    "resolved": resolved,
                    "settled": effective.len(),
                    "effective": effective
                }),
            ));
        }
        ControlAction::Pair(_) | ControlAction::None => {}
    }
    if text.trim().is_empty() {
        if let Err(error) =
            finish_webhook_attempt(state, &mut claim_guard, WebhookEventStatus::Completed).await
        {
            return Err(hermes_error(&error, state.secrets()));
        }
        return Ok((StatusCode::ACCEPTED, json!({ "accepted": true })));
    }
    let Ok(_turn_permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
        return Err(release_webhook_claim(
            state,
            &mut claim_guard,
            error_response_with_secrets(
                StatusCode::TOO_MANY_REQUESTS,
                "Too many concurrent turns",
                state.secrets(),
            ),
        )
        .await);
    };
    if let Err(error) = ensure_session_for_agent(state, &session_id, platform, "hermes").await {
        return Err(release_webhook_claim(
            state,
            &mut claim_guard,
            hermes_error(&error, state.secrets()),
        )
        .await);
    }
    record_webhook_session_origin(state, &session_id, &message.origin).await;
    let prebooked = match state.controls.begin(session_id.clone()) {
        Ok(pair) => pair,
        Err(error) => {
            let response = if matches!(error, HermesError::Cancelled(_))
                && shutdown_requested(state.shutdown.as_ref())
            {
                error_response_with_secrets(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Gateway is shutting down",
                    state.secrets(),
                )
            } else {
                hermes_error(&error, state.secrets())
            };
            return Err(release_webhook_claim(state, &mut claim_guard, response).await);
        }
    };
    if shutdown_requested(state.shutdown.as_ref()) || *prebooked.0.borrow() {
        drop(prebooked);
        return Err(release_webhook_claim(
            state,
            &mut claim_guard,
            error_response_with_secrets(
                StatusCode::SERVICE_UNAVAILABLE,
                "Gateway is shutting down",
                state.secrets(),
            ),
        )
        .await);
    }
    // Pin the chat kind this payload actually reported for the duration of the
    // turn. A platform that omits it leaves the audience unidentified, which
    // withholds permanent grants when the shared-chat policy is narrowed. The
    // guard clears the pin on every exit path.
    let audience = message
        .chat_type
        .as_deref()
        .map_or_else(ApprovalAudience::default, |chat_type| {
            ApprovalAudience::for_chat_type(chat_type).with_requester(sender_id, None)
        });
    let _audience_pin =
        ApprovalAudiencePin::new(Arc::clone(&state.agent), session_id.clone(), audience);
    let result = run_controlled_turn_prebooked_with_broker(
        state.agent.clone(),
        state.controls.clone(),
        state.approval_broker.clone(),
        session_id,
        text.to_owned(),
        None,
        prebooked,
    )
    .await;
    let event_status = if result.is_ok() {
        WebhookEventStatus::Completed
    } else {
        WebhookEventStatus::Failed
    };
    if let Err(error) = finish_webhook_attempt(state, &mut claim_guard, event_status).await {
        return Err(hermes_error(&error, state.secrets()));
    }
    match result {
        Ok(output) => Ok((
            StatusCode::OK,
            json!({ "response": output.content, "usage": output.usage }),
        )),
        Err(error) => Err(hermes_error(&error, state.secrets())),
    }
}

async fn record_webhook_session_origin(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
    origin: &SessionOrigin,
) {
    let store = Arc::clone(&state.store);
    let session_id = session_id.clone();
    let origin = origin.clone();
    if let Err(error) = run_blocking_storage(&state.storage_permits, move || {
        store.set_session_origin(&session_id, &origin).map(|_| ())
    })
    .await
    {
        tracing::warn!(
            error = %sanitize_hermes_error_message(&error),
            "failed to record webhook session origin"
        );
    }
}

fn optional_single_header<'a>(
    headers: &'a HeaderMap,
    name: &'static str,
) -> Result<Option<&'a str>, Response> {
    let mut values = headers.get_all(name).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            format!("Duplicate {name} header"),
        ));
    }
    first.to_str().map(Some).map_err(|_| {
        error_response(
            StatusCode::BAD_REQUEST,
            format!("Invalid non-UTF-8 {name} header"),
        )
    })
}

fn is_valid_webhook_event_id(event_id: &str) -> bool {
    !event_id.trim().is_empty() && event_id.len() <= 256 && !event_id.chars().any(char::is_control)
}

async fn claim_webhook_or_duplicate(
    state: &RuntimeState,
    platform: &str,
    event_id: &str,
) -> Result<bool, Response> {
    let store = Arc::clone(&state.store);
    let platform = platform.to_owned();
    let event_id = event_id.to_owned();
    match run_blocking_storage(&state.storage_permits, move || {
        store.claim_webhook_event(
            &platform,
            &event_id,
            OffsetDateTime::now_utc().unix_timestamp(),
            7 * 24 * 60 * 60,
        )
    })
    .await
    {
        Ok(WebhookEventClaim::Claimed) => Ok(true),
        Ok(WebhookEventClaim::Duplicate) => Ok(false),
        Ok(WebhookEventClaim::CapacityExceeded) => Err(error_response_with_secrets(
            StatusCode::SERVICE_UNAVAILABLE,
            "Webhook replay ledger is at capacity",
            state.secrets(),
        )),
        Err(error) => Err(hermes_error(&error, state.secrets())),
    }
}

struct WebhookClaimGuard {
    store: Arc<StateStore>,
    platform: String,
    event_id: String,
    armed: bool,
}

impl WebhookClaimGuard {
    fn new(store: Arc<StateStore>, platform: &str, event_id: &str) -> Self {
        Self {
            store,
            platform: platform.to_owned(),
            event_id: event_id.to_owned(),
            armed: true,
        }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WebhookClaimGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(
                platform = %self.platform,
                event_id = %self.event_id,
                "abandoned webhook claim dropped outside a Tokio runtime; awaiting periodic reclaim"
            );
            return;
        };
        let Ok(permit) = Arc::clone(&WEBHOOK_CLEANUP_SEMAPHORE).try_acquire_owned() else {
            tracing::warn!(
                platform = %self.platform,
                event_id = %self.event_id,
                "webhook claim cleanup pool saturated; awaiting periodic reclaim"
            );
            return;
        };
        let store = Arc::clone(&self.store);
        let platform = std::mem::take(&mut self.platform);
        let event_id = std::mem::take(&mut self.event_id);
        handle.spawn_blocking(move || {
            let _permit = permit;
            if let Err(error) = store.finish_webhook_event(
                &platform,
                &event_id,
                WebhookEventStatus::Failed,
                OffsetDateTime::now_utc().unix_timestamp(),
            ) {
                tracing::warn!(
                    %error,
                    %platform,
                    %event_id,
                    "failed to mark abandoned webhook claim as failed; awaiting periodic reclaim"
                );
            }
        });
    }
}

async fn release_webhook_claim(
    state: &RuntimeState,
    claim_guard: &mut WebhookClaimGuard,
    original_error: Response,
) -> Response {
    let store = Arc::clone(&claim_guard.store);
    let platform = claim_guard.platform.clone();
    let event_id = claim_guard.event_id.clone();
    match run_blocking_storage(&state.storage_permits, move || {
        store.release_webhook_event(&platform, &event_id)
    })
    .await
    {
        Ok(true) => {
            claim_guard.disarm();
            original_error
        }
        Ok(false) => {
            claim_guard.disarm();
            error_response_with_secrets(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Webhook event claim could not be released",
                state.secrets(),
            )
        }
        Err(error) => hermes_error(&error, state.secrets()),
    }
}

async fn finish_webhook_attempt(
    state: &RuntimeState,
    claim_guard: &mut WebhookClaimGuard,
    status: WebhookEventStatus,
) -> HermesResult<()> {
    let store = Arc::clone(&claim_guard.store);
    let platform = claim_guard.platform.clone();
    let event_id = claim_guard.event_id.clone();
    let updated = run_blocking_storage(&state.storage_permits, move || {
        store.finish_webhook_event(
            &platform,
            &event_id,
            status,
            OffsetDateTime::now_utc().unix_timestamp(),
        )
    })
    .await?;
    claim_guard.disarm();
    if updated {
        Ok(())
    } else {
        Err(HermesError::Storage(
            "webhook event claim is no longer processing".to_owned(),
        ))
    }
}

fn verify_whatsapp_hub_signature(secret: &[u8], body: &[u8], header: &str) -> bool {
    let trimmed = header.trim();
    if trimmed.len() < 7 || !trimmed[..7].eq_ignore_ascii_case("sha256=") {
        return false;
    }
    let Ok(provided) = hex::decode(&trimmed[7..]) else {
        return false;
    };
    let Ok(mut mac) = HmacSha256::new_from_slice(secret) else {
        return false;
    };
    mac.update(body);
    let expected = mac.finalize().into_bytes();
    Redactor::constant_time_eq(&expected, &provided)
}

fn extract_whatsapp_cloud_messages(
    payload: &Value,
    expected_phone_number_id: Option<&str>,
) -> Option<Vec<WebhookMessage>> {
    let entries = payload.get("entry")?.as_array()?;
    let mut messages = Vec::new();
    for entry in entries {
        let Some(changes) = entry.get("changes").and_then(Value::as_array) else {
            continue;
        };
        for change in changes {
            let Some(value) = change.get("value") else {
                continue;
            };
            if let Some(expected) = expected_phone_number_id {
                let reporting = value
                    .pointer("/metadata/phone_number_id")
                    .and_then(Value::as_str)
                    .map(str::trim);
                if reporting != Some(expected) {
                    continue;
                }
            }
            let Some(items) = value.get("messages").and_then(Value::as_array) else {
                continue;
            };
            for item in items {
                let Some(text) = item.pointer("/text/body").and_then(Value::as_str) else {
                    continue;
                };
                messages.push(WebhookMessage {
                    origin: SessionOrigin {
                        user_id: valid_webhook_sender_value(item.get("from")),
                        chat_id: valid_webhook_sender_value(item.get("from")),
                        chat_type: Some("dm".to_owned()),
                    },
                    event_id: webhook_event_id_value(
                        item.get("id").or_else(|| item.get("event_id")),
                    ),
                    text: text.to_owned(),
                    chat_type: webhook_chat_type("whatsapp", item),
                });
                if messages.len() > MAX_WEBHOOK_BATCH_MESSAGES {
                    return Some(messages);
                }
            }
        }
    }
    Some(messages)
}

fn extract_msgraph_messages(
    items: &[Value],
    expected_tenant_id: Option<&str>,
) -> Vec<WebhookMessage> {
    let mut messages = Vec::new();
    for item in items {
        if let Some(expected) = expected_tenant_id {
            let reporting = item.get("tenantId").and_then(Value::as_str).map(str::trim);
            if !reporting.is_some_and(|tenant| tenant.eq_ignore_ascii_case(expected)) {
                continue;
            }
        }
        let resource = item.get("resourceData").unwrap_or(item);
        let Some(text) = resource
            .pointer("/body/content")
            .or_else(|| resource.get("content"))
            .or_else(|| item.get("text"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        messages.push(WebhookMessage {
            origin: SessionOrigin {
                user_id: valid_webhook_sender_value(
                    resource
                        .pointer("/from/user/id")
                        .or_else(|| resource.pointer("/from/id"))
                        .or_else(|| resource.get("senderId"))
                        .or_else(|| item.get("sender_id")),
                ),
                chat_id: valid_webhook_sender_value(
                    resource
                        .get("chatId")
                        .or_else(|| resource.get("conversationId"))
                        .or_else(|| item.get("chat_id")),
                ),
                chat_type: resource
                    .get("chatType")
                    .or_else(|| resource.get("chat_type"))
                    .or_else(|| item.get("chatType"))
                    .and_then(Value::as_str)
                    .and_then(|kind| webhook_chat_kind(Some(kind)))
                    .map(str::to_owned),
            },
            event_id: webhook_event_id_value(
                resource
                    .get("id")
                    .or_else(|| item.get("id"))
                    .or_else(|| item.get("eventId"))
                    .or_else(|| item.get("event_id")),
            ),
            text: text.to_owned(),
            chat_type: webhook_chat_type("msgraph", resource),
        });
        if messages.len() > MAX_WEBHOOK_BATCH_MESSAGES {
            break;
        }
    }
    messages
}

fn webhook_payload_event_id(platform: &str, payload: &Value) -> Option<String> {
    let value = match platform {
        "telegram" => payload
            .get("update_id")
            .or_else(|| payload.pointer("/message/message_id")),
        "discord" => payload.get("id").or_else(|| payload.get("event_id")),
        "slack" => payload
            .get("event_id")
            .or_else(|| payload.pointer("/event/client_msg_id"))
            .or_else(|| payload.pointer("/event/ts")),
        "whatsapp" => payload
            .pointer("/entry/0/changes/0/value/messages/0/id")
            .or_else(|| payload.get("event_id"))
            .or_else(|| payload.get("id")),
        "msgraph" => payload
            .pointer("/value/0/resourceData/id")
            .or_else(|| payload.pointer("/value/0/id"))
            .or_else(|| payload.get("event_id"))
            .or_else(|| payload.get("id")),
        _ => payload
            .get("event_id")
            .or_else(|| payload.get("eventId"))
            .or_else(|| payload.get("id")),
    };
    webhook_event_id_value(value)
}

fn webhook_event_id_value(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(id) => Some(id.clone()),
        Value::Number(id) => Some(id.to_string()),
        _ => None,
    }
}

fn valid_webhook_sender_value(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(id) if !id.trim().is_empty() => Some(id.clone()),
        Value::Number(id) => Some(id.to_string()),
        _ => None,
    }
    .filter(|id| id.len() <= 128 && !id.chars().any(char::is_control))
}

pub(crate) fn verify_webhook_signature(secret: &[u8], body: &[u8], signature: &str) -> bool {
    let Ok(mut mac) = HmacSha256::new_from_slice(secret) else {
        return false;
    };
    mac.update(body);
    let expected = mac.finalize().into_bytes();
    let supplied = signature
        .strip_prefix("sha256=")
        .unwrap_or(signature)
        .trim();
    if let Ok(decoded) = hex::decode(supplied) {
        return Redactor::constant_time_eq(&expected, &decoded);
    }
    base64::engine::general_purpose::STANDARD
        .decode(supplied)
        .is_ok_and(|decoded| Redactor::constant_time_eq(&expected, &decoded))
}

fn webhook_sender(platform: &str, payload: &Value) -> Option<String> {
    let value = match platform {
        "telegram" => payload
            .pointer("/message/from/id")
            .or_else(|| payload.pointer("/callback_query/from/id")),
        "discord" => payload
            .pointer("/author/id")
            .or_else(|| payload.pointer("/member/user/id")),
        "slack" => payload
            .pointer("/event/user")
            .or_else(|| payload.get("user_id")),
        "whatsapp" => payload
            .pointer("/entry/0/changes/0/value/messages/0/from")
            .or_else(|| payload.get("sender_id")),
        "msgraph" => payload
            .pointer("/value/0/resourceData/from/user/id")
            .or_else(|| payload.get("sender_id")),
        _ => payload.get("sender_id").or_else(|| payload.get("user_id")),
    };
    valid_webhook_sender_value(value)
}

/// Normalize a platform chat kind to the vocabulary used for audience gating.
///
/// Unknown or malformed values return `None`, which the approval policy treats
/// as an unidentified (and therefore fail-closed) chat.
fn normalized_webhook_chat_type(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty()
        || trimmed.len() > 32
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return None;
    }
    let lowered = trimmed.to_ascii_lowercase();
    Some(match lowered.as_str() {
        "dm" | "im" | "direct" | "private" | "oneonone" | "one_on_one" => "private".to_owned(),
        other => other.to_owned(),
    })
}

/// Extract the chat kind a webhook payload actually reports, when it has one.
///
/// Platforms whose payloads do not identify group versus direct chats return
/// `None`, so the approval policy withholds permanent grants whenever
/// `shared_chat_always` is disabled instead of assuming a private chat.
fn webhook_chat_type(platform: &str, payload: &Value) -> Option<String> {
    let raw = match platform {
        "telegram" => payload
            .pointer("/message/chat/type")
            .or_else(|| payload.pointer("/callback_query/message/chat/type"))
            .and_then(Value::as_str),
        "discord" => {
            if payload.get("guild_id").is_some() {
                return Some("group".to_owned());
            }
            return payload
                .pointer("/channel/type")
                .and_then(Value::as_u64)
                .map(|kind| {
                    if kind == 1 {
                        "private".to_owned()
                    } else {
                        "group".to_owned()
                    }
                });
        }
        "slack" => {
            if let Some(kind) = payload
                .pointer("/event/channel_type")
                .and_then(Value::as_str)
                .and_then(normalized_webhook_chat_type)
            {
                return Some(kind);
            }
            if payload.pointer("/event/team").is_some() || payload.get("team_id").is_some() {
                return Some("group".to_owned());
            }
            return None;
        }
        "msgraph" => payload
            .pointer("/value/0/resourceData/chatType")
            .or_else(|| payload.get("chatType"))
            .and_then(Value::as_str),
        _ => payload.get("chat_type").and_then(Value::as_str),
    }?;
    normalized_webhook_chat_type(raw)
}

fn webhook_chat_kind(raw: Option<&str>) -> Option<&'static str> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "dm" | "private" | "im" | "direct" | "oneonone" => Some("dm"),
        "group" | "supergroup" | "channel" | "mpim" | "guild" | "meeting" => Some("group"),
        _ => None,
    }
}

fn webhook_origin(platform: &str, payload: &Value) -> SessionOrigin {
    let user_id = webhook_sender(platform, payload);
    let chat_value = match platform {
        "telegram" => payload.pointer("/message/chat/id"),
        "discord" => payload.get("channel_id"),
        "slack" => payload.pointer("/event/channel").or_else(|| {
            payload
                .get("channel_id")
                .or_else(|| payload.get("channel"))
                .or_else(|| payload.get("chat_id"))
        }),
        "whatsapp" => payload
            .pointer("/entry/0/changes/0/value/messages/0/from")
            .or_else(|| payload.get("sender_id")),
        "msgraph" => payload
            .pointer("/value/0/resourceData/chatId")
            .or_else(|| payload.pointer("/resourceData/chatId"))
            .or_else(|| payload.get("chat_id")),
        _ => payload
            .get("chat_id")
            .or_else(|| payload.get("channel_id"))
            .or_else(|| payload.get("channel")),
    };
    let chat_id = valid_webhook_sender_value(chat_value).or_else(|| {
        if platform == "whatsapp" {
            user_id.clone()
        } else {
            None
        }
    });
    let chat_type_value = match platform {
        "telegram" => payload.pointer("/message/chat/type"),
        "slack" => payload
            .pointer("/event/channel_type")
            .or_else(|| payload.pointer("/event/chat_type"))
            .or_else(|| payload.get("channel_type"))
            .or_else(|| payload.get("chat_type")),
        "msgraph" => payload
            .pointer("/value/0/resourceData/chatType")
            .or_else(|| payload.pointer("/resourceData/chatType"))
            .or_else(|| payload.get("chatType"))
            .or_else(|| payload.get("chat_type")),
        _ => payload
            .get("chat_type")
            .or_else(|| payload.get("channel_type")),
    };
    let chat_type = match chat_type_value {
        Some(value) => value
            .as_str()
            .and_then(|kind| webhook_chat_kind(Some(kind)))
            .map(str::to_owned),
        None if platform == "whatsapp" && chat_id.is_some() => Some("dm".to_owned()),
        None if platform == "slack" => chat_id.as_deref().and_then(|channel| {
            if channel.starts_with('D') {
                Some("dm".to_owned())
            } else if channel.starts_with('C') || channel.starts_with('G') {
                Some("group".to_owned())
            } else {
                None
            }
        }),
        None => None,
    };
    SessionOrigin {
        user_id,
        chat_id,
        chat_type,
    }
}

fn webhook_text(payload: &Value) -> Option<String> {
    payload
        .get("text")
        .or_else(|| payload.pointer("/message/text"))
        .or_else(|| payload.get("content"))
        .or_else(|| payload.pointer("/event/text"))
        .or_else(|| payload.pointer("/entry/0/changes/0/value/messages/0/text/body"))
        .or_else(|| payload.pointer("/value/0/resourceData/body/content"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

fn webhook_session(
    platform: &str,
    sender_id: &str,
    chat_id: Option<&str>,
    chat_type: Option<&str>,
) -> SessionId {
    // Direct messages keep their historical per-sender ID. Every shared
    // non-DM chat (including a chat whose kind was not supplied) is isolated
    // per `(platform, chat_id, sender_id)` so one sender's DM and group turns
    // can never share a stored origin row.
    let shared_chat_id = chat_id.map(str::trim).filter(|id| !id.is_empty());
    let is_dm = chat_type.is_some_and(|kind| kind.trim().eq_ignore_ascii_case("dm"));
    let digest = match shared_chat_id {
        Some(chat_id) if !is_dm => {
            Sha256::digest(format!("{platform}:{chat_id}:{sender_id}").as_bytes())
        }
        _ => Sha256::digest(format!("{platform}:{sender_id}").as_bytes()),
    };
    SessionId(format!("webhook-{}", hex::encode(digest)[..32].to_owned()))
}

pub(crate) fn valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.eq_ignore_ascii_case("current")
        && id.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
}

fn is_session_exists_error(error: &HermesError) -> bool {
    match error {
        HermesError::Conflict(_) => true,
        HermesError::Storage(message) => {
            let lower = message.to_ascii_lowercase();
            lower.contains("unique constraint failed")
                || lower.contains("primary key constraint failed")
                || lower.contains("already exists")
        }
        _ => false,
    }
}

pub(crate) async fn ensure_session_for_agent(
    state: &RuntimeState,
    id: &SessionId,
    platform: &str,
    model: &str,
) -> HermesResult<SessionMetadata> {
    let agent = Arc::clone(&state.agent);
    let store = Arc::clone(&state.store);
    let id_owned = id.clone();
    let platform_owned = platform.to_owned();
    let model_owned = model.to_owned();
    if !agent.uses_blocking_create_session() {
        let create_result = agent.create_session(id, platform).await;
        return run_blocking_storage(&state.storage_permits, move || match create_result {
            Ok(()) => ensure_session(&store, &id_owned, &platform_owned, &model_owned),
            Err(error) if is_session_exists_error(&error) => {
                store.get_session(&id_owned)?.ok_or(error)
            }
            Err(error) => Err(error),
        })
        .await;
    }
    run_blocking_storage(&state.storage_permits, move || {
        match agent.create_session_sync(&id_owned, &platform_owned) {
            Ok(()) => ensure_session(&store, &id_owned, &platform_owned, &model_owned),
            Err(error) if is_session_exists_error(&error) => {
                store.get_session(&id_owned)?.ok_or(error)
            }
            Err(error) => Err(error),
        }
    })
    .await
}

fn ensure_session(
    store: &StateStore,
    id: &SessionId,
    platform: &str,
    model: &str,
) -> HermesResult<SessionMetadata> {
    let now = OffsetDateTime::now_utc();
    let metadata = SessionMetadata {
        id: id.clone(),
        title: format!("{platform} session"),
        platform: platform.to_owned(),
        provider: "gateway".to_owned(),
        model: model.to_owned(),
        cwd: "/".to_owned(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
    };
    let initial_message = Some(Message::system("You are Hermes, a helpful AI assistant."));
    store
        .ensure_session_atomic(&metadata, initial_message.as_ref())
        .map(|(metadata, _)| metadata)
}

pub(crate) fn sanitize_hermes_error_message(error: &HermesError) -> String {
    match error {
        HermesError::Storage(_) => "Internal storage error".to_owned(),
        HermesError::Io(_) => "Internal I/O error".to_owned(),
        HermesError::Serialization(_) => "Internal serialization error".to_owned(),
        HermesError::Config(_) => "Internal configuration error".to_owned(),
        _ => error.to_string(),
    }
}

pub(crate) fn hermes_error(error: &HermesError, secrets: Option<&SecretScope>) -> Response {
    let status = match error {
        HermesError::Validation(_) | HermesError::Protocol(_) => StatusCode::BAD_REQUEST,
        HermesError::NotFound(_) => StatusCode::NOT_FOUND,
        HermesError::Security(_) => StatusCode::FORBIDDEN,
        HermesError::Cancelled(_) | HermesError::Conflict(_) => StatusCode::CONFLICT,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    error_response_with_secrets(status, sanitize_hermes_error_message(error), secrets)
}

fn error_response_with_secrets(
    status: StatusCode,
    message: impl Into<String>,
    secrets: Option<&SecretScope>,
) -> Response {
    let message = Redactor::redact_text(&message.into(), secrets);
    (
        status,
        axum::Json(json!({ "error": { "message": message } })),
    )
        .into_response()
}

pub(crate) fn error_response(status: StatusCode, message: impl Into<String>) -> Response {
    error_response_with_secrets(status, message, None)
}

/// Listen on the configured gateway address until `shutdown` becomes true.
///
/// Binding a non-loopback address without a bearer token fails closed unless
/// `HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1` is explicitly set.
///
/// # Errors
///
/// Returns an error if the bind address is invalid, an unauthenticated
/// non-loopback bind is refused, the listener cannot bind, or the HTTP server
/// fails.
pub async fn serve(state: Arc<GatewayState>, shutdown: watch::Receiver<bool>) -> HermesResult<()> {
    serve_with_home(state, None, shutdown).await
}

/// Bind and serve the HTTP and WebSocket gateway with an optional explicit
/// `HERMES_HOME` root used by the dashboard `.managed` write guard.
///
/// When `hermes_home` is `None`, dashboard mutating endpoints fail closed with
/// `409 Conflict` instead of reading ambient `HERMES_HOME`.
pub async fn serve_with_home(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    serve_with_session_mode(state, hermes_home, shutdown, false, None).await
}

/// Bind and serve the gateway with the opt-in A2A adapter mounted alongside
/// the normal HTTP and WebSocket routes.
pub async fn serve_with_home_and_a2a(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
    a2a: crate::a2a::A2ARuntimeConfig,
) -> HermesResult<()> {
    serve_with_session_mode(state, hermes_home, shutdown, false, Some(a2a)).await
}

/// Bind and serve the HTTP and WebSocket gateway with strict `session.create`
/// parameter validation.
///
/// See [`build_router_strict_session_create`] for the strict-mode contract.
pub async fn serve_strict_session_create(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    serve_with_session_mode(state, hermes_home, shutdown, true, None).await
}

async fn serve_with_session_mode(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: watch::Receiver<bool>,
    strict_session_create: bool,
    a2a: Option<crate::a2a::A2ARuntimeConfig>,
) -> HermesResult<()> {
    let ip: IpAddr = state.config.bind.parse().map_err(|error| {
        HermesError::Config(format!(
            "invalid gateway bind address '{}': {error}",
            state.config.bind
        ))
    })?;
    if !ip.is_loopback() && normalize_secret(state.bearer_token.clone()).is_none() {
        let explicitly_allowed =
            std::env::var("HERMES_GATEWAY_ALLOW_UNAUTHENTICATED").is_ok_and(|value| value == "1");
        if !explicitly_allowed {
            return Err(HermesError::Security(format!(
                "refusing unauthenticated non-loopback gateway bind on {ip}; configure a bearer token or set HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1"
            )));
        }
    }
    if *shutdown.borrow() {
        return Ok(());
    }
    let address = SocketAddr::new(ip, state.config.port);
    let listener = TcpListener::bind(address).await?;
    tracing::info!(%address, "Hermes gateway listening");
    let runtime = runtime_from_gateway(
        &state,
        hermes_home,
        Some(shutdown.clone()),
        strict_session_create,
    );
    serve_runtime(listener, runtime, shutdown, a2a).await
}

fn reclaim_all_stale_webhook_events(store: &StateStore, lease_secs: i64) -> HermesResult<usize> {
    let now_secs = OffsetDateTime::now_utc().unix_timestamp();
    let mut total = 0_usize;
    loop {
        let reclaimed = store.reclaim_stale_processing_webhook_events(now_secs, lease_secs)?;
        total = total.saturating_add(reclaimed);
        if reclaimed < WEBHOOK_RECLAIM_BATCH_LIMIT {
            return Ok(total);
        }
    }
}

fn spawn_webhook_reclaim_task(
    store: Arc<StateStore>,
    interval: Duration,
    lease_secs: i64,
    mut shutdown: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;
        loop {
            tokio::select! {
                () = wait_for_shutdown(&mut shutdown) => break,
                _ = ticker.tick() => {
                    let store = Arc::clone(&store);
                    match tokio::task::spawn_blocking(move || {
                        reclaim_all_stale_webhook_events(&store, lease_secs)
                    })
                    .await
                    {
                        Ok(Ok(reclaimed)) if reclaimed > 0 => {
                            tracing::warn!(reclaimed, "reclaimed stale processing webhook events");
                        }
                        Ok(Ok(_)) => {}
                        Ok(Err(error)) => {
                            tracing::warn!(%error, "failed periodic webhook reclaim sweep");
                        }
                        Err(error) => {
                            tracing::warn!(%error, "periodic webhook reclaim task aborted");
                        }
                    }
                }
            }
        }
    })
}

fn spawn_detached_prune_task(
    store: Arc<StateStore>,
    interval: Duration,
    retention_secs: i64,
    mut shutdown: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        ticker.tick().await;
        loop {
            let shutdown_check = shutdown.clone();
            tokio::select! {
                () = wait_for_shutdown(&mut shutdown) => break,
                _ = ticker.tick() => {
                    if *shutdown_check.borrow() {
                        break;
                    }
                    let store = Arc::clone(&store);
                    let shutdown_for_prune = shutdown_check.clone();
                    let result = tokio::task::spawn_blocking(move || {
                        if *shutdown_for_prune.borrow() {
                            return Ok(0_usize);
                        }
                        let cutoff = OffsetDateTime::now_utc()
                            .unix_timestamp()
                            .saturating_sub(retention_secs);
                        store.prune_detached_results_before(cutoff)
                    })
                    .await;
                    match result {
                        Ok(Ok(pruned)) if pruned > 0 => {
                            tracing::info!(pruned, "pruned expired detached results");
                        }
                        Ok(Ok(_)) => {}
                        Ok(Err(error)) => {
                            tracing::warn!(%error, "failed periodic detached-result prune sweep");
                        }
                        Err(error) => {
                            tracing::warn!(%error, "periodic detached-result prune task aborted");
                        }
                    }
                    if *shutdown_check.borrow() {
                        break;
                    }
                }
            }
        }
    })
}

async fn serve_runtime(
    listener: TcpListener,
    runtime: Arc<RuntimeState>,
    mut shutdown: watch::Receiver<bool>,
    a2a: Option<crate::a2a::A2ARuntimeConfig>,
) -> HermesResult<()> {
    let reclaimed = {
        let store = Arc::clone(&runtime.store);
        run_blocking_storage(&runtime.storage_permits, move || {
            reclaim_all_stale_webhook_events(&store, WEBHOOK_PROCESSING_LEASE_SECS)
        })
        .await?
    };
    if reclaimed > 0 {
        tracing::warn!(reclaimed, "reclaimed stale processing webhook events");
    }
    let pruned = {
        let store = Arc::clone(&runtime.store);
        let now_secs = OffsetDateTime::now_utc().unix_timestamp();
        let cutoff = now_secs.saturating_sub(DETACHED_RESULT_RETENTION_SECS);
        run_blocking_storage(&runtime.storage_permits, move || {
            store.prune_detached_results_before(cutoff)
        })
        .await?
    };
    if pruned > 0 {
        tracing::info!(pruned, "pruned expired detached results at startup");
    }
    let mut reclaim_task = spawn_webhook_reclaim_task(
        Arc::clone(&runtime.store),
        WEBHOOK_RECLAIM_INTERVAL,
        WEBHOOK_PROCESSING_LEASE_SECS,
        shutdown.clone(),
    );
    let mut prune_task = spawn_detached_prune_task(
        Arc::clone(&runtime.store),
        DETACHED_PRUNE_INTERVAL,
        DETACHED_RESULT_RETENTION_SECS,
        shutdown.clone(),
    );
    let controls = Arc::clone(&runtime.controls);
    let router = match a2a {
        Some(a2a) => router_from_runtime_with_a2a(runtime, a2a),
        None => router_from_runtime(runtime),
    };
    let serve_result = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            wait_for_shutdown(&mut shutdown).await;
            controls.begin_shutdown();
        })
        .await;
    if serve_result.is_ok() {
        for task in [&mut reclaim_task, &mut prune_task] {
            if tokio::time::timeout(Duration::from_secs(1), &mut *task)
                .await
                .is_err()
            {
                task.abort();
            }
        }
    } else {
        reclaim_task.abort();
        prune_task.abort();
    }
    serve_result?;
    Ok(())
}

pub(crate) fn shutdown_requested(shutdown: Option<&watch::Receiver<bool>>) -> bool {
    let Some(receiver) = shutdown else {
        return false;
    };
    let mut probe = receiver.clone();
    *probe.borrow_and_update() || probe.has_changed().is_err()
}

async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    loop {
        if *shutdown.borrow_and_update() {
            break;
        }
        if shutdown.changed().await.is_err() {
            break;
        }
    }
}

async fn wait_for_optional_shutdown(shutdown: &mut Option<watch::Receiver<bool>>) {
    match shutdown.as_mut() {
        Some(receiver) => wait_for_shutdown(receiver).await,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
pub(crate) struct TestRouterOptions {
    pub(crate) bearer_token: Option<Zeroizing<String>>,
    pub(crate) webhook_secret: Option<Zeroizing<String>>,
    pub(crate) whatsapp_app_secret: Option<Zeroizing<String>>,
    pub(crate) whatsapp_verify_token: Option<Zeroizing<String>>,
    pub(crate) msgraph_client_state: Option<Zeroizing<String>>,
    pub(crate) approval_broker: Option<Arc<GatewayApprovalBroker>>,
    pub(crate) telegram_health: Option<Arc<TelegramPollerHealth>>,
    pub(crate) gateway_platforms: Map<String, Value>,
    pub(crate) configured_platforms: Option<HashSet<String>>,
    pub(crate) gateway_running: bool,
    pub(crate) gateway_state: Option<String>,
    pub(crate) web_dist_dir: Option<PathBuf>,
    pub(crate) hermes_home: Option<PathBuf>,
    pub(crate) workspace_root: Option<PathBuf>,
    pub(crate) store: Option<Arc<StateStore>>,
    pub(crate) config: GatewayConfig,
    pub(crate) ws_auth_timeout: Duration,
    pub(crate) max_concurrent_turns_global: usize,
    pub(crate) max_concurrent_turns_per_conn: usize,
    pub(crate) max_concurrent_ws_controls_global: usize,
    pub(crate) max_concurrent_ws_controls_per_conn: usize,
    pub(crate) max_ws_connections_total: usize,
    pub(crate) max_ws_connections_preauth: usize,
    pub(crate) ws_outgoing_capacity: usize,
    pub(crate) sse_output_capacity: usize,
    pub(crate) stream_send_timeout: Duration,
    pub(crate) strict_session_create: bool,
    pub(crate) shutdown: Option<watch::Receiver<bool>>,
    pub(crate) ws_read_hook: Option<Arc<WsReadHook>>,
}

#[cfg(test)]
impl Default for TestRouterOptions {
    fn default() -> Self {
        Self {
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            approval_broker: None,
            telegram_health: None,
            gateway_platforms: Map::new(),
            configured_platforms: None,
            gateway_running: true,
            gateway_state: Some("running".to_owned()),
            web_dist_dir: None,
            hermes_home: None,
            workspace_root: None,
            store: None,
            config: GatewayConfig::default(),
            ws_auth_timeout: WS_AUTH_TIMEOUT,
            max_concurrent_turns_global: MAX_CONCURRENT_TURNS_GLOBAL,
            max_concurrent_turns_per_conn: MAX_CONCURRENT_TURNS_PER_CONN,
            max_concurrent_ws_controls_global: MAX_CONCURRENT_WS_CONTROLS_GLOBAL,
            max_concurrent_ws_controls_per_conn: MAX_CONCURRENT_WS_CONTROLS_PER_CONN,
            max_ws_connections_total: MAX_WS_CONNECTIONS_TOTAL,
            max_ws_connections_preauth: MAX_WS_CONNECTIONS_PREAUTH,
            ws_outgoing_capacity: WS_OUTGOING_CHANNEL_CAPACITY,
            sse_output_capacity: SSE_OUTPUT_CHANNEL_CAPACITY,
            stream_send_timeout: STREAM_SEND_TIMEOUT,
            strict_session_create: false,
            shutdown: None,
            ws_read_hook: None,
        }
    }
}

#[cfg(test)]
pub(crate) fn build_router_for_test(
    agent: Arc<dyn GatewayAgent>,
    pairing: Arc<Mutex<PairingGate>>,
    bearer_token: Option<Zeroizing<String>>,
    webhook_secret: Option<Zeroizing<String>>,
    config: GatewayConfig,
) -> HermesResult<(Router, Arc<StateStore>, Arc<TurnControls>)> {
    build_router_for_test_with_web_dist(agent, pairing, bearer_token, webhook_secret, config, None)
}

#[cfg(test)]
pub(crate) fn build_router_for_test_with_web_dist(
    agent: Arc<dyn GatewayAgent>,
    pairing: Arc<Mutex<PairingGate>>,
    bearer_token: Option<Zeroizing<String>>,
    webhook_secret: Option<Zeroizing<String>>,
    config: GatewayConfig,
    web_dist_dir: Option<PathBuf>,
) -> HermesResult<(Router, Arc<StateStore>, Arc<TurnControls>)> {
    build_router_for_test_with_options(
        agent,
        pairing,
        TestRouterOptions {
            bearer_token,
            webhook_secret,
            web_dist_dir,
            config,
            ..TestRouterOptions::default()
        },
    )
}

#[cfg(test)]
pub(crate) fn build_router_for_test_with_options(
    agent: Arc<dyn GatewayAgent>,
    pairing: Arc<Mutex<PairingGate>>,
    options: TestRouterOptions,
) -> HermesResult<(Router, Arc<StateStore>, Arc<TurnControls>)> {
    let runtime = build_runtime_for_test_with_options(agent, pairing, options)?;
    let store = Arc::clone(&runtime.store);
    let controls = Arc::clone(&runtime.controls);
    Ok((router_from_runtime(runtime), store, controls))
}

#[cfg(test)]
fn build_runtime_for_test_with_options(
    agent: Arc<dyn GatewayAgent>,
    pairing: Arc<Mutex<PairingGate>>,
    options: TestRouterOptions,
) -> HermesResult<Arc<RuntimeState>> {
    let store = match options.store {
        Some(store) => store,
        None => Arc::new(StateStore::open_in_memory()?),
    };
    let cron = Arc::new(CronScheduler::new(
        store.clone(),
        2,
        hermes_cron::MissedRunPolicy::RunOnce,
    )?);
    let controls = Arc::new(TurnControls::default());
    let bearer_token = normalize_secret(options.bearer_token);
    let webhook_secret = normalize_secret(options.webhook_secret);
    let whatsapp_app_secret = normalize_secret(options.whatsapp_app_secret);
    let whatsapp_verify_token = normalize_secret(options.whatsapp_verify_token);
    let msgraph_client_state = normalize_secret(options.msgraph_client_state);
    let redaction_secrets = Arc::new(build_gateway_secret_scope(
        bearer_token.as_ref(),
        webhook_secret.as_ref(),
        whatsapp_app_secret.as_ref(),
        whatsapp_verify_token.as_ref(),
        msgraph_client_state.as_ref(),
    ));
    Ok(Arc::new(RuntimeState {
        agent,
        store: store.clone(),
        cron,
        _coordinator: None,
        pairing,
        bearer_token,
        webhook_secret,
        whatsapp_app_secret,
        whatsapp_verify_token,
        msgraph_client_state,
        redaction_secrets,
        approval_broker: options.approval_broker,
        telegram_health: options.telegram_health,
        gateway_platforms: options.gateway_platforms,
        configured_platforms: options.configured_platforms,
        gateway_running: options.gateway_running,
        gateway_state: options.gateway_state,
        web_dist_dir: options.web_dist_dir,
        hermes_home: options.hermes_home,
        workspace_root: options.workspace_root,
        config: options.config,
        controls: controls.clone(),
        turn_permits: Arc::new(tokio::sync::Semaphore::new(
            options.max_concurrent_turns_global,
        )),
        read_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_READS_GLOBAL)),
        storage_permits: Arc::new(tokio::sync::Semaphore::new(
            MAX_CONCURRENT_STORAGE_OPS_GLOBAL,
        )),
        ws_control_permits: Arc::new(tokio::sync::Semaphore::new(
            options.max_concurrent_ws_controls_global,
        )),
        readyz_probes: Arc::new(tokio::sync::Semaphore::new(READYZ_MAX_CONCURRENT_PROBES)),
        ws_conn_permits: Arc::new(tokio::sync::Semaphore::new(
            options.max_ws_connections_total,
        )),
        ws_preauth_permits: Arc::new(tokio::sync::Semaphore::new(
            options.max_ws_connections_preauth,
        )),
        shutdown: options.shutdown,
        ws_auth_timeout: options.ws_auth_timeout,
        max_concurrent_turns_per_conn: options.max_concurrent_turns_per_conn,
        max_concurrent_ws_controls_per_conn: options.max_concurrent_ws_controls_per_conn,
        ws_outgoing_capacity: options.ws_outgoing_capacity,
        sse_output_capacity: options.sse_output_capacity,
        stream_send_timeout: options.stream_send_timeout,
        strict_session_create: options.strict_session_create,
        active_ws_session_owners: Arc::new(Mutex::new(HashMap::new())),
        ws_read_hook: options.ws_read_hook,
    }))
}

#[cfg(test)]
pub(crate) async fn serve_for_test(
    listener: TcpListener,
    agent: Arc<dyn GatewayAgent>,
    shutdown: watch::Receiver<bool>,
) -> HermesResult<()> {
    let store = Arc::new(StateStore::open_in_memory()?);
    let cron = Arc::new(CronScheduler::new(
        store.clone(),
        2,
        hermes_cron::MissedRunPolicy::RunOnce,
    )?);
    let runtime = Arc::new(RuntimeState {
        agent,
        store,
        cron,
        _coordinator: None,
        pairing: Arc::new(Mutex::new(PairingGate::new(b"serve-test-pairing")?)),
        bearer_token: None,
        webhook_secret: None,
        whatsapp_app_secret: None,
        whatsapp_verify_token: None,
        msgraph_client_state: None,
        redaction_secrets: Arc::new(SecretScope::in_memory()),
        approval_broker: None,
        telegram_health: None,
        gateway_platforms: Map::new(),
        configured_platforms: None,
        gateway_running: true,
        gateway_state: Some("running".to_owned()),
        web_dist_dir: None,
        hermes_home: None,
        workspace_root: None,
        config: GatewayConfig::default(),
        controls: Arc::new(TurnControls::default()),
        turn_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_TURNS_GLOBAL)),
        read_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_READS_GLOBAL)),
        storage_permits: Arc::new(tokio::sync::Semaphore::new(
            MAX_CONCURRENT_STORAGE_OPS_GLOBAL,
        )),
        ws_control_permits: Arc::new(tokio::sync::Semaphore::new(
            MAX_CONCURRENT_WS_CONTROLS_GLOBAL,
        )),
        readyz_probes: Arc::new(tokio::sync::Semaphore::new(READYZ_MAX_CONCURRENT_PROBES)),
        ws_conn_permits: Arc::new(tokio::sync::Semaphore::new(MAX_WS_CONNECTIONS_TOTAL)),
        ws_preauth_permits: Arc::new(tokio::sync::Semaphore::new(MAX_WS_CONNECTIONS_PREAUTH)),
        shutdown: Some(shutdown.clone()),
        ws_auth_timeout: WS_AUTH_TIMEOUT,
        max_concurrent_turns_per_conn: MAX_CONCURRENT_TURNS_PER_CONN,
        max_concurrent_ws_controls_per_conn: MAX_CONCURRENT_WS_CONTROLS_PER_CONN,
        ws_outgoing_capacity: WS_OUTGOING_CHANNEL_CAPACITY,
        sse_output_capacity: SSE_OUTPUT_CHANNEL_CAPACITY,
        stream_send_timeout: STREAM_SEND_TIMEOUT,
        strict_session_create: false,
        active_ws_session_owners: Arc::new(Mutex::new(HashMap::new())),
        ws_read_hook: None,
    });
    serve_runtime(listener, runtime, shutdown, None).await
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod approval_tests {
    use super::*;

    #[tokio::test]
    async fn respond_rejects_invalid_ids_but_accepts_valid_ids_and_current() {
        let overlong = "a".repeat(129);
        for invalid in ["", "call\r\nforged=true", overlong.as_str()] {
            let broker = GatewayApprovalBroker::new();
            let _pending = broker.register(invalid);
            assert!(!broker.respond(invalid, ApprovalChoice::ApproveOnce));
            assert_eq!(broker.pending_count(), 1, "invalid ID consumed a prompt");
        }

        let broker = GatewayApprovalBroker::new();
        let valid = broker.register("valid-approval");
        assert!(broker.respond("valid-approval", ApprovalChoice::ApproveOnce));
        assert_eq!(valid.await.unwrap(), ApprovalChoice::ApproveOnce);

        let current = broker.register("current-target");
        assert!(broker.respond("current", ApprovalChoice::Deny));
        assert_eq!(current.await.unwrap(), ApprovalChoice::Deny);
    }

    #[test]
    fn identical_call_ids_in_two_sessions_stay_isolated() {
        let broker = GatewayApprovalBroker::new();
        let mut first = broker.register_scoped("call_1", "session-a", true, true, "");
        let mut second = broker.register_scoped("call_1", "session-b", true, true, "");
        broker.associate_call_id("session-a", "call_1");
        broker.associate_call_id("session-b", "call_1");

        assert_eq!(broker.pending_count(), 2);
        // Unscoped legacy surfaces are ambiguous and must fail closed.
        assert!(!broker.respond("call_1", ApprovalChoice::ApproveOnce));
        assert!(!broker.respond_by_call_id("call_1", ApprovalChoice::ApproveOnce));
        assert_eq!(broker.pending_count(), 2);

        assert!(broker.respond_for_session("session-b", "call_1", ApprovalChoice::ApproveSession));
        assert_eq!(second.try_recv().unwrap(), ApprovalChoice::ApproveSession);
        assert!(
            first.try_recv().is_err(),
            "session-a was answered by mistake"
        );

        assert!(broker.respond_for_session("session-a", "call_1", ApprovalChoice::ApproveAlways));
        assert_eq!(first.try_recv().unwrap(), ApprovalChoice::ApproveAlways);
        assert_eq!(broker.pending_count(), 0);
    }

    #[test]
    fn session_scoped_denial_never_reaches_a_foreign_prompt() {
        let broker = GatewayApprovalBroker::new();
        let mut victim = broker.register_scoped("call_9", "victim", true, true, "");
        let mut attacker = broker.register_scoped("call_9", "attacker", true, true, "");

        assert!(broker.deny_for_session("attacker"));
        assert_eq!(attacker.try_recv().unwrap(), ApprovalChoice::Deny);
        assert!(victim.try_recv().is_err(), "foreign prompt was denied");
        assert_eq!(broker.pending_count_for_session("victim"), 1);
    }

    #[test]
    fn downgraded_permanent_choice_reports_the_effective_tier() {
        let broker = GatewayApprovalBroker::new();
        let _pending = broker.register_scoped("request-once", "shared", false, false, "");
        assert_eq!(
            broker.respond_for_session_settled(
                "shared",
                "request-once",
                ApprovalChoice::ApproveAlways
            ),
            Some(ApprovalChoice::ApproveOnce)
        );
    }

    #[test]
    fn settlement_summary_names_each_effective_tier() {
        assert_eq!(
            summarize_approval_choices(&[
                ApprovalChoice::ApproveAlways,
                ApprovalChoice::ApproveSession,
                ApprovalChoice::ApproveOnce,
            ]),
            "1 permanently, 1 for this session, 1 once"
        );
        assert_eq!(
            approval_choice_label(ApprovalChoice::ApproveSession),
            "approved for this session"
        );
        assert_eq!(summarize_approval_choices(&[]), "no decisions");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod turn_control_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    use super::*;

    #[derive(Default)]
    struct StopAwareAgent {
        missing: bool,
        stops: AtomicUsize,
        root_was_active_during_lineage_stop: AtomicBool,
        cancel: Mutex<Option<watch::Receiver<bool>>>,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for StopAwareAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: String::new(),
                usage: TokenUsage::default(),
            })
        }

        fn stop_session(&self, session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            if self.missing {
                return Err(HermesError::NotFound(format!("session {session_id}")));
            }
            let root_was_active = self
                .cancel
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|cancel| *cancel.borrow());
            self.root_was_active_during_lineage_stop
                .store(root_was_active, Ordering::SeqCst);
            self.stops.fetch_add(1, Ordering::SeqCst);
            Ok(1)
        }
    }

    #[test]
    fn lineage_stop_commits_before_live_root_cancellation() {
        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("ordered-stop".to_owned());
        let (cancel, active) = controls.begin(session_id.clone()).unwrap();
        let agent = Arc::new(StopAwareAgent::default());
        *agent.cancel.lock().unwrap() = Some(cancel.clone());
        let backend: Arc<dyn GatewayAgent> = agent.clone();

        assert!(cancel_session(&backend, &controls, &session_id).unwrap());
        assert!(
            !agent
                .root_was_active_during_lineage_stop
                .load(Ordering::SeqCst)
        );
        assert_eq!(agent.stops.load(Ordering::SeqCst), 1);
        assert!(*cancel.borrow());
        drop(active);
    }

    #[test]
    fn cancelling_a_missing_session_preserves_the_legacy_no_op_result() {
        let controls = Arc::new(TurnControls::default());
        let agent = Arc::new(StopAwareAgent {
            missing: true,
            ..StopAwareAgent::default()
        });
        let backend: Arc<dyn GatewayAgent> = agent;
        assert!(
            !cancel_session(&backend, &controls, &SessionId("not-created".to_owned()),).unwrap()
        );
    }

    #[test]
    fn stale_active_turn_drop_preserves_the_newer_generation() {
        let controls = Arc::new(TurnControls::default());
        let session_id = SessionId("shared-session".to_owned());
        let (_first_cancel, first) = controls.begin(session_id.clone()).unwrap();

        controls.active.lock().unwrap().remove(&session_id);
        let (_second_cancel, second) = controls.begin(session_id.clone()).unwrap();
        let newer_generation = second.generation;
        assert_ne!(first.generation, newer_generation);

        drop(first);
        assert!(
            controls
                .active
                .lock()
                .unwrap()
                .get(&session_id)
                .is_some_and(|slot| slot.generation == newer_generation)
        );
        assert!(controls.cancel(&session_id));

        drop(second);
        assert!(!controls.active.lock().unwrap().contains_key(&session_id));
    }

    #[test]
    fn begin_shutdown_cancels_active_turns_rejects_new_and_handles_poison() {
        let empty = Arc::new(TurnControls::default());
        empty.begin_shutdown();
        assert!(matches!(
            empty.begin(SessionId("after-empty".to_owned())),
            Err(HermesError::Cancelled(_))
        ));

        let controls = Arc::new(TurnControls::default());
        let (rx_a, _active_a) = controls.begin(SessionId("sess-a".to_owned())).unwrap();
        let (rx_b, _active_b) = controls.begin(SessionId("sess-b".to_owned())).unwrap();
        let (rx_dropped, _active_c) = controls.begin(SessionId("sess-c".to_owned())).unwrap();
        drop(rx_dropped);

        assert!(!*rx_a.borrow());
        assert!(!*rx_b.borrow());
        controls.begin_shutdown();
        assert!(*rx_a.borrow());
        assert!(*rx_b.borrow());
        assert!(matches!(
            controls.begin(SessionId("sess-late".to_owned())),
            Err(HermesError::Cancelled(_))
        ));

        // Poisoning the mutex must not cause begin_shutdown to panic.
        let poisoned = Arc::new(TurnControls::default());
        let (rx_p, _active_p) = poisoned.begin(SessionId("sess-p".to_owned())).unwrap();
        let poison_ref = Arc::clone(&poisoned);
        let _ = std::thread::spawn(move || {
            let _guard = poison_ref.active.lock().unwrap();
            panic!("intentional poison");
        })
        .join();
        poisoned.begin_shutdown();
        assert!(*rx_p.borrow());

        // shutdown_requested reflects both explicit true and dropped sender after spurious false.
        let (tx, rx) = watch::channel(false);
        let opt = Some(rx);
        assert!(!shutdown_requested(opt.as_ref()));
        let _ = tx.send(false);
        assert!(!shutdown_requested(opt.as_ref()));
        drop(tx);
        assert!(shutdown_requested(opt.as_ref()));
    }

    #[tokio::test]
    async fn readyz_probe_offloads_blocking_work_and_handles_error_panic_and_timeout() {
        let permits = Arc::new(tokio::sync::Semaphore::new(READYZ_MAX_CONCURRENT_PROBES));
        let worker_thread = std::thread::current().id();
        assert!(
            probe_ready_blocking(&permits, Duration::from_secs(1), move || {
                assert_ne!(std::thread::current().id(), worker_thread);
                Ok(())
            })
            .await
        );

        assert!(
            !probe_ready_blocking(&permits, Duration::from_secs(1), || {
                Err(HermesError::Storage("busy".to_owned()))
            })
            .await
        );

        assert!(
            !probe_ready_blocking(&permits, Duration::from_secs(1), || {
                panic!("simulated readiness probe panic");
            })
            .await
        );

        // When all probe permits are held, excess probes fail closed immediately
        // without spawning additional blocking tasks.
        let single = Arc::new(tokio::sync::Semaphore::new(1));
        let held = Arc::clone(&single).try_acquire_owned().unwrap();
        let sat_start = tokio::time::Instant::now();
        assert!(!probe_ready_blocking(&single, Duration::from_secs(5), || Ok(())).await);
        assert!(sat_start.elapsed() < Duration::from_millis(100));
        drop(held);
        assert!(probe_ready_blocking(&single, Duration::from_secs(1), || Ok(())).await);

        // On the default current_thread runtime, a blocking sleep inside the
        // probe must NOT stall the timeout timer, and the permit stays held
        // until the blocking closure actually returns.
        let started = tokio::time::Instant::now();
        assert!(
            !probe_ready_blocking(&single, Duration::from_millis(40), || {
                std::thread::sleep(Duration::from_millis(150));
                Ok(())
            })
            .await
        );
        assert!(started.elapsed() < Duration::from_millis(120));
        assert_eq!(single.available_permits(), 0);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(single.available_permits(), 1);
    }

    #[tokio::test]
    async fn bounded_stream_forwarders_cancel_on_backpressure_and_exit_on_shutdown() {
        // 1. WS forwarder cancels its turn and exits when outgoing stays full past timeout.
        let controls = Arc::new(TurnControls::default());
        let session = SessionId("ws-stalled".to_owned());
        let (cancel_rx, active) = controls.begin(session.clone()).unwrap();
        let (events_tx, events_rx) = mpsc::channel(4);
        let (outgoing_tx, _outgoing_rx) = mpsc::channel(1);
        outgoing_tx
            .send(WsMessage::Text("fill".into()))
            .await
            .unwrap();
        let forwarder = spawn_ws_event_forwarder_inner(
            events_rx,
            &outgoing_tx,
            session.clone(),
            None,
            None,
            Duration::from_millis(40),
            Some((Arc::clone(&controls), session, active.generation)),
        );
        events_tx
            .send(AgentEvent::TextDelta {
                delta: "blocked".to_owned(),
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_millis(500), forwarder)
            .await
            .unwrap()
            .unwrap();
        assert!(*cancel_rx.borrow());
        drop(active);

        // 2. WS forwarder wakes immediately on shutdown even with a long send timeout.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (events_tx, events_rx) = mpsc::channel(4);
        let (outgoing_tx, _outgoing_rx) = mpsc::channel(1);
        outgoing_tx
            .send(WsMessage::Text("fill".into()))
            .await
            .unwrap();
        let forwarder = spawn_ws_event_forwarder_inner(
            events_rx,
            &outgoing_tx,
            SessionId("ws-shutdown".to_owned()),
            None,
            Some(shutdown_rx),
            Duration::from_secs(30),
            None,
        );
        events_tx
            .send(AgentEvent::TextDelta {
                delta: "waiting".to_owned(),
            })
            .await
            .unwrap();
        tokio::task::yield_now().await;
        let _ = shutdown_tx.send(true);
        tokio::time::timeout(Duration::from_millis(500), forwarder)
            .await
            .unwrap()
            .unwrap();

        // 3. SSE forwarder cancels its turn and exits when output stays full past timeout.
        let sse_session = SessionId("sse-stalled".to_owned());
        let (sse_cancel_rx, sse_active) = controls.begin(sse_session.clone()).unwrap();
        let (events_tx, events_rx) = mpsc::channel(4);
        let (_result_tx, result_rx) = oneshot::channel();
        let (output_tx, _output_rx) = mpsc::channel(1);
        output_tx.send("fill".to_owned()).await.unwrap();
        let sse_forwarder = tokio::spawn(forward_openai_events(
            events_rx,
            result_rx,
            output_tx,
            "chatcmpl-1".to_owned(),
            "hermes".to_owned(),
            None,
            Duration::from_millis(40),
            Some((Arc::clone(&controls), sse_session, sse_active.generation)),
            Arc::new(SecretScope::in_memory()),
        ));
        events_tx
            .send(AgentEvent::TextDelta {
                delta: "blocked".to_owned(),
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_millis(500), sse_forwarder)
            .await
            .unwrap()
            .unwrap();
        assert!(*sse_cancel_rx.borrow());
        drop(sse_active);
    }

    #[test]
    fn steering_and_approval_maps_enforce_cardinality_caps() {
        let controls = TurnControls::default();
        let s0 = SessionId("steer-0".to_owned());
        assert!(controls.steer(s0.clone(), "   ".to_owned()).is_err());
        assert!(
            controls
                .steer(s0.clone(), "x".repeat(MAX_STEERING_BYTES + 1))
                .is_err()
        );
        for i in 0..MAX_STEERING_PER_SESSION {
            controls.steer(s0.clone(), format!("msg-{i}")).unwrap();
        }
        assert!(controls.steer(s0, "overflow".to_owned()).is_err());

        for i in 1..MAX_STEERING_SESSIONS {
            controls
                .steer(SessionId(format!("steer-{i}")), "msg".to_owned())
                .unwrap();
        }
        assert!(
            controls
                .steer(SessionId("steer-overflow".to_owned()), "msg".to_owned())
                .is_err()
        );

        let broker = GatewayApprovalBroker::new();
        let mut live = Vec::new();
        for i in 0..MAX_PENDING_APPROVALS {
            live.push(broker.register(format!("approval-{i}")));
        }
        let rejected = broker.register("approval-overflow");
        assert!(rejected.blocking_recv().is_err());
        assert_eq!(broker.pending_count(), MAX_PENDING_APPROVALS);

        // Dropping one receiver allows pruning and re-admitting a new approval.
        let _ = live.pop();
        let admitted = broker.register("approval-recovered");
        assert!(broker.respond("approval-recovered", ApprovalChoice::ApproveOnce));
        assert_eq!(
            admitted.blocking_recv().unwrap(),
            ApprovalChoice::ApproveOnce
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod security_hardening_tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    use super::*;

    struct NoopAgent;

    #[async_trait]
    impl GatewayAgent for NoopAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: format!("echo:{prompt}"),
                usage: TokenUsage::default(),
            })
        }
    }

    fn preapproved_test_agent(
        mode: ApprovalMode,
    ) -> (Arc<AIAgent>, Arc<StateStore>, tempfile::TempDir) {
        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let mut config = hermes_core::HermesConfig::default();
        config.approval.mode = mode;
        let agent = Arc::new(
            AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config,
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                Vec::new(),
            )
            .unwrap(),
        );
        (agent, store, directory)
    }

    #[test]
    fn approvals_control_parsing_rejects_extra_and_unknown_args_without_state_change() {
        assert_eq!(
            control_action("/approvals preapproved"),
            ControlAction::Approvals("preapproved".to_owned())
        );
        assert_eq!(
            control_action("/APPROVALS OFF"),
            ControlAction::Approvals("OFF".to_owned())
        );
        assert_eq!(
            control_action("/approvals preapproved extra"),
            ControlAction::Approvals("preapproved extra".to_owned())
        );

        let (agent, _store, _directory) = preapproved_test_agent(ApprovalMode::Ask);
        let session = SessionId("approvals-command-validation".to_owned());
        let (enabled, _) = approvals_command_reply(agent.as_ref(), &session, "preapproved");
        assert!(enabled);
        assert!(agent.is_preapproved_active(&session));
        for argument in ["", "unknown", "preapproved extra", "off now", "smart extra"] {
            let (accepted, reply) = approvals_command_reply(agent.as_ref(), &session, argument);
            assert!(!accepted, "{argument}");
            assert_eq!(reply, APPROVALS_USAGE, "{argument}");
            assert!(agent.is_preapproved_active(&session), "{argument}");
        }
        let (disabled, _) = approvals_command_reply(agent.as_ref(), &session, "off");
        assert!(disabled);
        assert!(!agent.is_preapproved_active(&session));
        assert!(!agent.agent_config().home.config_file().exists());

        let (yolo_agent, _store, _directory) = preapproved_test_agent(ApprovalMode::Yolo);
        let (accepted, reply) =
            approvals_command_reply(yolo_agent.as_ref(), &session, "preapproved");
        assert!(!accepted);
        assert!(reply.contains("YOLO"));
        assert!(!yolo_agent.is_preapproved_active(&session));
        assert!(!yolo_agent.agent_config().home.config_file().exists());
    }

    #[test]
    fn approvals_actor_gate_requires_a_private_admin_sender() {
        let directory = tempfile::tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        std::fs::write(&config, "gateway:\n  allow_admin_from: ['42']\n").unwrap();
        assert!(approvals_actor_allowed(
            Some(&config),
            "telegram",
            "42",
            false,
            Some("private"),
            Some("42"),
        ));
        for (sender, chat_type) in [("43", "private"), ("42", "group"), ("42", "channel")] {
            assert!(!approvals_actor_allowed(
                Some(&config),
                "telegram",
                sender,
                true,
                Some(chat_type),
                Some("chat"),
            ));
        }
        assert!(!approvals_actor_allowed(
            None,
            "telegram",
            "42",
            true,
            Some("private"),
            Some("42"),
        ));
    }

    #[test]
    fn gateway_fork_transfers_preapproved_activation() {
        let (agent, store, _directory) = preapproved_test_agent(ApprovalMode::Ask);
        let source = agent.new_session("Source", "test").unwrap();
        assert!(agent.enable_preapproved(&source.id, false).changed);
        let backend: &dyn GatewayAgent = agent.as_ref();

        let forked = backend
            .fork_session(store.as_ref(), &source.id, Some("Fork"))
            .unwrap();

        assert!(!agent.is_preapproved_active(&source.id));
        assert!(agent.is_preapproved_active(&forked.id));
        assert_eq!(agent.disable_preapproved(&forked.id).unwrap().total, 0);
        assert!(!agent.agent_config().home.config_file().exists());
    }

    async fn spawn_test_router(
        options: TestRouterOptions,
    ) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs-test-pairing").unwrap()));
        let (router, _store, _controls) =
            build_router_for_test_with_options(Arc::new(NoopAgent), pairing, options).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, handle)
    }

    async fn spawn_managed_write_test_router(
        hermes_home: Option<PathBuf>,
        bearer_token: Option<&str>,
    ) -> (
        SocketAddr,
        tokio::task::JoinHandle<()>,
        Arc<StateStore>,
        Arc<TurnControls>,
        tempfile::TempDir,
    ) {
        let agent_directory = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::new(
            agent_directory.path().join("home"),
            hermes_core::DEFAULT_PROFILE,
        )
        .unwrap();
        home.ensure_layout().unwrap();
        let workspace = agent_directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let agent = Arc::new(
            AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                vec!["managed-write router test response".to_owned()],
            )
            .unwrap(),
        );
        let controls = Arc::new(TurnControls::default());
        let state = Arc::new(GatewayState {
            agent,
            store: Arc::clone(&store),
            cron: Arc::new(
                CronScheduler::new(Arc::clone(&store), 2, hermes_cron::MissedRunPolicy::RunOnce)
                    .unwrap(),
            ),
            coordinator: Arc::new(crate::guard::SessionTurnCoordinator::new()),
            controls: Arc::clone(&controls),
            pairing: test_pairing(),
            bearer_token: bearer_token.map(|token| Zeroizing::new(token.to_owned())),
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            config: GatewayConfig::default(),
        });
        let router = build_router_with_home(state, hermes_home);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, handle, store, controls, agent_directory)
    }

    async fn raw_http(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    async fn raw_http_head(addr: SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buf = [0_u8; 1024];
        let read = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut buf))
            .await
            .unwrap()
            .unwrap();
        String::from_utf8_lossy(&buf[..read]).into_owned()
    }

    async fn ws_handshake(
        addr: SocketAddr,
        host: &str,
        extra_headers: &str,
    ) -> (TcpStream, String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let key = base64::engine::general_purpose::STANDARD.encode(Uuid::new_v4().as_bytes());
        let req = format!(
            "GET /ws HTTP/1.1\r\nHost: {host}\r\n{extra_headers}Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        loop {
            let mut chunk = [0_u8; 1024];
            let read = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut chunk))
                .await
                .unwrap()
                .unwrap();
            assert!(read > 0, "ws handshake closed early");
            buf.extend_from_slice(&chunk[..read]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..pos + 4]).into_owned();
                let rest = buf[pos + 4..].to_vec();
                return (stream, head, rest);
            }
        }
    }

    async fn ws_send_masked_text(stream: &mut TcpStream, text: &str) {
        let payload = text.as_bytes();
        let mut frame = Vec::with_capacity(payload.len() + 14);
        frame.push(0x81);
        let len = payload.len();
        if len < 126 {
            frame.push(0x80 | u8::try_from(len).unwrap());
        } else if let Ok(short_len) = u16::try_from(len) {
            frame.push(0x80 | 0x7e);
            frame.extend_from_slice(&short_len.to_be_bytes());
        } else {
            frame.push(0x80 | 0x7f);
            frame.extend_from_slice(&(len as u64).to_be_bytes());
        }
        let mask = [0x11_u8, 0x22, 0x33, 0x44];
        frame.extend_from_slice(&mask);
        for (idx, byte) in payload.iter().enumerate() {
            frame.push(byte ^ mask[idx & 3]);
        }
        stream.write_all(&frame).await.unwrap();
    }

    async fn ws_read_text(stream: &mut TcpStream, pending: &mut Vec<u8>) -> Option<String> {
        loop {
            if pending.len() >= 2 {
                let opcode = pending[0] & 0x0f;
                let len_byte = pending[1] & 0x7f;
                let (header_len, payload_len) = if len_byte < 126 {
                    (2, usize::from(len_byte))
                } else if len_byte == 126 && pending.len() >= 4 {
                    (4, usize::from(u16::from_be_bytes([pending[2], pending[3]])))
                } else if len_byte == 127 && pending.len() >= 10 {
                    let raw = u64::from_be_bytes(pending[2..10].try_into().unwrap());
                    (10, usize::try_from(raw).unwrap())
                } else {
                    (usize::MAX, 0)
                };
                if header_len != usize::MAX && pending.len() >= header_len + payload_len {
                    let body = pending[header_len..header_len + payload_len].to_vec();
                    pending.drain(..header_len + payload_len);
                    if opcode == 0x8 {
                        return None;
                    }
                    if opcode == 0x1 {
                        return Some(String::from_utf8(body).unwrap());
                    }
                    continue;
                }
            }
            let mut chunk = [0_u8; 1024];
            let read = tokio::time::timeout(Duration::from_secs(2), stream.read(&mut chunk))
                .await
                .unwrap()
                .unwrap();
            if read == 0 {
                return None;
            }
            pending.extend_from_slice(&chunk[..read]);
        }
    }

    #[tokio::test]
    async fn hs01_v1_rejects_csrf_content_type_origin_and_unauth_before_body() {
        let (addr, server) = spawn_test_router(TestRouterOptions::default()).await;
        let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;

        for bad_ct in [
            "",
            "Content-Type: text/plain\r\n",
            "Content-Type: application/x-www-form-urlencoded\r\n",
            "Content-Type: application/json; charset=iso-8859-1\r\n",
            "Content-Type: application/json\r\nContent-Type: text/plain\r\n",
        ] {
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n{bad_ct}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let resp = raw_http(addr, &req).await;
            assert!(resp.starts_with("HTTP/1.1 415"), "ct={bad_ct:?}: {resp}");
        }

        // Cross-origin and DNS-rebound Origin rejected with 403.
        for (host, origin) in [
            (addr.to_string(), "https://attacker.example".to_owned()),
            (
                "attacker.example".to_owned(),
                "http://attacker.example".to_owned(),
            ),
        ] {
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let resp = raw_http(addr, &req).await;
            assert!(resp.starts_with("HTTP/1.1 403"), "{origin}: {resp}");
        }

        // Same-origin application/json; charset=utf-8 succeeds.
        let ok_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nOrigin: http://{addr}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let ok_resp = raw_http(addr, &ok_req).await;
        assert!(ok_resp.starts_with("HTTP/1.1 200"), "{ok_resp}");
        server.abort();

        // Unauthenticated POST with huge declared Content-Length and 0 sent body bytes returns 401 immediately.
        let (auth_addr, auth_server) = spawn_test_router(TestRouterOptions {
            bearer_token: Some(Zeroizing::new("secret".to_owned())),
            ..TestRouterOptions::default()
        })
        .await;
        let head = raw_http_head(
            auth_addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {auth_addr}\r\nContent-Type: application/json\r\nContent-Length: 10485760\r\n\r\n"
            ),
        )
        .await;
        assert!(head.starts_with("HTTP/1.1 401"), "{head}");
        auth_server.abort();
    }

    #[tokio::test]
    async fn hs02_ws_enforces_origin_with_bearer_conn_caps_preauth_size_and_id_bounds() {
        // Cross-origin rejected even when bearer_token is configured; same-origin works on 0.0.0.0.
        let (addr, server) = spawn_test_router(TestRouterOptions {
            bearer_token: Some(Zeroizing::new("ws-secret".to_owned())),
            config: GatewayConfig {
                bind: "0.0.0.0".to_owned(),
                ..GatewayConfig::default()
            },
            max_ws_connections_total: 2,
            max_ws_connections_preauth: 1,
            ws_auth_timeout: Duration::from_secs(5),
            ..TestRouterOptions::default()
        })
        .await;

        let (_s, bad_origin_head, _) =
            ws_handshake(addr, "hermes.example", "Origin: https://evil.example\r\n").await;
        assert!(
            bad_origin_head.starts_with("HTTP/1.1 403"),
            "{bad_origin_head}"
        );

        // 1st unauthenticated browser WS succeeds with matching Origin == Host.
        let (mut ws1, head1, mut pend1) =
            ws_handshake(addr, "hermes.example", "Origin: https://hermes.example\r\n").await;
        assert!(head1.starts_with("HTTP/1.1 101"), "{head1}");

        // 2nd unauthenticated WS exceeds pre-auth cap (1) -> 503.
        let (_s, preauth_full, _) =
            ws_handshake(addr, "hermes.example", "Origin: https://hermes.example\r\n").await;
        assert!(preauth_full.starts_with("HTTP/1.1 503"), "{preauth_full}");

        // Authenticating ws1 releases the pre-auth slot while retaining 1 of 2 total slots.
        ws_send_masked_text(
            &mut ws1,
            r#"{"jsonrpc":"2.0","id":1,"method":"auth","params":{"token":"ws-secret"}}"#,
        )
        .await;
        let auth_reply: Value =
            serde_json::from_str(&ws_read_text(&mut ws1, &mut pend1).await.unwrap()).unwrap();
        assert_eq!(auth_reply["result"]["authenticated"], true);

        // Oversized string id and non-scalar ids return -32600 with id: null (no echo).
        let huge_id = "x".repeat(MAX_JSON_RPC_ID_BYTES + 1);
        for bad_id in [json!(huge_id), json!(true), json!([1, 2]), json!({"a": 1})] {
            let msg = json!({"jsonrpc": "2.0", "id": bad_id, "method": "health"}).to_string();
            ws_send_masked_text(&mut ws1, &msg).await;
            let reply_text = ws_read_text(&mut ws1, &mut pend1).await.unwrap();
            assert!(!reply_text.contains(&huge_id), "giant id was echoed");
            let reply: Value = serde_json::from_str(&reply_text).unwrap();
            assert_eq!(reply["id"], Value::Null);
            assert_eq!(reply["error"]["code"], -32600);
        }

        // Now a 2nd unauthenticated WS is admitted (total 2/2, pre-auth 1/1).
        let (mut ws2, head2, mut pend2) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head2.starts_with("HTTP/1.1 101"), "{head2}");

        // 3rd WS (even with Authorization header) exceeds total cap (2) -> 503.
        let (_s, total_full, _) = ws_handshake(
            addr,
            &addr.to_string(),
            "Authorization: Bearer ws-secret\r\n",
        )
        .await;
        assert!(total_full.starts_with("HTTP/1.1 503"), "{total_full}");

        // Sending a > 4 KiB frame on pre-auth ws2 gets -32600 with id: null and closes socket.
        let oversized_preauth = format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"auth","params":{{"token":"{}"}}}}"#,
            "a".repeat(WS_PREAUTH_MAX_FRAME_BYTES)
        );
        ws_send_masked_text(&mut ws2, &oversized_preauth).await;
        let err_reply: Value =
            serde_json::from_str(&ws_read_text(&mut ws2, &mut pend2).await.unwrap()).unwrap();
        assert_eq!(err_reply["id"], Value::Null);
        assert_eq!(err_reply["error"]["code"], -32600);
        assert!(ws_read_text(&mut ws2, &mut pend2).await.is_none());

        drop(ws2);
        drop(ws1);
        server.abort();

        // Unauthenticated non-loopback bind rejects DNS-rebound Origin == Host.
        let (unauth_addr, unauth_server) = spawn_test_router(TestRouterOptions {
            config: GatewayConfig {
                bind: "0.0.0.0".to_owned(),
                ..GatewayConfig::default()
            },
            ..TestRouterOptions::default()
        })
        .await;
        let (_s, rebind_head, _) = ws_handshake(
            unauth_addr,
            "evil.example",
            "Origin: http://evil.example\r\n",
        )
        .await;
        assert!(rebind_head.starts_with("HTTP/1.1 403"), "{rebind_head}");
        unauth_server.abort();
    }

    #[tokio::test]
    async fn hs03_webhook_secret_alone_returns_503_for_whatsapp_and_msgraph() {
        let secret = "shared-hmac-secret";
        let (addr, server) = spawn_test_router(TestRouterOptions {
            webhook_secret: Some(Zeroizing::new(secret.to_owned())),
            ..TestRouterOptions::default()
        })
        .await;

        let wa_get = raw_http(
            addr,
            &format!(
                "GET /webhooks/whatsapp?hub.mode=subscribe&hub.verify_token={secret}&hub.challenge=ok HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            ),
        )
        .await;
        assert!(wa_get.starts_with("HTTP/1.1 503"), "{wa_get}");

        let body = r#"{"object":"whatsapp_business_account","entry":[]}"#;
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(body.as_bytes());
        let sig = hex::encode(mac.finalize().into_bytes());
        let wa_post = raw_http(
            addr,
            &format!(
                "POST /webhooks/whatsapp HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nX-Hub-Signature-256: sha256={sig}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            ),
        )
        .await;
        assert!(wa_post.starts_with("HTTP/1.1 503"), "{wa_post}");

        let graph_body = format!(r#"{{"value":[{{"clientState":"{secret}"}}]}}"#);
        let graph_post = raw_http(
            addr,
            &format!(
                "POST /webhooks/msgraph HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{graph_body}",
                graph_body.len()
            ),
        )
        .await;
        assert!(graph_post.starts_with("HTTP/1.1 503"), "{graph_post}");

        server.abort();
    }

    #[tokio::test]
    async fn hs06_and_hs16_approval_isolation_and_strict_control_action() {
        assert!(!valid_session_id("current"));
        assert!(!valid_session_id("CURRENT"));
        assert!(!valid_session_id("Current"));
        assert!(valid_session_id("sess-1"));

        // HS-16: unrecognized /approve tokens fail closed to ControlAction::None.
        assert_eq!(
            control_action("/approve"),
            ControlAction::Approve(ApprovalChoice::ApproveOnce)
        );
        assert_eq!(
            control_action("/approve once"),
            ControlAction::Approve(ApprovalChoice::ApproveOnce)
        );
        assert_eq!(
            control_action("/approve 1"),
            ControlAction::Approve(ApprovalChoice::ApproveOnce)
        );
        assert_eq!(
            control_action("/approve deny"),
            ControlAction::Approve(ApprovalChoice::Deny)
        );
        assert_eq!(
            control_action("/approve no"),
            ControlAction::Approve(ApprovalChoice::Deny)
        );
        assert_eq!(
            control_action("/approve reject"),
            ControlAction::Approve(ApprovalChoice::Deny)
        );
        assert_eq!(
            control_action("/approve session"),
            ControlAction::Approve(ApprovalChoice::ApproveSession)
        );
        assert_eq!(
            control_action("/approve always"),
            ControlAction::Approve(ApprovalChoice::ApproveAlways)
        );
        assert_eq!(
            control_action("/approve all always"),
            ControlAction::ApproveAll(ApprovalChoice::ApproveAlways)
        );
        assert_eq!(
            control_action("/approve all session"),
            ControlAction::ApproveAll(ApprovalChoice::ApproveSession)
        );
        assert_eq!(
            control_action("/approve all"),
            ControlAction::ApproveAll(ApprovalChoice::ApproveOnce)
        );
        for unknown in [
            "/approve cancel",
            "/approve stop",
            "/approve not-now",
            "/approve once extra",
            "/approve all invalid",
            "/approve all always extra",
        ] {
            assert_eq!(control_action(unknown), ControlAction::None, "{unknown}");
        }

        // HS-06: alias overwrite across distinct sessions refused; cross-session /approve blocked.
        let broker = Arc::new(GatewayApprovalBroker::new());
        let mut victim_rx = broker.register("victim-session");
        broker.associate_call_id("victim-session", "shared-call");
        broker.associate_call_id("attacker-session", "shared-call");
        assert!(!broker.respond_for_session(
            "attacker-session",
            "shared-call",
            ApprovalChoice::ApproveOnce
        ));
        assert!(!broker.respond_for_session("current", "current", ApprovalChoice::ApproveOnce));

        let controls = Arc::new(TurnControls::default());
        let agent: Arc<dyn GatewayAgent> = Arc::new(NoopAgent);
        for spoofed in ["current", "shared-call"] {
            let out = run_controlled_turn_traced(
                Arc::clone(&agent),
                Arc::clone(&controls),
                Some(Arc::clone(&broker)),
                SessionId(spoofed.to_owned()),
                "/approve".to_owned(),
                None,
                None,
            )
            .await
            .unwrap();
            assert_eq!(out.content, "No approval prompt is pending.", "{spoofed}");
            assert!(victim_rx.try_recv().is_err(), "{spoofed} resolved victim");
        }

        // WS approval.respond rejects missing/unscoped "current" and scopes "current" to session_id.
        let (addr, server) = spawn_test_router(TestRouterOptions {
            approval_broker: Some(Arc::clone(&broker)),
            ..TestRouterOptions::default()
        })
        .await;
        let (mut ws, head, mut pend) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        for (id, params) in [
            (1, json!({"choice": "approve_once"})),
            (
                2,
                json!({"approval_id": "current", "choice": "approve_once"}),
            ),
            (
                3,
                json!({"approval_id": "shared-call", "session_id": "current", "choice": "approve_once"}),
            ),
            (4, json!({"approval_id": 123, "choice": "approve_once"})),
        ] {
            let msg =
                json!({"jsonrpc": "2.0", "id": id, "method": "approval.respond", "params": params})
                    .to_string();
            ws_send_masked_text(&mut ws, &msg).await;
            let reply: Value =
                serde_json::from_str(&ws_read_text(&mut ws, &mut pend).await.unwrap()).unwrap();
            assert_eq!(reply["error"]["code"], -32602, "id={id}: {reply}");
        }

        // Scoped to attacker-session does not resolve victim-session.
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "approval.respond",
            "params": {"approval_id": "current", "session_id": "attacker-session", "choice": "approve_once"}
        })
        .to_string();
        ws_send_masked_text(&mut ws, &msg).await;
        let reply: Value =
            serde_json::from_str(&ws_read_text(&mut ws, &mut pend).await.unwrap()).unwrap();
        assert_eq!(reply["result"]["accepted"], false);
        assert!(victim_rx.try_recv().is_err());

        // Scoped to victim-session resolves victim-session.
        let msg = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "approval.respond",
            "params": {"approval_id": "current", "session_id": "victim-session", "choice": "approve_once"}
        })
        .to_string();
        ws_send_masked_text(&mut ws, &msg).await;
        let reply: Value =
            serde_json::from_str(&ws_read_text(&mut ws, &mut pend).await.unwrap()).unwrap();
        assert_eq!(reply["result"]["accepted"], true);
        assert_eq!(victim_rx.await.unwrap(), ApprovalChoice::ApproveOnce);

        server.abort();
    }

    #[tokio::test]
    async fn webhook_actor_denial_leaves_restricted_approval_pending() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let restricted = || {
            ApprovalAudience::for_chat_type("group")
                .with_approvers(vec!["allowed-actor".to_owned()], true)
        };
        let denied_session = webhook_session(
            "webhook",
            "disallowed-actor",
            Some("shared-room"),
            Some("group"),
        );
        let mut denied_pending = broker.register_scoped_for_audience(
            "restricted-approval",
            denied_session.as_str(),
            true,
            true,
            "",
            restricted(),
        );
        assert_eq!(broker.pending_count(), 1);

        let (addr, server) = spawn_test_router(TestRouterOptions {
            approval_broker: Some(Arc::clone(&broker)),
            webhook_secret: Some(Zeroizing::new("shared-sec".to_owned())),
            config: GatewayConfig {
                allow_from: vec![
                    "webhook:disallowed-actor".to_owned(),
                    "webhook:allowed-actor".to_owned(),
                ],
                ..GatewayConfig::default()
            },
            ..TestRouterOptions::default()
        })
        .await;
        let timestamp = OffsetDateTime::now_utc().unix_timestamp().to_string();
        let denied_request = json!({
            "sender_id": "disallowed-actor",
            "event_id": "approval-denied-1",
            "chat_id": "shared-room",
            "chat_type": "group",
            "text": "/approve"
        })
        .to_string();
        let denied_headers = canonical_headers(
            "shared-sec",
            "webhook",
            &timestamp,
            Some("approval-denied-1"),
            &denied_request,
        );
        let (status, denied_response) =
            raw_http_post(addr, "/webhooks/webhook", &denied_request, &denied_headers).await;
        assert_eq!(status, 403);
        let denied: Value = serde_json::from_str(&denied_response).unwrap();
        assert_eq!(denied["resolved"], false, "{denied}");
        assert_eq!(broker.pending_count(), 1);
        assert!(matches!(
            denied_pending.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ));

        // Webhook sessions are sender-scoped, so the allowed actor's signed
        // request parks its own prompt after the denied one is dropped.
        drop(denied_pending);
        let allowed_session = webhook_session(
            "webhook",
            "allowed-actor",
            Some("shared-room"),
            Some("group"),
        );
        let mut allowed_pending = broker.register_scoped_for_audience(
            "restricted-approval",
            allowed_session.as_str(),
            true,
            true,
            "",
            restricted(),
        );
        assert_eq!(broker.pending_count(), 1);
        let allowed_request = json!({
            "sender_id": "allowed-actor",
            "event_id": "approval-allowed-1",
            "chat_id": "shared-room",
            "chat_type": "group",
            "text": "/approve"
        })
        .to_string();
        let allowed_headers = canonical_headers(
            "shared-sec",
            "webhook",
            &timestamp,
            Some("approval-allowed-1"),
            &allowed_request,
        );
        let (status, allowed_response) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &allowed_request,
            &allowed_headers,
        )
        .await;
        assert_eq!(status, 200);
        let allowed: Value = serde_json::from_str(&allowed_response).unwrap();
        assert_eq!(allowed["resolved"], true, "{allowed}");
        assert_eq!(
            allowed_pending.try_recv().unwrap(),
            ApprovalChoice::ApproveOnce
        );
        assert_eq!(broker.pending_count(), 0);
        server.abort();
    }

    #[tokio::test]
    async fn actorless_ws_approval_respond_denial_leaves_restricted_approval_pending() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let mut pending = broker.register_scoped_for_audience(
            "restricted-approval",
            "ws-shared-session",
            true,
            true,
            "",
            ApprovalAudience::for_chat_type("group")
                .with_approvers(vec!["allowed-actor".to_owned()], true),
        );
        let (addr, server) = spawn_test_router(TestRouterOptions {
            approval_broker: Some(Arc::clone(&broker)),
            ..TestRouterOptions::default()
        })
        .await;
        let (mut ws, head, mut incoming) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        let reply = ws_rpc_call(
            &mut ws,
            &mut incoming,
            1,
            "approval.respond",
            json!({
                "session_id": "ws-shared-session",
                "approval_id": "restricted-approval",
                "choice": "approve_once"
            }),
        )
        .await;
        assert_eq!(reply["result"]["accepted"], false, "{reply}");
        assert!(matches!(
            pending.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(broker.pending_count(), 1);
        drop(ws);
        server.abort();
    }

    fn sign_hmac_bytes(secret: &str, bytes: &[u8]) -> String {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(bytes);
        hex::encode(mac.finalize().into_bytes())
    }

    async fn raw_http_post(
        addr: SocketAddr,
        path: &str,
        body: &str,
        headers: &[(&str, String)],
    ) -> (u16, String) {
        let mut req = format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        for (name, value) in headers {
            use std::fmt::Write as _;
            let _ = write!(req, "{name}: {value}\r\n");
        }
        req.push_str("\r\n");
        req.push_str(body);
        let raw = raw_http(addr, &req).await;
        let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
        let status = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0);
        (status, resp_body.to_owned())
    }

    fn canonical_headers(
        secret: &str,
        platform: &str,
        timestamp: &str,
        event_id: Option<&str>,
        body: &str,
    ) -> Vec<(&'static str, String)> {
        let sig = sign_hmac_bytes(
            secret,
            &canonical_webhook_signing_bytes(platform, timestamp, event_id, body.as_bytes()),
        );
        let mut out = vec![
            ("x-hermes-signature", sig),
            ("x-webhook-timestamp", timestamp.to_owned()),
        ];
        if let Some(id) = event_id {
            out.push(("x-event-id", id.to_owned()));
        }
        out
    }

    struct CountingAgent(Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl GatewayAgent for CountingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(TurnOutput {
                content: format!("ok:{prompt}"),
                usage: TokenUsage::default(),
            })
        }
    }

    struct GateAgent {
        started: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl GatewayAgent for GateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            self.started.notify_one();
            self.release.notified().await;
            Ok(TurnOutput {
                content: "done".to_owned(),
                usage: TokenUsage::default(),
            })
        }
    }

    async fn spawn_hs04_router() -> (
        SocketAddr,
        Arc<std::sync::atomic::AtomicUsize>,
        tokio::task::JoinHandle<()>,
    ) {
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs04-pairing").unwrap()));
        {
            let mut gate = pairing.lock().unwrap();
            for (platform, sender) in [
                ("telegram", "100"),
                ("slack", "100"),
                ("whatsapp", "15550001"),
                ("msgraph", "user-1"),
            ] {
                let code = gate.issue_code().unwrap();
                gate.pair(platform, sender, &code).unwrap();
            }
        }
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let config = GatewayConfig {
            allow_from: vec!["bare-alice".to_owned(), "webhook:scoped-bob".to_owned()],
            whatsapp_phone_number_id: Some("phone-123".to_owned()),
            msgraph_tenant_id: Some("tenant-abc".to_owned()),
            ..GatewayConfig::default()
        };
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(CountingAgent(Arc::clone(&calls))),
            pairing,
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("shared-sec".to_owned())),
                whatsapp_app_secret: Some(Zeroizing::new("wa-sec".to_owned())),
                msgraph_client_state: Some(Zeroizing::new("ms-state".to_owned())),
                config,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, calls, server)
    }

    #[tokio::test]
    async fn hs04_webhook_binds_platform_timestamp_and_allow_from() {
        let (addr, calls, server) = spawn_hs04_router().await;
        let ts = OffsetDateTime::now_utc().unix_timestamp().to_string();

        // Missing timestamp -> 401 even with legacy raw signature.
        let body = json!({"sender_id": "scoped-bob", "event_id": "e1", "text": "hi"}).to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &body,
            &[(
                "x-hermes-signature",
                sign_hmac_bytes("shared-sec", body.as_bytes()),
            )],
        )
        .await;
        assert_eq!(status, 401);

        // Signature for `telegram` replayed against `slack` -> 401.
        let cross = json!({"event": {"user": "100", "text": "hi"}, "event_id": "x1", "update_id": "x1", "message": {"from": {"id": "100"}, "text": "hi"}}).to_string();
        let tg_headers = canonical_headers("shared-sec", "telegram", &ts, None, &cross);
        let (status, _) = raw_http_post(addr, "/webhooks/slack", &cross, &tg_headers).await;
        assert_eq!(status, 401);

        // `allow_from` ignores bare IDs and scopes `platform:sender_id` to that platform only.
        let bare = json!({"sender_id": "bare-alice", "event_id": "a1", "text": "hi"}).to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &bare,
            &canonical_headers("shared-sec", "webhook", &ts, None, &bare),
        )
        .await;
        assert_eq!(status, 403);
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &body,
            &canonical_headers("shared-sec", "webhook", &ts, None, &body),
        )
        .await;
        assert_eq!(status, 200);
        let slack_bob =
            json!({"user_id": "scoped-bob", "event_id": "sb1", "text": "hi"}).to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/slack",
            &slack_bob,
            &canonical_headers("shared-sec", "slack", &ts, None, &slack_bob),
        )
        .await;
        assert_eq!(status, 403);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        server.abort();
    }

    #[test]
    fn slack_origin_normalizes_group_dm_and_missing_metadata() {
        let group = webhook_origin(
            "slack",
            &json!({"event": {"user": "U1", "channel": "C123", "channel_type": "channel"}}),
        );
        assert_eq!(group.chat_id.as_deref(), Some("C123"));
        assert_eq!(group.chat_type.as_deref(), Some("group"));
        let dm = webhook_origin(
            "slack",
            &json!({"event": {"user": "U1", "channel": "D123"}}),
        );
        assert_eq!(dm.chat_type.as_deref(), Some("dm"));
        let missing = webhook_origin("slack", &json!({"event": {"user": "U1"}}));
        assert_eq!(missing.user_id.as_deref(), Some("U1"));
        assert_eq!(missing.chat_id, None);
        assert_eq!(missing.chat_type, None);
    }

    #[tokio::test]
    async fn slack_turn_records_its_session_origin_before_running() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"origin-pairing").unwrap()));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing.lock().unwrap().pair("slack", "U1", &code).unwrap();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let payload = json!({
            "event": {"user": "U1", "channel": "C123", "channel_type": "channel", "text": "hello"},
            "event_id": "origin-1"
        });
        let message = WebhookMessage {
            origin: webhook_origin("slack", &payload),
            chat_type: webhook_chat_type("slack", &payload),
            event_id: Some("origin-1".to_owned()),
            text: "hello".to_owned(),
        };

        let (status, _) = dispatch_webhook_message(&runtime, "slack", &message)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            store
                .get_session_origin(&webhook_session("slack", "U1", Some("C123"), Some("group"),))
                .unwrap(),
            Some(SessionOrigin {
                user_id: Some("U1".to_owned()),
                chat_id: Some("C123".to_owned()),
                chat_type: Some("group".to_owned()),
            })
        );
    }

    #[tokio::test]
    async fn slack_dm_and_group_turns_use_distinct_sessions_and_origins() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"origin-pairing").unwrap()));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing.lock().unwrap().pair("slack", "U1", &code).unwrap();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        let dm_payload = json!({
            "event": {"user": "U1", "channel": "D123", "text": "dm turn"},
            "event_id": "origin-dm"
        });
        let group_payload = json!({
            "event": {"user": "U1", "channel": "C123", "channel_type": "channel", "text": "group turn"},
            "event_id": "origin-group"
        });
        let dm = WebhookMessage {
            origin: webhook_origin("slack", &dm_payload),
            chat_type: webhook_chat_type("slack", &dm_payload),
            event_id: Some("origin-dm".to_owned()),
            text: "dm turn".to_owned(),
        };
        let group = WebhookMessage {
            origin: webhook_origin("slack", &group_payload),
            chat_type: webhook_chat_type("slack", &group_payload),
            event_id: Some("origin-group".to_owned()),
            text: "group turn".to_owned(),
        };

        let (status, _) = dispatch_webhook_message(&runtime, "slack", &dm)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        let (status, _) = dispatch_webhook_message(&runtime, "slack", &group)
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);

        let dm_session = webhook_session("slack", "U1", Some("D123"), Some("dm"));
        let group_session = webhook_session("slack", "U1", Some("C123"), Some("group"));
        assert_eq!(
            dm_session,
            webhook_session("slack", "U1", None, None),
            "DM session IDs must remain backward-compatible"
        );
        assert_ne!(dm_session, group_session);
        assert_eq!(
            store.get_session_origin(&dm_session).unwrap(),
            Some(SessionOrigin {
                user_id: Some("U1".to_owned()),
                chat_id: Some("D123".to_owned()),
                chat_type: Some("dm".to_owned()),
            })
        );
        assert_eq!(
            store.get_session_origin(&group_session).unwrap(),
            Some(SessionOrigin {
                user_id: Some("U1".to_owned()),
                chat_id: Some("C123".to_owned()),
                chat_type: Some("group".to_owned()),
            })
        );
    }

    #[tokio::test]
    async fn hs04_webhook_filters_whatsapp_phone_and_msgraph_tenant() {
        let (addr, calls, server) = spawn_hs04_router().await;
        let ts = OffsetDateTime::now_utc().unix_timestamp().to_string();

        // WhatsApp `x-hermes-signature` requires timestamp + platform="whatsapp" + phone_number_id.
        let wa_missing_phone = json!({
            "entry": [{"changes": [{"value": {"messages": [{"from": "15550001", "id": "w0", "text": {"body": "hi"}}]}}]}]
        })
        .to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &wa_missing_phone,
            &[(
                "x-hermes-signature",
                sign_hmac_bytes("wa-sec", wa_missing_phone.as_bytes()),
            )],
        )
        .await;
        assert_eq!(status, 401);
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &wa_missing_phone,
            &canonical_headers("wa-sec", "webhook", &ts, None, &wa_missing_phone),
        )
        .await;
        assert_eq!(status, 401);
        let (status, resp) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &wa_missing_phone,
            &canonical_headers("wa-sec", "whatsapp", &ts, None, &wa_missing_phone),
        )
        .await;
        assert_eq!(status, 202, "{resp}");
        assert!(resp.contains("\"processed\":0"), "{resp}");
        let wa_ok = json!({
            "entry": [{"changes": [{"value": {
                "metadata": {"phone_number_id": "phone-123"},
                "messages": [{"from": "15550001", "id": "w1", "text": {"body": "hi"}}]
            }}]}]
        })
        .to_string();
        let (status, resp) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &wa_ok,
            &canonical_headers("wa-sec", "whatsapp", &ts, None, &wa_ok),
        )
        .await;
        assert_eq!(status, 200, "{resp}");

        // MS Graph filters by configured `tenantId` (case-insensitive, missing/wrong skipped).
        for tenant_opt in [None, Some("other-tenant")] {
            let mut item = json!({
                "clientState": "ms-state",
                "id": format!("m-{tenant_opt:?}"),
                "resourceData": {"id": format!("m-{tenant_opt:?}"), "from": {"user": {"id": "user-1"}}, "body": {"content": "hi"}}
            });
            if let Some(t) = tenant_opt {
                item.as_object_mut()
                    .unwrap()
                    .insert("tenantId".to_owned(), json!(t));
            }
            let payload = json!({"value": [item]}).to_string();
            let (status, resp) = raw_http_post(addr, "/webhooks/msgraph", &payload, &[]).await;
            assert_eq!(status, 202, "{resp}");
            assert!(resp.contains("\"processed\":0"), "{resp}");
        }
        let ms_ok = json!({
            "value": [{
                "clientState": "ms-state",
                "tenantId": "TENANT-ABC",
                "resourceData": {"id": "m-ok", "from": {"user": {"id": "user-1"}}, "body": {"content": "hi"}}
            }]
        })
        .to_string();
        let (status, resp) = raw_http_post(addr, "/webhooks/msgraph", &ms_ok, &[]).await;
        assert_eq!(status, 200, "{resp}");
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);

        server.abort();
    }

    #[tokio::test]
    async fn hs05_webhook_batch_cap_and_locked_out_pair_skip_ledger() {
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs05-pairing").unwrap()));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing
            .lock()
            .unwrap()
            .pair("whatsapp", "15550001", &code)
            .unwrap();
        let (router, store, _controls) = build_router_for_test_with_options(
            Arc::new(NoopAgent),
            Arc::clone(&pairing),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("hs05-sec".to_owned())),
                whatsapp_app_secret: Some(Zeroizing::new("wa-sec".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let ts = OffsetDateTime::now_utc().unix_timestamp().to_string();

        let messages = (0..=MAX_WEBHOOK_BATCH_MESSAGES)
            .map(|idx| json!({"from": "15550001", "id": format!("wamid.{idx}"), "text": {"body": "hi"}}))
            .collect::<Vec<_>>();
        let batch =
            json!({"entry": [{"changes": [{"value": {"messages": messages}}]}]}).to_string();
        let hub_sig = format!("sha256={}", sign_hmac_bytes("wa-sec", batch.as_bytes()));
        let (status, resp) = raw_http_post(
            addr,
            "/webhooks/whatsapp",
            &batch,
            &[("x-hub-signature-256", hub_sig)],
        )
        .await;
        assert_eq!(status, 413, "{resp}");
        assert_eq!(
            store
                .claim_webhook_event(
                    "whatsapp",
                    "wamid.0",
                    OffsetDateTime::now_utc().unix_timestamp(),
                    600
                )
                .unwrap(),
            WebhookEventClaim::Claimed
        );

        // 5 distinct invalid `/pair` attempts lock out `mallory`; 6th must not write to the ledger.
        for idx in 1..=5 {
            let body = json!({
                "sender_id": "mallory",
                "event_id": format!("pair-{idx}"),
                "text": format!("/pair WRONG{idx}")
            })
            .to_string();
            let (status, _) = raw_http_post(
                addr,
                "/webhooks/webhook",
                &body,
                &canonical_headers("hs05-sec", "webhook", &ts, None, &body),
            )
            .await;
            assert_eq!(status, 403);
        }
        assert!(
            pairing
                .lock()
                .unwrap()
                .is_sender_locked("webhook", "mallory")
        );
        let locked_body = json!({
            "sender_id": "mallory",
            "event_id": "pair-6-after-lock",
            "text": "/pair WRONG6"
        })
        .to_string();
        let (status, _) = raw_http_post(
            addr,
            "/webhooks/webhook",
            &locked_body,
            &canonical_headers("hs05-sec", "webhook", &ts, None, &locked_body),
        )
        .await;
        assert_eq!(status, 403);
        assert_eq!(
            store
                .claim_webhook_event(
                    "webhook",
                    "pair-6-after-lock",
                    OffsetDateTime::now_utc().unix_timestamp(),
                    600
                )
                .unwrap(),
            WebhookEventClaim::Claimed
        );

        server.abort();
    }

    #[tokio::test]
    async fn hs15_aborted_webhook_claim_marked_failed_and_periodic_reclaim_runs() {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs15-pairing").unwrap()));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing
            .lock()
            .unwrap()
            .pair("webhook", "alice", &code)
            .unwrap();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(GateAgent {
                started: Arc::clone(&started),
                release: Arc::clone(&release),
            }),
            pairing,
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let task = tokio::spawn({
            let runtime = Arc::clone(&runtime);
            async move {
                let msg = WebhookMessage {
                    origin: SessionOrigin {
                        user_id: Some("alice".to_owned()),
                        chat_id: None,
                        chat_type: None,
                    },
                    event_id: Some("abort-evt-1".to_owned()),
                    text: "slow".to_owned(),
                    chat_type: Some("group".to_owned()),
                };
                let _ = dispatch_webhook_message(&runtime, "webhook", &msg).await;
            }
        });
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        task.abort();
        let _ = task.await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while store
            .webhook_event_status_for_test("webhook", "abort-evt-1")
            .unwrap()
            .as_deref()
            != Some("failed")
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "aborted claim remained in status {:?}",
                store
                    .webhook_event_status_for_test("webhook", "abort-evt-1")
                    .unwrap()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            store
                .claim_webhook_event(
                    "webhook",
                    "abort-evt-1",
                    OffsetDateTime::now_utc().unix_timestamp(),
                    600
                )
                .unwrap(),
            WebhookEventClaim::Duplicate
        );

        // Periodic reclaim drains > WEBHOOK_RECLAIM_BATCH_LIMIT stale rows while preserving fresh ones.
        let now = OffsetDateTime::now_utc().unix_timestamp();
        for idx in 0..(WEBHOOK_RECLAIM_BATCH_LIMIT + 5) {
            assert_eq!(
                store
                    .claim_webhook_event(
                        "webhook",
                        &format!("stale-{idx}"),
                        now - 1_000,
                        7 * 86_400
                    )
                    .unwrap(),
                WebhookEventClaim::Claimed
            );
        }
        assert_eq!(
            store
                .claim_webhook_event("webhook", "fresh-processing", now - 10, 7 * 86_400)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let reclaim_task = spawn_webhook_reclaim_task(
            Arc::clone(&store),
            Duration::from_millis(20),
            900,
            shutdown_rx,
        );
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while store
            .count_webhook_events_by_status_for_test("processing")
            .unwrap()
            > 1
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "stale processing rows were not reclaimed; remaining={}",
                store
                    .count_webhook_events_by_status_for_test("processing")
                    .unwrap()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            store
                .webhook_event_status_for_test("webhook", "fresh-processing")
                .unwrap()
                .as_deref(),
            Some("processing")
        );
        assert_eq!(
            store
                .webhook_event_status_for_test(
                    "webhook",
                    &format!("stale-{}", WEBHOOK_RECLAIM_BATCH_LIMIT + 4),
                )
                .unwrap()
                .as_deref(),
            Some("failed")
        );
        let _ = shutdown_tx.send(true);
        tokio::time::timeout(Duration::from_secs(1), reclaim_task)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn negative_content_length_is_rejected_at_http_edge() {
        let (control_addr, control_server) = spawn_test_router(TestRouterOptions::default()).await;
        let control =
            format!("GET /v1/models HTTP/1.1\r\nHost: {control_addr}\r\nConnection: close\r\n\r\n");
        let resp = raw_http(control_addr, &control).await;
        assert!(resp.starts_with("HTTP/1.1 200"), "control: {resp}");

        let (negative_addr, negative_server) =
            spawn_test_router(TestRouterOptions::default()).await;
        let negative = format!(
            "GET /v1/models HTTP/1.1\r\nHost: {negative_addr}\r\nContent-Length: -1\r\nConnection: close\r\n\r\n"
        );
        let resp = raw_http(negative_addr, &negative).await;
        assert!(
            resp.starts_with("HTTP/1.1 400"),
            "negative content-length: {resp}"
        );

        control_server.abort();
        negative_server.abort();
    }

    fn test_pairing() -> Arc<Mutex<PairingGate>> {
        Arc::new(Mutex::new(PairingGate::new(b"hs-test-pairing").unwrap()))
    }

    fn seed_detached_session(store: &StateStore, id: &str) {
        let stamp = OffsetDateTime::from_unix_timestamp(0).unwrap();
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: format!("Fixture {id}"),
                platform: "fixture".to_owned(),
                provider: "fixture".to_owned(),
                model: "fixture".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: stamp,
                updated_at: stamp,
            })
            .unwrap();
    }

    async fn spawn_runtime_router(
        runtime: Arc<RuntimeState>,
    ) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = router_from_runtime(runtime);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (addr, handle)
    }

    fn detached_json_body(result_key: &str, display_kind: &str, content: &str) -> String {
        json!({
            "result_key": result_key,
            "display_kind": display_kind,
            "content": content
        })
        .to_string()
    }

    fn detached_http_request(
        addr: SocketAddr,
        session_id: &str,
        bearer_token: Option<&str>,
        body: &str,
    ) -> String {
        let authorization = bearer_token.map_or_else(String::new, |token| {
            format!("Authorization: Bearer {token}\r\n")
        });
        format!(
            "POST /api/sessions/{session_id}/detached-results HTTP/1.1\r\nHost: {addr}\r\n{authorization}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    async fn ws_rpc_call(
        socket: &mut TcpStream,
        pending: &mut Vec<u8>,
        id: i64,
        method: &str,
        params: Value,
    ) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        })
        .to_string();
        ws_send_masked_text(socket, &request).await;
        serde_json::from_str(&ws_read_text(socket, pending).await.unwrap()).unwrap()
    }

    fn ws_direct_read(
        runtime: &Arc<RuntimeState>,
        conn_id: u64,
        id: i64,
        method: &str,
        params: &Value,
    ) -> Value {
        handle_ws_read_request(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            runtime,
            conn_id,
        )
        .unwrap()
    }

    async fn ws_direct_write(
        runtime: &Arc<RuntimeState>,
        connection: &mut WsConnectionState,
        id: i64,
        method: &str,
        params: Value,
    ) -> Value {
        let (tx, _rx) = mpsc::channel(4);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let mut tasks = JoinSet::new();
        handle_ws_request(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            runtime,
            &tx,
            &turn_permits,
            &control_permits,
            &mut tasks,
            connection,
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn websocket_created_session_is_private_until_creator_disconnects() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let (addr, server) = spawn_runtime_router(Arc::clone(&runtime)).await;
        let (mut first, first_head, mut first_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(first_head.starts_with("HTTP/1.1 101"), "{first_head}");
        let created = ws_rpc_call(
            &mut first,
            &mut first_pending,
            1,
            "session.create",
            json!({"session_id": "owned-live"}),
        )
        .await;
        assert_eq!(created["result"]["id"], "owned-live");
        runtime
            .store
            .append_message(
                &SessionId("owned-live".to_owned()),
                &Message::user("private-history-marker"),
            )
            .unwrap();

        let (mut second, second_head, mut second_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(second_head.starts_with("HTTP/1.1 101"), "{second_head}");
        let attempts = [
            ("session.history", json!({"session_id": "owned-live"})),
            ("session.interrupt", json!({"session_id": "owned-live"})),
            (
                "session.steer",
                json!({"session_id": "owned-live", "text": "foreign steer"}),
            ),
            (
                "turn.send",
                json!({"session_id": "owned-live", "prompt": "foreign turn"}),
            ),
            (
                "prompt.submit",
                json!({"session_id": "owned-live", "text": "foreign submit"}),
            ),
            (
                "approval.respond",
                json!({
                    "session_id": "owned-live",
                    "approval_id": "current",
                    "choice": "approve_once"
                }),
            ),
            (
                "approval.respond",
                json!({"approval_id": "owned-live", "choice": "approve_once"}),
            ),
            ("session.create", json!({"session_id": "owned-live"})),
            (
                "turn.steer",
                json!({"session_id": "owned-live", "text": "foreign alias"}),
            ),
            ("turn.cancel", json!({"session_id": "owned-live"})),
            (
                "detached.deliver",
                json!({
                    "result_key": "foreign-detached-key",
                    "session_id": "owned-live",
                    "display_kind": "hidden",
                    "content": "foreign detached result"
                }),
            ),
        ];
        for (id, (method, params)) in (10_i64..).zip(attempts) {
            let response = ws_rpc_call(&mut second, &mut second_pending, id, method, params).await;
            assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
            assert_eq!(
                response["error"]["message"], WS_SESSION_OWNERSHIP_ERROR,
                "{method}: {response}"
            );
            assert!(response.get("result").is_none(), "{method}: {response}");
            assert!(!response.to_string().contains("private-history-marker"));
        }
        assert!(
            !runtime
                .store
                .has_detached_result("foreign-detached-key")
                .unwrap()
        );

        let listed = ws_rpc_call(
            &mut second,
            &mut second_pending,
            100,
            "session.list",
            json!({}),
        )
        .await;
        assert!(
            listed["result"]
                .as_array()
                .unwrap()
                .iter()
                .all(|session| session["id"] != "owned-live"),
            "{listed}"
        );
        let first_health =
            ws_rpc_call(&mut first, &mut first_pending, 2, "health", json!({})).await;
        assert_eq!(first_health["result"]["status"], "ok");
        drop(first);

        let mut resumed = None;
        for id in 200_i64..700 {
            let response = ws_rpc_call(
                &mut second,
                &mut second_pending,
                id,
                "session.history",
                json!({"session_id": "owned-live"}),
            )
            .await;
            if response.get("error").is_none() {
                resumed = Some(response);
                break;
            }
            assert_eq!(response["error"]["code"], -32001, "{response}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let resumed = resumed.unwrap();
        assert!(resumed.to_string().contains("private-history-marker"));
        let interrupted = ws_rpc_call(
            &mut second,
            &mut second_pending,
            1000,
            "session.interrupt",
            json!({"session_id": "owned-live"}),
        )
        .await;
        assert_eq!(interrupted["result"]["status"], "not_interrupted");
        drop(second);
        server.abort();
    }

    #[tokio::test]
    async fn unscoped_call_alias_response_is_atomic_with_ownership() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let mut pending =
            broker.register_scoped("alias-request", "alias-owner", true, true, String::new());
        broker.associate_call_id("alias-owner", "shared-call-alias");
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (addr, server) = spawn_runtime_router(runtime).await;
        let (mut first, first_head, mut first_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(first_head.starts_with("HTTP/1.1 101"), "{first_head}");
        let created = ws_rpc_call(
            &mut first,
            &mut first_pending,
            1,
            "session.create",
            json!({"session_id": "alias-owner"}),
        )
        .await;
        assert_eq!(created["result"]["id"], "alias-owner");

        let (mut second, second_head, mut second_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(second_head.starts_with("HTTP/1.1 101"), "{second_head}");
        let rejected = ws_rpc_call(
            &mut second,
            &mut second_pending,
            2,
            "approval.respond",
            json!({"approval_id": "shared-call-alias", "choice": "approve_once"}),
        )
        .await;
        assert_eq!(rejected["error"]["code"], -32001, "{rejected}");
        assert_eq!(rejected["error"]["message"], WS_SESSION_OWNERSHIP_ERROR);
        assert!(matches!(
            pending.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ));
        assert_eq!(broker.pending_count(), 1);

        let approved = ws_rpc_call(
            &mut first,
            &mut first_pending,
            3,
            "approval.respond",
            json!({"approval_id": "shared-call-alias", "choice": "approve_once"}),
        )
        .await;
        assert_eq!(approved["result"]["accepted"], true, "{approved}");
        assert_eq!(pending.try_recv().unwrap(), ApprovalChoice::ApproveOnce);
        drop(second);
        drop(first);
        server.abort();
    }

    #[tokio::test]
    async fn mutating_ws_operation_claims_unclaimed_session_until_disconnect() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "implicit-claim");
        let (addr, server) = spawn_runtime_router(runtime).await;
        let (mut first, first_head, mut first_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(first_head.starts_with("HTTP/1.1 101"), "{first_head}");
        let cancelled = ws_rpc_call(
            &mut first,
            &mut first_pending,
            1,
            "turn.cancel",
            json!({"session_id": "implicit-claim"}),
        )
        .await;
        assert!(cancelled.get("error").is_none(), "{cancelled}");
        assert!(cancelled.get("result").is_some(), "{cancelled}");

        let (mut second, second_head, mut second_pending) =
            ws_handshake(addr, &addr.to_string(), "").await;
        assert!(second_head.starts_with("HTTP/1.1 101"), "{second_head}");
        for (id, method) in [(2, "session.create"), (3, "session.history")] {
            let rejected = ws_rpc_call(
                &mut second,
                &mut second_pending,
                id,
                method,
                json!({"session_id": "implicit-claim"}),
            )
            .await;
            assert_eq!(rejected["error"]["code"], -32001, "{method}: {rejected}");
            assert_eq!(rejected["error"]["message"], WS_SESSION_OWNERSHIP_ERROR);
        }
        drop(first);

        let mut resumed = None;
        for id in 10_i64..110 {
            let response = ws_rpc_call(
                &mut second,
                &mut second_pending,
                id,
                "session.history",
                json!({"session_id": "implicit-claim"}),
            )
            .await;
            if response.get("error").is_none() {
                resumed = Some(response);
                break;
            }
            assert_eq!(response["error"]["code"], -32001, "{response}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(resumed.unwrap().get("result").is_some());
        drop(second);
        server.abort();
    }

    #[test]
    fn websocket_session_ownership_cap_fails_closed_and_drop_releases_claims() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let mut connection = WsConnectionState::new(&runtime);
        for index in 0..MAX_OWNED_SESSIONS_PER_CONN {
            assert!(
                connection
                    .claim(&SessionId(format!("cap-{index}")))
                    .unwrap()
            );
        }
        assert_eq!(connection.owned_sessions.len(), MAX_OWNED_SESSIONS_PER_CONN);
        assert_eq!(
            runtime.active_ws_session_owners.lock().unwrap().len(),
            MAX_OWNED_SESSIONS_PER_CONN
        );

        let error = connection
            .claim(&SessionId("cap-overflow".to_owned()))
            .unwrap_err();
        assert_eq!(error.0, -32001);
        assert_eq!(connection.owned_sessions.len(), MAX_OWNED_SESSIONS_PER_CONN);
        assert_eq!(
            runtime.active_ws_session_owners.lock().unwrap().len(),
            MAX_OWNED_SESSIONS_PER_CONN
        );
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key("cap-overflow")
        );
        assert!(!connection.claim(&SessionId("cap-0".to_owned())).unwrap());

        drop(connection);
        assert!(runtime.active_ws_session_owners.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn websocket_batch_one_rejects_foreign_sessions_and_hides_reads() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let _foreign_pending =
            broker.register_scoped("private-approval", "zz-private", true, true, String::new());
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        seed_detached_session(&runtime.store, "zz-private");
        seed_detached_session(&runtime.store, "mm-public");
        let private = SessionId("zz-private".to_owned());
        let public = SessionId("mm-public".to_owned());
        let mut creator = WsConnectionState::new(&runtime);
        let mut outsider = WsConnectionState::new(&runtime);
        assert!(creator.claim(&private).unwrap());
        let (_private_cancel, _private_turn) = runtime.controls.begin(private.clone()).unwrap();
        let (_public_cancel, _public_turn) = runtime.controls.begin(public).unwrap();

        let denied = ws_direct_read(
            &runtime,
            outsider.conn_id,
            1,
            "session.status",
            &json!({"session_id": "zz-private"}),
        );
        assert_eq!(denied["error"]["code"], -32001);
        for (id, method, params) in [
            (
                10_i64,
                "session.title",
                json!({"session_id": "zz-private", "title": "stolen"}),
            ),
            (11_i64, "session.close", json!({"session_id": "zz-private"})),
            (
                12_i64,
                "session.delete",
                json!({"session_id": "zz-private"}),
            ),
        ] {
            let response = ws_direct_write(&runtime, &mut outsider, id, method, params).await;
            assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
            assert_eq!(response["error"]["message"], WS_SESSION_OWNERSHIP_ERROR);
        }

        let recent = ws_direct_read(
            &runtime,
            outsider.conn_id,
            20,
            "session.most_recent",
            &json!({}),
        );
        assert_eq!(recent["result"]["id"], "mm-public");
        assert!(!recent.to_string().contains("zz-private"));
        let active = ws_direct_read(
            &runtime,
            outsider.conn_id,
            21,
            "session.active_list",
            &json!({}),
        );
        assert_eq!(active["result"], json!(["mm-public"]));
        let pending = ws_direct_read(
            &runtime,
            outsider.conn_id,
            22,
            "approval.pending",
            &json!({}),
        );
        assert_eq!(pending["result"], json!([]));
        assert!(
            runtime
                .store
                .get_session(&private)
                .unwrap()
                .is_some_and(|session| session.title == "Fixture zz-private")
        );
        assert_eq!(
            runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .get(private.as_str()),
            Some(&creator.conn_id)
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn websocket_batch_one_creator_lifecycle_and_approval_summary() {
        let raw_command = "raw-tool-argument-secret-314159";
        let broker = Arc::new(GatewayApprovalBroker::new());
        let _owned_pending = broker.register_scoped_for_audience(
            "owned-approval",
            "aa-owned",
            true,
            true,
            raw_command,
            ApprovalAudience::for_chat_type("group").with_approvers(
                vec![" reviewer-2 ".to_owned(), "reviewer-1".to_owned()],
                true,
            ),
        );
        broker.associate_call_id("aa-owned", "owned-call");
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        seed_detached_session(&runtime.store, "aa-owned");
        seed_detached_session(&runtime.store, "zz-delete");
        let owned = SessionId("aa-owned".to_owned());
        let deleted = SessionId("zz-delete".to_owned());
        let mut creator = WsConnectionState::new(&runtime);
        let mut second = WsConnectionState::new(&runtime);
        assert!(creator.claim(&owned).unwrap());
        assert!(creator.claim(&deleted).unwrap());
        let (close_cancel, _close_turn) = runtime.controls.begin(owned.clone()).unwrap();

        let status = ws_direct_read(
            &runtime,
            creator.conn_id,
            1,
            "session.status",
            &json!({"session_id": "aa-owned"}),
        );
        assert_eq!(status["result"]["exists"], true);
        assert_eq!(status["result"]["active"], true);
        assert_eq!(status["result"]["owned_by_connection"], true);
        assert_eq!(status["result"]["metadata"]["id"], "aa-owned");
        let pending = ws_direct_read(&runtime, creator.conn_id, 2, "approval.pending", &json!({}));
        assert_eq!(
            pending["result"],
            json!([{
                "approval_id": "owned-approval",
                "session_id": "aa-owned",
                "call_id": "owned-call",
                "restricted_approvers": ["reviewer-1", "reviewer-2"],
            }])
        );
        assert!(!pending.to_string().contains(raw_command));

        let renamed = ws_direct_write(
            &runtime,
            &mut creator,
            3,
            "session.title",
            json!({"session_id": "aa-owned", "title": "  Renamed session  "}),
        )
        .await;
        assert_eq!(renamed["result"]["updated"], true);
        assert_eq!(
            runtime
                .store
                .get_session(&owned)
                .unwrap()
                .map(|session| session.title),
            Some("Renamed session".to_owned())
        );
        let recent = ws_direct_read(
            &runtime,
            creator.conn_id,
            4,
            "session.most_recent",
            &json!({}),
        );
        assert_eq!(recent["result"]["id"], "aa-owned");
        assert_eq!(recent["result"]["title"], "Renamed session");

        let closed = ws_direct_write(
            &runtime,
            &mut creator,
            5,
            "session.close",
            json!({"session_id": "aa-owned"}),
        )
        .await;
        assert_eq!(
            closed["result"],
            json!({"session_id": "aa-owned", "closed": true})
        );
        assert!(*close_cancel.borrow());
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(owned.as_str())
        );
        let resumed = ws_direct_write(
            &runtime,
            &mut second,
            6,
            "session.title",
            json!({"session_id": "aa-owned", "title": "Resumed session"}),
        )
        .await;
        assert_eq!(resumed["result"]["updated"], true);
        let second_status = ws_direct_read(
            &runtime,
            second.conn_id,
            7,
            "session.status",
            &json!({"session_id": "aa-owned"}),
        );
        assert_eq!(second_status["result"]["owned_by_connection"], true);
        assert_eq!(
            second_status["result"]["metadata"]["title"],
            "Resumed session"
        );

        let removed = ws_direct_write(
            &runtime,
            &mut creator,
            8,
            "session.delete",
            json!({"session_id": "zz-delete"}),
        )
        .await;
        assert_eq!(
            removed["result"],
            json!({"session_id": "zz-delete", "deleted": true})
        );
        assert!(runtime.store.get_session(&deleted).unwrap().is_none());
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(deleted.as_str())
        );
        let missing = ws_direct_read(
            &runtime,
            second.conn_id,
            9,
            "session.status",
            &json!({"session_id": "zz-delete"}),
        );
        assert_eq!(missing["result"]["exists"], false);
        assert_eq!(missing["result"]["active"], false);
        assert_eq!(missing["result"]["owned_by_connection"], false);
        assert_eq!(missing["result"]["metadata"], Value::Null);
    }

    #[tokio::test]
    async fn websocket_session_title_rejects_empty_long_and_control_titles() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "title-validation");
        let session_id = SessionId("title-validation".to_owned());
        let mut connection = WsConnectionState::new(&runtime);
        assert!(connection.claim(&session_id).unwrap());
        for (id, title) in (1_i64..).zip([
            json!(""),
            json!("   "),
            json!("x".repeat(MAX_SESSION_TITLE_CHARS + 1)),
            json!("bad\ntitle"),
            json!("bad\u{7f}title"),
            json!(42),
        ]) {
            let response = ws_direct_write(
                &runtime,
                &mut connection,
                id,
                "session.title",
                json!({"session_id": session_id, "title": title}),
            )
            .await;
            assert_eq!(response["error"]["code"], -32602, "{title}: {response}");
        }
        assert_eq!(
            runtime
                .store
                .get_session(&session_id)
                .unwrap()
                .map(|session| session.title),
            Some("Fixture title-validation".to_owned())
        );
    }

    #[tokio::test]
    async fn websocket_invalid_session_title_does_not_leak_ownership_claim() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "title-claim");
        let session_id = SessionId("title-claim".to_owned());
        let mut first = WsConnectionState::new(&runtime);
        let mut second = WsConnectionState::new(&runtime);
        for (id, title) in (1_i64..).zip([json!("bad\n"), json!("\tbad"), json!("\u{202e}bad")]) {
            let response = ws_direct_write(
                &runtime,
                &mut first,
                id,
                "session.title",
                json!({"session_id": session_id, "title": title}),
            )
            .await;
            assert_eq!(response["error"]["code"], -32602, "{title}: {response}");
            assert!(!first.owned_sessions.contains(session_id.as_str()));
            assert!(
                runtime
                    .active_ws_session_owners
                    .lock()
                    .unwrap()
                    .get(session_id.as_str())
                    .is_none()
            );
        }
        assert!(second.claim(&session_id).unwrap());
        assert_eq!(
            runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .get(session_id.as_str()),
            Some(&second.conn_id)
        );
    }

    #[tokio::test]
    async fn websocket_session_close_and_delete_claim_ownership_atomically() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        for session in ["close-owned", "delete-owned", "close-fresh", "delete-fresh"] {
            seed_detached_session(&runtime.store, session);
        }
        let close_owned = SessionId("close-owned".to_owned());
        let delete_owned = SessionId("delete-owned".to_owned());
        let close_fresh = SessionId("close-fresh".to_owned());
        let delete_fresh = SessionId("delete-fresh".to_owned());
        let mut owner = WsConnectionState::new(&runtime);
        let mut outsider = WsConnectionState::new(&runtime);
        assert!(owner.claim(&close_owned).unwrap());
        assert!(owner.claim(&delete_owned).unwrap());

        for (id, method, session_id) in [
            (1_i64, "session.close", close_owned.as_str()),
            (2_i64, "session.delete", delete_owned.as_str()),
        ] {
            let response = ws_direct_write(
                &runtime,
                &mut outsider,
                id,
                method,
                json!({"session_id": session_id}),
            )
            .await;
            assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
            assert_eq!(
                runtime
                    .active_ws_session_owners
                    .lock()
                    .unwrap()
                    .get(session_id),
                Some(&owner.conn_id)
            );
        }
        assert!(runtime.store.get_session(&delete_owned).unwrap().is_some());

        let closed = ws_direct_write(
            &runtime,
            &mut owner,
            3,
            "session.close",
            json!({"session_id": close_owned.as_str()}),
        )
        .await;
        assert_eq!(
            closed["result"],
            json!({"session_id": "close-owned", "closed": true})
        );
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(close_owned.as_str())
        );

        let removed = ws_direct_write(
            &runtime,
            &mut owner,
            4,
            "session.delete",
            json!({"session_id": delete_owned.as_str()}),
        )
        .await;
        assert_eq!(
            removed["result"],
            json!({"session_id": "delete-owned", "deleted": true})
        );
        assert!(runtime.store.get_session(&delete_owned).unwrap().is_none());
        assert!(
            !runtime
                .active_ws_session_owners
                .lock()
                .unwrap()
                .contains_key(delete_owned.as_str())
        );

        for (id, method, session_id) in [
            (5_i64, "session.close", close_fresh.as_str()),
            (6_i64, "session.delete", delete_fresh.as_str()),
        ] {
            let response = ws_direct_write(
                &runtime,
                &mut outsider,
                id,
                method,
                json!({"session_id": session_id}),
            )
            .await;
            assert_eq!(
                response["result"]["session_id"], session_id,
                "{method}: {response}"
            );
            assert!(
                !runtime
                    .active_ws_session_owners
                    .lock()
                    .unwrap()
                    .contains_key(session_id)
            );
            assert!(!outsider.owned_sessions.contains(session_id));
        }
        assert!(runtime.store.get_session(&close_fresh).unwrap().is_some());
        assert!(runtime.store.get_session(&delete_fresh).unwrap().is_none());
    }

    #[tokio::test]
    async fn detached_http_delivery_auth_and_outcomes() {
        let bearer = "detached-http-token";
        let home = tempfile::tempdir().unwrap();
        let (addr, server, store, controls, _agent_directory) =
            spawn_managed_write_test_router(Some(home.path().to_path_buf()), Some(bearer)).await;
        seed_detached_session(&store, "http-session");
        seed_detached_session(&store, "http-active");

        let body = detached_json_body("http-key", "process_complete", "http body");
        let unauthorized = raw_http(
            addr,
            &detached_http_request(addr, "http-session", None, &body),
        )
        .await;
        assert!(unauthorized.starts_with("HTTP/1.1 401"), "{unauthorized}");

        let recorded = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &body),
        )
        .await;
        assert!(recorded.starts_with("HTTP/1.1 201"), "{recorded}");
        assert!(recorded.contains("\"status\":\"recorded\""), "{recorded}");

        let duplicate = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &body),
        )
        .await;
        assert!(duplicate.starts_with("HTTP/1.1 200"), "{duplicate}");
        assert!(
            duplicate.contains("\"status\":\"duplicate\""),
            "{duplicate}"
        );

        let changed = detached_json_body("http-key", "process_complete", "changed body");
        let conflict = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &changed),
        )
        .await;
        assert!(conflict.starts_with("HTTP/1.1 409"), "{conflict}");
        assert!(
            conflict.contains("\"code\":\"digest_conflict\""),
            "{conflict}"
        );

        let cross_session = raw_http(
            addr,
            &detached_http_request(addr, "http-active", Some(bearer), &body),
        )
        .await;
        assert!(cross_session.starts_with("HTTP/1.1 409"), "{cross_session}");
        assert!(
            cross_session.contains("\"code\":\"digest_conflict\""),
            "{cross_session}"
        );

        let unknown_field = json!({
            "result_key": "http-unknown-field",
            "display_kind": "process_complete",
            "content": "http body",
            "unexpected": true
        })
        .to_string();
        let unknown = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &unknown_field),
        )
        .await;
        assert!(unknown.starts_with("HTTP/1.1 400"), "{unknown}");

        let invalid_kind = detached_json_body("http-bad-kind", "unsupported", "http body");
        let invalid_kind_response = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &invalid_kind),
        )
        .await;
        assert!(
            invalid_kind_response.starts_with("HTTP/1.1 400"),
            "{invalid_kind_response}"
        );

        let invalid_key = detached_json_body("", "process_complete", "http body");
        let invalid_key_response = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &invalid_key),
        )
        .await;
        assert!(
            invalid_key_response.starts_with("HTTP/1.1 400"),
            "{invalid_key_response}"
        );

        let missing_body = detached_json_body("http-missing-key", "hidden", "missing body");
        let missing = raw_http(
            addr,
            &detached_http_request(addr, "http-missing", Some(bearer), &missing_body),
        )
        .await;
        assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");

        let active_session = SessionId("http-active".to_owned());
        let guard = controls
            .try_begin_detached(active_session.clone())
            .unwrap()
            .unwrap();
        assert!(controls.has_active_turn(&active_session));
        let active_body = detached_json_body("http-active-key", "hidden", "active body");
        let deferred = raw_http(
            addr,
            &detached_http_request(addr, "http-active", Some(bearer), &active_body),
        )
        .await;
        assert!(deferred.starts_with("HTTP/1.1 409"), "{deferred}");
        assert!(deferred.contains("\"code\":\"active_turn\""), "{deferred}");
        assert!(deferred.contains("\"retryable\":true"), "{deferred}");
        drop(guard);
        assert!(!controls.has_active_turn(&active_session));
        let after_release = raw_http(
            addr,
            &detached_http_request(addr, "http-active", Some(bearer), &active_body),
        )
        .await;
        assert!(after_release.starts_with("HTTP/1.1 201"), "{after_release}");

        std::fs::write(home.path().join(".managed"), b"managed").unwrap();
        let managed_body = detached_json_body("http-managed-key", "hidden", "managed body");
        let managed = raw_http(
            addr,
            &detached_http_request(addr, "http-session", Some(bearer), &managed_body),
        )
        .await;
        assert!(managed.starts_with("HTTP/1.1 409"), "{managed}");
        assert!(managed.contains("managed"), "{managed}");
        assert!(!store.has_detached_result("http-managed-key").unwrap());
        assert_eq!(
            store
                .load_messages(&SessionId("http-session".to_owned()))
                .unwrap()
                .len(),
            1
        );

        server.abort();
    }

    #[tokio::test]
    async fn detached_http_without_managed_home_fails_closed_without_persisting() {
        let bearer = "detached-http-no-home-token";
        let (addr, server, store, _controls, _agent_directory) =
            spawn_managed_write_test_router(None, Some(bearer)).await;
        seed_detached_session(&store, "no-home-session");
        let body = detached_json_body("no-home-key", "process_complete", "no home body");

        let refused = raw_http(
            addr,
            &detached_http_request(addr, "no-home-session", Some(bearer), &body),
        )
        .await;
        assert!(refused.starts_with("HTTP/1.1 409"), "{refused}");
        assert!(refused.contains("managed lock state"), "{refused}");
        assert!(!store.has_detached_result("no-home-key").unwrap());
        assert_eq!(
            store
                .load_messages(&SessionId("no-home-session".to_owned()))
                .unwrap()
                .len(),
            0
        );

        server.abort();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn detached_ws_delivery_outcomes_keep_socket_open() {
        let bearer = "detached-ws-token";
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new(bearer.to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        seed_detached_session(&runtime.store, "ws-session");
        seed_detached_session(&runtime.store, "ws-active");
        let (addr, server) = spawn_runtime_router(Arc::clone(&runtime)).await;
        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        let auth = ws_rpc_call(
            &mut socket,
            &mut pending,
            1,
            "auth",
            json!({ "token": bearer }),
        )
        .await;
        assert_eq!(auth["result"]["authenticated"], true);

        let recorded = ws_rpc_call(
            &mut socket,
            &mut pending,
            2,
            "detached.deliver",
            json!({
                "result_key": "ws-key",
                "session_id": "ws-session",
                "display_kind": "process_complete",
                "content": "ws body"
            }),
        )
        .await;
        assert_eq!(recorded["result"]["status"], "recorded");

        let duplicate = ws_rpc_call(
            &mut socket,
            &mut pending,
            3,
            "detached.deliver",
            json!({
                "result_key": "ws-key",
                "session_id": "ws-session",
                "display_kind": "process_complete",
                "content": "ws body"
            }),
        )
        .await;
        assert_eq!(duplicate["result"]["status"], "duplicate");

        let conflict = ws_rpc_call(
            &mut socket,
            &mut pending,
            4,
            "detached.deliver",
            json!({
                "result_key": "ws-key",
                "session_id": "ws-session",
                "display_kind": "process_complete",
                "content": "different body"
            }),
        )
        .await;
        assert_eq!(conflict["error"]["code"], -32009);
        assert!(
            conflict["error"]["message"]
                .as_str()
                .unwrap()
                .contains("different session or payload")
        );

        let missing = ws_rpc_call(
            &mut socket,
            &mut pending,
            5,
            "detached.deliver",
            json!({
                "result_key": "ws-missing-key",
                "session_id": "ws-missing",
                "display_kind": "hidden",
                "content": "missing body"
            }),
        )
        .await;
        assert_eq!(missing["error"]["code"], -32004);

        for (id, params) in [
            (
                6,
                json!({
                    "result_key": "ws-unknown-field",
                    "session_id": "ws-session",
                    "display_kind": "process_complete",
                    "content": "ws body",
                    "unexpected": true
                }),
            ),
            (
                7,
                json!({
                    "result_key": "ws-bad-kind",
                    "session_id": "ws-session",
                    "display_kind": "unsupported",
                    "content": "ws body"
                }),
            ),
            (
                8,
                json!({
                    "result_key": "",
                    "session_id": "ws-session",
                    "display_kind": "process_complete",
                    "content": "ws body"
                }),
            ),
        ] {
            let invalid =
                ws_rpc_call(&mut socket, &mut pending, id, "detached.deliver", params).await;
            assert_eq!(invalid["error"]["code"], -32602, "{invalid}");
        }

        let active_session = SessionId("ws-active".to_owned());
        let guard = runtime
            .controls
            .try_begin_detached(active_session.clone())
            .unwrap()
            .unwrap();
        assert!(runtime.controls.has_active_turn(&active_session));
        let deferred = ws_rpc_call(
            &mut socket,
            &mut pending,
            9,
            "detached.deliver",
            json!({
                "result_key": "ws-active-key",
                "session_id": "ws-active",
                "display_kind": "hidden",
                "content": "active body"
            }),
        )
        .await;
        assert_eq!(deferred["error"]["code"], -32009);
        assert!(
            deferred["error"]["message"]
                .as_str()
                .unwrap()
                .contains("active turn")
        );
        drop(guard);
        assert!(!runtime.controls.has_active_turn(&active_session));

        let after_release = ws_rpc_call(
            &mut socket,
            &mut pending,
            10,
            "detached.deliver",
            json!({
                "result_key": "ws-active-key",
                "sessionId": "ws-active",
                "display_kind": "hidden",
                "content": "active body"
            }),
        )
        .await;
        assert_eq!(after_release["result"]["status"], "recorded");

        let health = ws_rpc_call(&mut socket, &mut pending, 11, "health", json!({})).await;
        assert_eq!(health["result"]["status"], "ok");
        server.abort();
    }

    #[tokio::test]
    async fn detached_concurrent_same_key_records_exactly_once() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(NoopAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        seed_detached_session(&runtime.store, "race-session");
        let dispatcher = runtime.detached_dispatcher();
        let request = DetachedDeliveryRequest {
            result_key: "race-key".to_owned(),
            session_id: SessionId("race-session".to_owned()),
            display_kind: DetachedDisplayKind::ProcessComplete,
            content: "race body".to_owned(),
            recorded_at: Some(4_000),
        };
        let (first, second) = tokio::join!(
            dispatcher.deliver(request.clone()),
            dispatcher.deliver(request.clone())
        );
        let outcomes = [first.unwrap(), second.unwrap()];
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| matches!(outcome, DetachedDeliveryOutcome::Recorded { .. }))
                .count(),
            1
        );
        assert!(outcomes.iter().all(|outcome| matches!(
            outcome,
            DetachedDeliveryOutcome::Recorded { .. }
                | DetachedDeliveryOutcome::Duplicate { .. }
                | DetachedDeliveryOutcome::DeferredActiveTurn
        )));
        let session = SessionId("race-session".to_owned());
        assert_eq!(runtime.store.load_messages(&session).unwrap().len(), 1);
        assert!(matches!(
            dispatcher.deliver(request).await.unwrap(),
            DetachedDeliveryOutcome::Duplicate { .. }
        ));
        assert_eq!(runtime.store.load_messages(&session).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn drain_marker_gates_live_websocket_methods_and_allows_ping() {
        let home = tempfile::tempdir().unwrap();
        let (addr, server) = spawn_test_router(TestRouterOptions {
            hermes_home: Some(home.path().to_path_buf()),
            ..TestRouterOptions::default()
        })
        .await;
        crate::drain_control::write_drain_request(home.path(), "ws-test", false).unwrap();

        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        let ping = ws_rpc_call(&mut socket, &mut pending, 1, "ping", json!({})).await;
        assert_eq!(ping["result"]["ok"], true);
        assert_eq!(ping["result"]["pong"], true);

        for (id, method) in [(2_i64, "config.set"), (3, "session.save"), (4, "health")] {
            let response = ws_rpc_call(&mut socket, &mut pending, id, method, json!({})).await;
            assert_eq!(response["error"]["code"], 4001, "{method}: {response}");
            assert_eq!(
                response["error"]["message"], "runtime_draining",
                "{method}: {response}"
            );
            assert_eq!(
                response["error"]["data"]["reason"], "runtime_draining",
                "{method}: {response}"
            );
        }

        assert!(crate::drain_control::cancel_drain_request(home.path()).unwrap());
        let health = ws_rpc_call(&mut socket, &mut pending, 5, "health", json!({})).await;
        assert_eq!(health["result"]["status"], "ok", "{health}");
        server.abort();
    }

    #[tokio::test]
    async fn drain_marker_refuses_live_prompt_submit_without_running_turns_and_allows_ping() {
        let home = tempfile::tempdir().unwrap();
        crate::drain_control::write_drain_request(home.path(), "ws-test", false).unwrap();
        let turn_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"hs-test-pairing").unwrap()));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(CountingAgent(Arc::clone(&turn_calls))),
            pairing,
            TestRouterOptions {
                hermes_home: Some(home.path().to_path_buf()),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        let ping = ws_rpc_call(&mut socket, &mut pending, 1, "ping", json!({})).await;
        assert_eq!(ping["result"]["ok"], true, "{ping}");
        assert_eq!(ping["result"]["pong"], true, "{ping}");

        let response = ws_rpc_call(
            &mut socket,
            &mut pending,
            2,
            "prompt.submit",
            json!({
                "session_id": "drain-guard-session",
                "text": "must not execute while draining"
            }),
        )
        .await;
        assert_eq!(response["error"]["code"], 4001, "{response}");
        assert_eq!(
            response["error"]["message"], "runtime_draining",
            "{response}"
        );
        assert_eq!(
            response["error"]["data"]["reason"], "runtime_draining",
            "{response}"
        );
        assert!(response.get("result").is_none(), "{response}");

        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            turn_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "prompt.submit during an active drain must execute zero agent turns"
        );
        server.abort();
    }

    #[tokio::test]
    async fn stale_epoch_and_expired_drain_markers_do_not_refuse_websocket_methods() {
        let current_epoch = crate::drain_control::current_instantiation_epoch();
        let mut markers = Vec::new();
        if !current_epoch.is_empty() {
            markers.push((
                "stale-epoch",
                json!({
                    "action": "drain",
                    "requested_at": OffsetDateTime::now_utc()
                        .format(&time::format_description::well_known::Rfc3339)
                        .unwrap(),
                    "principal": "ws-test",
                    "epoch": "prior-instantiation:0",
                    "suppress_notification": true,
                }),
            ));
        }
        markers.push((
            "expired",
            json!({
                "action": "drain",
                "requested_at": (OffsetDateTime::now_utc() - time::Duration::seconds(3601))
                    .format(&time::format_description::well_known::Rfc3339)
                    .unwrap(),
                "principal": "ws-test",
                "epoch": current_epoch,
                "suppress_notification": true,
            }),
        ));
        for (name, marker) in markers {
            let home = tempfile::tempdir().unwrap();
            std::fs::write(
                crate::drain_control::drain_request_path(home.path()),
                marker.to_string(),
            )
            .unwrap();
            let (addr, server) = spawn_test_router(TestRouterOptions {
                hermes_home: Some(home.path().to_path_buf()),
                ..TestRouterOptions::default()
            })
            .await;
            let (mut socket, head, mut pending) = ws_handshake(addr, &addr.to_string(), "").await;
            assert!(head.starts_with("HTTP/1.1 101"), "{name}: {head}");
            let health = ws_rpc_call(&mut socket, &mut pending, 1, "health", json!({})).await;
            assert_eq!(health["result"]["status"], "ok", "{name}: {health}");
            let ping = ws_rpc_call(&mut socket, &mut pending, 2, "ping", json!({})).await;
            assert_eq!(ping["result"]["pong"], true, "{name}: {ping}");
            server.abort();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::assert_is_empty, clippy::too_many_lines)]
mod hs16_35_tests {
    use std::sync::{Condvar, Mutex};

    use axum::body::to_bytes;

    use super::*;

    struct DummyAgent;

    #[async_trait]
    impl GatewayAgent for DummyAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
            })
        }
    }

    struct BlockingStopAgent {
        started: Arc<std::sync::atomic::AtomicUsize>,
        release: Arc<(Mutex<bool>, Condvar)>,
    }

    #[async_trait]
    impl GatewayAgent for BlockingStopAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
            })
        }

        fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            self.started
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let (lock, cvar) = &*self.release;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = cvar.wait(released).unwrap();
            }
            Ok(0)
        }
    }

    struct RacingCreateAgent {
        store: Arc<StateStore>,
    }

    #[async_trait]
    impl GatewayAgent for RacingCreateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
            })
        }

        fn uses_blocking_create_session(&self) -> bool {
            true
        }

        fn create_session_sync(&self, session_id: &SessionId, platform: &str) -> HermesResult<()> {
            let now = OffsetDateTime::now_utc();
            let meta = SessionMetadata {
                id: session_id.clone(),
                title: "winner".to_owned(),
                platform: platform.to_owned(),
                provider: "gateway".to_owned(),
                model: "winner-model".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
            };
            let _ = self.store.create_session(&meta);
            Err(HermesError::Storage(
                "UNIQUE constraint failed: sessions.id".to_owned(),
            ))
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum InternalErrorKind {
        Storage,
        Config,
        Io,
        Serialization,
    }

    impl InternalErrorKind {
        const MARKER: &str = "a2a-internal-error-detail";

        fn error(self) -> HermesError {
            match self {
                Self::Storage => HermesError::Storage(format!(
                    "sqlite /var/lib/hermes/state.db {}",
                    Self::MARKER
                )),
                Self::Config => {
                    HermesError::Config(format!("config /etc/hermes/config.yaml {}", Self::MARKER))
                }
                Self::Io => HermesError::Io(std::io::Error::other(format!(
                    "open /etc/hermes/config.yaml: {}",
                    Self::MARKER
                ))),
                Self::Serialization => {
                    HermesError::Serialization(format!("serde_json failed for {}", Self::MARKER))
                }
            }
        }

        fn sanitized_message(self) -> &'static str {
            match self {
                Self::Storage => "Internal storage error",
                Self::Config => "Internal configuration error",
                Self::Io => "Internal I/O error",
                Self::Serialization => "Internal serialization error",
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum InternalFailureStage {
        CreateSession,
        ExecuteTurn,
    }

    struct InternalErrorAgent {
        kind: InternalErrorKind,
        stage: InternalFailureStage,
    }

    #[async_trait]
    impl GatewayAgent for InternalErrorAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            match self.stage {
                InternalFailureStage::ExecuteTurn => Err(self.kind.error()),
                InternalFailureStage::CreateSession => Ok(TurnOutput {
                    content: "unexpected success".to_owned(),
                    usage: TokenUsage::default(),
                }),
            }
        }

        async fn create_session(
            &self,
            _session_id: &SessionId,
            _platform: &str,
        ) -> HermesResult<()> {
            match self.stage {
                InternalFailureStage::CreateSession => Err(self.kind.error()),
                InternalFailureStage::ExecuteTurn => Ok(()),
            }
        }
    }

    fn test_pairing() -> Arc<Mutex<PairingGate>> {
        Arc::new(Mutex::new(PairingGate::new(b"hs16-35-pairing").unwrap()))
    }

    async fn response_text(response: Response) -> String {
        let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn chat_completions_controls_do_not_create_sessions() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions {
                max_concurrent_turns_global: 0,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        for (prompt, stream) in [
            ("/stop", false),
            ("/approve once", false),
            ("/stop", true),
            ("/approve deny", true),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(
                "x-hermes-session-id",
                HeaderValue::from_static("unknown-ctrl-sess"),
            );
            let body = serde_json::to_vec(&json!({
                "model": "hermes",
                "stream": stream,
                "messages": [{"role": "user", "content": prompt}],
            }))
            .unwrap();
            let resp =
                chat_completions(State(Arc::clone(&runtime)), headers, Bytes::from(body)).await;
            let _ = response_text(resp).await;
        }
        assert!(runtime.store.list_sessions(50, 0).unwrap().is_empty());
    }

    #[tokio::test]
    async fn ws_control_commands_are_capped_and_offloaded_without_creating_sessions() {
        let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let agent = Arc::new(BlockingStopAgent {
            started: Arc::clone(&started),
            release: Arc::clone(&release),
        });
        let runtime = build_runtime_for_test_with_options(
            agent,
            test_pairing(),
            TestRouterOptions {
                max_concurrent_turns_global: 0,
                max_concurrent_ws_controls_per_conn: 2,
                max_concurrent_ws_controls_global: 2,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (tx, _rx) = mpsc::channel(16);
        let conn_turn_permits = Arc::new(tokio::sync::Semaphore::new(0));
        let conn_control_permits = Arc::new(tokio::sync::Semaphore::new(2));
        let mut tasks = JoinSet::new();

        for i in 1..=2 {
            let immediate = spawn_ws_turn(
                &runtime,
                &tx,
                &conn_turn_permits,
                &conn_control_permits,
                &mut tasks,
                SessionId(format!("ws-stop-{i}")),
                "/stop".to_owned(),
                json!(i),
                WsTurnMode::Native,
            )
            .await;
            assert!(
                immediate.is_none(),
                "control {i} should spawn: {immediate:?}"
            );
        }
        assert_eq!(tasks.len(), 2);

        // Wait until both blocking stop_session calls entered the blocking pool.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while started.load(std::sync::atomic::Ordering::SeqCst) < 2 {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // 3rd /stop fails fast with JSON-RPC busy error and does not grow JoinSet.
        let rejected = spawn_ws_turn(
            &runtime,
            &tx,
            &conn_turn_permits,
            &conn_control_permits,
            &mut tasks,
            SessionId("ws-stop-3".to_owned()),
            "/stop".to_owned(),
            json!(3),
            WsTurnMode::Native,
        )
        .await
        .unwrap();
        assert_eq!(rejected["error"]["code"], json!(-32029));
        assert_eq!(tasks.len(), 2);

        // Release blocked tasks and confirm permits recover and no sessions were created.
        {
            let (lock, cvar) = &*release;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
        while tasks.join_next().await.is_some() {}
        assert!(runtime.store.list_sessions(50, 0).unwrap().is_empty());

        let recovered = spawn_ws_turn(
            &runtime,
            &tx,
            &conn_turn_permits,
            &conn_control_permits,
            &mut tasks,
            SessionId("ws-stop-4".to_owned()),
            "/stop".to_owned(),
            json!(4),
            WsTurnMode::Native,
        )
        .await;
        assert!(recovered.is_none());
        while tasks.join_next().await.is_some() {}
    }

    #[tokio::test]
    async fn ensure_session_handles_concurrent_race_and_agent_unique_conflict() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap();
        let mut join = JoinSet::new();
        for _ in 0..8 {
            let state = Arc::clone(&runtime);
            join.spawn(async move {
                ensure_session_for_agent(&state, &SessionId("race-1".to_owned()), "ws", "hermes")
                    .await
            });
        }
        while let Some(res) = join.join_next().await {
            assert!(res.unwrap().is_ok());
        }
        let messages = runtime
            .store
            .load_messages(&SessionId("race-1".to_owned()))
            .unwrap();
        assert_eq!(messages.len(), 1);

        // Simulated concurrent race inside blocking agent create_session_sync.
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let race_runtime = build_runtime_for_test_with_options(
            Arc::new(RacingCreateAgent {
                store: Arc::clone(&store),
            }),
            test_pairing(),
            TestRouterOptions {
                store: Some(Arc::clone(&store)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let meta = ensure_session_for_agent(
            &race_runtime,
            &SessionId("race-2".to_owned()),
            "ws",
            "loser-model",
        )
        .await
        .unwrap();
        assert_eq!(meta.model, "winner-model");
        assert!(
            store
                .load_messages(&SessionId("race-2".to_owned()))
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn hs35_bounds_normalization_redaction_and_headers() {
        let empty_runtime = build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new("   ".to_owned())),
                webhook_secret: Some(Zeroizing::new(String::new())),
                whatsapp_app_secret: Some(Zeroizing::new("\t".to_owned())),
                whatsapp_verify_token: Some(Zeroizing::new("\n".to_owned())),
                msgraph_client_state: Some(Zeroizing::new("  ".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        assert!(empty_runtime.bearer_token.is_none());
        assert!(empty_runtime.webhook_secret.is_none());
        assert!(empty_runtime.whatsapp_app_secret.is_none());
        assert!(empty_runtime.whatsapp_verify_token.is_none());
        assert!(empty_runtime.msgraph_client_state.is_none());

        let bearer = "gw-bearer-secret-998877";
        let webhook = "gw-webhook-secret-665544";
        let runtime = build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new(bearer.to_owned())),
                webhook_secret: Some(Zeroizing::new(webhook.to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        // Storage/IO errors return generic 500 strings without internal paths.
        let storage_resp = hermes_error(
            &HermesError::Storage("sqlite /var/lib/hermes/state.db UNIQUE".to_owned()),
            runtime.secrets(),
        );
        assert_eq!(storage_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let storage_body = response_text(storage_resp).await;
        assert!(
            storage_body.contains("Internal storage error"),
            "{storage_body}"
        );
        assert!(!storage_body.contains("/var/lib"), "{storage_body}");

        let io_resp = hermes_error(
            &HermesError::Io(std::io::Error::other("/etc/shadow")),
            runtime.secrets(),
        );
        assert_eq!(io_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let io_body = response_text(io_resp).await;
        assert!(io_body.contains("Internal I/O error"), "{io_body}");
        assert!(!io_body.contains("/etc/shadow"), "{io_body}");

        // Gateway configured secrets are redacted in both HTTP and WS errors.
        let leak_resp = hermes_error(
            &HermesError::Provider(format!("boom {bearer} {webhook}")),
            runtime.secrets(),
        );
        let leak_body = response_text(leak_resp).await;
        assert!(!leak_body.contains(bearer), "{leak_body}");
        assert!(!leak_body.contains(webhook), "{leak_body}");
        assert!(leak_body.contains("[REDACTED]"), "{leak_body}");

        let ws_err = ws_rpc_error(
            json!(1),
            -32603,
            &format!("msg {bearer}"),
            Some(json!({"secret": webhook})),
            runtime.secrets(),
        )
        .to_string();
        assert!(!ws_err.contains(bearer), "{ws_err}");
        assert!(!ws_err.contains(webhook), "{ws_err}");

        // Model bounds on chat_completions and WS session.create + generic JSON error.
        let bad_json = chat_completions(
            State(Arc::clone(&runtime)),
            HeaderMap::new(),
            Bytes::from_static(b"{not-json"),
        )
        .await;
        assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
        assert!(
            response_text(bad_json)
                .await
                .contains("Invalid JSON request body")
        );

        for bad_model in [
            "m".repeat(257),
            "gpt\n4".to_owned(),
            "gpt\u{0085}4".to_owned(),
        ] {
            let body = serde_json::to_vec(&json!({
                "model": bad_model,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap();
            let resp = chat_completions(
                State(Arc::clone(&runtime)),
                HeaderMap::new(),
                Bytes::from(body),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }

        let (tx, _rx) = mpsc::channel(4);
        let p1 = Arc::new(tokio::sync::Semaphore::new(1));
        let p2 = Arc::new(tokio::sync::Semaphore::new(1));
        let mut tasks = JoinSet::new();
        let mut connection = WsConnectionState::new(&runtime);
        let ws_bad_model = handle_ws_request(
            &json!({"jsonrpc": "2.0", "id": 1, "method": "session.create", "params": {"model": "x".repeat(257)}}),
            &runtime,
            &tx,
            &p1,
            &p2,
            &mut tasks,
            &mut connection,
        )
        .await
        .unwrap();
        assert_eq!(ws_bad_model["error"]["code"], json!(-32602));

        // WS pagination offset bounds on session.list and session.history.
        for bad_offset in [json!(-1), json!(MAX_WS_PAGINATION_OFFSET + 1), json!("10")] {
            let list_err = handle_ws_read_request(
                &json!({"jsonrpc": "2.0", "id": 2, "method": "session.list", "params": {"offset": bad_offset}}),
                &runtime,
                connection.conn_id,
            )
            .unwrap();
            assert_eq!(list_err["error"]["code"], json!(-32602));

            let hist_err = handle_ws_read_request(
                &json!({"jsonrpc": "2.0", "id": 3, "method": "session.history", "params": {"session_id": "s1", "offset": bad_offset}}),
                &runtime,
                connection.conn_id,
            )
            .unwrap();
            assert_eq!(hist_err["error"]["code"], json!(-32602));
        }

        // Security headers applied on outer router (/v1/* and /webhooks/*).
        let router = router_from_runtime(runtime);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let client = reqwest::Client::new();
        for url in [
            format!("http://{addr}/v1/models"),
            format!("http://{addr}/webhooks/unknown"),
            format!("http://{addr}/healthz"),
        ] {
            let resp = client.get(&url).bearer_auth(bearer).send().await.unwrap();
            assert_eq!(resp.headers()["x-content-type-options"], "nosniff");
            assert_eq!(resp.headers()["x-frame-options"], "DENY");
            assert_eq!(resp.headers()["referrer-policy"], "no-referrer");
        }
        server.abort();
    }

    async fn ws_session_create(runtime: &Arc<RuntimeState>, params: &Value) -> Value {
        let (tx, _rx) = mpsc::channel(4);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(1));
        let mut tasks = JoinSet::new();
        let mut connection = WsConnectionState::new(runtime);
        handle_ws_request(
            &json!({"jsonrpc": "2.0", "id": 1, "method": "session.create", "params": params}),
            runtime,
            &tx,
            &turn_permits,
            &control_permits,
            &mut tasks,
            &mut connection,
        )
        .await
        .unwrap()
    }

    fn lenient_session_create_runtime() -> Arc<RuntimeState> {
        build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions::default(),
        )
        .unwrap()
    }

    fn strict_session_create_runtime() -> Arc<RuntimeState> {
        build_runtime_for_test_with_options(
            Arc::new(DummyAgent),
            test_pairing(),
            TestRouterOptions {
                strict_session_create: true,
                ..TestRouterOptions::default()
            },
        )
        .unwrap()
    }

    #[tokio::test]
    async fn session_create_lenient_default_ignores_unknown_params_and_regenerates() {
        let runtime = lenient_session_create_runtime();
        // Unknown params are ignored and an invalid session_id silently
        // regenerates, matching the historical lenient behavior exactly.
        let response = ws_session_create(
            &runtime,
            &json!({"session_id": "bad id!", "unknown_key": true, "cols": 0, "gui": "yes"}),
        )
        .await;
        assert!(response["result"]["id"].is_string());
        assert_ne!(response["result"]["id"], json!("bad id!"));
        assert_eq!(response["result"]["platform"], json!("ws"));

        let response = ws_session_create(&runtime, &json!({"session_id": "lenient-1"})).await;
        assert_eq!(response["result"]["id"], json!("lenient-1"));
        assert_eq!(response["result"]["platform"], json!("ws"));
    }

    #[tokio::test]
    async fn session_create_strict_rejects_unknown_param_naming_the_key() {
        let runtime = strict_session_create_runtime();
        let response = ws_session_create(&runtime, &json!({"bogus_param": 1})).await;
        assert_eq!(response["error"]["code"], json!(-32602));
        let message = response["error"]["message"].as_str().unwrap();
        assert!(message.contains("bogus_param"), "{message}");
        // Upstream SessionCreateParams keys stay accepted in strict mode.
        let response = ws_session_create(
            &runtime,
            &json!({
                "session_id": "strict-known",
                "title": "t",
                "cwd": "/tmp",
                "idempotency_key": "k"
            }),
        )
        .await;
        assert_eq!(response["result"]["id"], json!("strict-known"));
    }

    #[tokio::test]
    async fn session_create_strict_unknown_param_echo_is_sanitized_and_capped() {
        let runtime = strict_session_create_runtime();
        // A long unknown key is echoed truncated to 64 scalars plus `...`.
        let long_key = "k".repeat(80);
        let mut params = serde_json::Map::new();
        params.insert(long_key, json!(1));
        let response = ws_session_create(&runtime, &Value::Object(params)).await;
        assert_eq!(response["error"]["code"], json!(-32602));
        let message = response["error"]["message"].as_str().unwrap();
        assert_eq!(
            message,
            format!("unknown session.create parameter '{}...'", "k".repeat(64))
        );

        // Control characters never reach the echoed key name.
        let dirty_key = "bad\u{1}\u{7f}key";
        let mut params = serde_json::Map::new();
        params.insert(dirty_key.to_owned(), json!(1));
        let response = ws_session_create(&runtime, &Value::Object(params)).await;
        assert_eq!(response["error"]["code"], json!(-32602));
        let message = response["error"]["message"].as_str().unwrap();
        assert_eq!(message, "unknown session.create parameter 'badkey'");
        assert!(!message.contains('\u{1}'), "{message}");
    }

    #[tokio::test]
    async fn session_create_model_validation_applies_in_both_modes() {
        for runtime in [
            lenient_session_create_runtime(),
            strict_session_create_runtime(),
        ] {
            // A non-string, non-null model is rejected with -32602 in both modes.
            for bad_model in [json!(123), json!(true), json!(["hermes"])] {
                let response = ws_session_create(&runtime, &json!({"model": bad_model})).await;
                assert_eq!(response["error"]["code"], json!(-32602), "{bad_model}");
                assert!(response.get("result").is_none(), "{bad_model}");
            }
            // Null keeps the absent meaning and falls back to the default model.
            let response = ws_session_create(
                &runtime,
                &json!({"model": null, "session_id": "model-null"}),
            )
            .await;
            assert_eq!(response["result"]["id"], json!("model-null"));
        }
    }

    #[tokio::test]
    async fn session_create_strict_rejects_invalid_session_id_instead_of_regenerating() {
        let runtime = strict_session_create_runtime();
        for params in [
            json!({"session_id": "bad id!"}),
            json!({"session_id": ""}),
            json!({"session_id": 123}),
            json!({"sessionId": "current"}),
            json!({"session_id": "strict-a", "sessionId": "strict-b"}),
        ] {
            let response = ws_session_create(&runtime, &params).await;
            assert_eq!(response["error"]["code"], json!(-32602), "{params}");
            assert!(response.get("result").is_none(), "{params}");
        }
        // An equal session_id/sessionId pair is accepted.
        let response = ws_session_create(
            &runtime,
            &json!({"session_id": "strict-same", "sessionId": "strict-same"}),
        )
        .await;
        assert_eq!(response["result"]["id"], json!("strict-same"));
    }

    #[tokio::test]
    async fn session_create_strict_rejects_non_object_params() {
        let runtime = strict_session_create_runtime();
        for params in [json!([]), json!(5), json!("x"), json!(true)] {
            let response = ws_session_create(&runtime, &params).await;
            assert_eq!(response["error"]["code"], json!(-32602), "{params}");
        }
        // Null params keep the absent-params meaning.
        let response = ws_session_create(&runtime, &Value::Null).await;
        assert!(response["result"]["id"].is_string());
    }

    #[tokio::test]
    async fn session_create_cols_alias_is_validated_in_strict_mode_only() {
        let strict = strict_session_create_runtime();
        let response =
            ws_session_create(&strict, &json!({"cols": 80, "session_id": "cols-ok"})).await;
        assert_eq!(response["result"]["id"], json!("cols-ok"));
        for bad_cols in [json!(0), json!(-3), json!("80"), json!(1.5), json!(true)] {
            let response = ws_session_create(&strict, &json!({"cols": bad_cols})).await;
            assert_eq!(response["error"]["code"], json!(-32602), "{bad_cols}");
        }
        // Lenient mode keeps ignoring invalid cols.
        let lenient = lenient_session_create_runtime();
        let response = ws_session_create(&lenient, &json!({"cols": 0})).await;
        assert!(response["result"]["id"].is_string());
    }

    #[tokio::test]
    async fn session_create_gui_true_maps_source_to_gui() {
        for runtime in [
            lenient_session_create_runtime(),
            strict_session_create_runtime(),
        ] {
            let response =
                ws_session_create(&runtime, &json!({"gui": true, "session_id": "gui-1"})).await;
            assert_eq!(response["result"]["platform"], json!("gui"));
            // An explicit source still wins over gui: true.
            let response = ws_session_create(
                &runtime,
                &json!({"gui": true, "source": "desktop", "session_id": "gui-2"}),
            )
            .await;
            assert_eq!(response["result"]["platform"], json!("desktop"));
        }
        // gui: false keeps the "ws" default and strict rejects non-boolean gui.
        let response =
            ws_session_create(&lenient_session_create_runtime(), &json!({"gui": false})).await;
        assert_eq!(response["result"]["platform"], json!("ws"));
        let response =
            ws_session_create(&strict_session_create_runtime(), &json!({"gui": "yes"})).await;
        assert_eq!(response["error"]["code"], json!(-32602));
    }

    #[tokio::test]
    async fn session_create_explicit_source_is_preserved_and_validated() {
        for runtime in [
            lenient_session_create_runtime(),
            strict_session_create_runtime(),
        ] {
            let response = ws_session_create(
                &runtime,
                &json!({"source": "desktop-cli", "session_id": "source-1"}),
            )
            .await;
            assert_eq!(response["result"]["platform"], json!("desktop-cli"));
        }
        // Strict mode rejects malformed sources with -32602.
        let strict = strict_session_create_runtime();
        for bad_source in [
            json!(""),
            json!(" "),
            json!(123),
            json!("x".repeat(65)),
            json!("gui\r\ninjected"),
        ] {
            let response = ws_session_create(&strict, &json!({"source": bad_source})).await;
            assert_eq!(response["error"]["code"], json!(-32602), "{bad_source}");
        }
        // Lenient mode falls back to the "ws" default for malformed sources.
        let lenient = lenient_session_create_runtime();
        let response = ws_session_create(&lenient, &json!({"source": "gui\r\ninjected"})).await;
        assert_eq!(response["result"]["platform"], json!("ws"));
    }

    #[tokio::test]
    async fn gateway_a2a_backend_sanitizes_internal_errors() {
        use crate::a2a::A2AExecutionBackend as _;

        for kind in [
            InternalErrorKind::Storage,
            InternalErrorKind::Config,
            InternalErrorKind::Io,
            InternalErrorKind::Serialization,
        ] {
            for stage in [
                InternalFailureStage::CreateSession,
                InternalFailureStage::ExecuteTurn,
            ] {
                let runtime = build_runtime_for_test_with_options(
                    Arc::new(InternalErrorAgent { kind, stage }),
                    test_pairing(),
                    TestRouterOptions::default(),
                )
                .unwrap();
                let backend = GatewayA2ABackend::new(runtime);
                let error = backend
                    .execute_task("internal-error", "hello")
                    .await
                    .unwrap_err();
                let message = error.to_string();
                assert!(
                    message.contains(kind.sanitized_message()),
                    "{kind:?}/{stage:?}: {message}"
                );
                assert!(
                    !message.contains(InternalErrorKind::MARKER),
                    "{kind:?}/{stage:?}: {message}"
                );
                assert!(
                    !message.contains("/var/lib/hermes") && !message.contains("/etc/hermes"),
                    "{kind:?}/{stage:?}: {message}"
                );
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::http::header::{CACHE_CONTROL, WWW_AUTHENTICATE};
    use hermes_agent::{AIAgent, AgentConfig};
    use hermes_core::{HermesConfig, HermesHome};
    use hermes_cron::MissedRunPolicy;
    use tempfile::{TempDir, tempdir};
    use tokio::task::JoinHandle;

    use super::*;
    use crate::a2a::{A2AAgentCard, A2AAuthConfig, A2AAuthScheme, A2AExecutionBackend, A2ASkill};

    const A2A_TEST_TOKEN: &str = "a2a-router-mount-test-token";
    const A2A_AGENT_NAME: &str = "Hermes A2A Mount Test";

    #[derive(Default)]
    struct A2ATestBackend {
        calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl A2AExecutionBackend for A2ATestBackend {
        async fn execute_task(&self, _task_id: &str, prompt: &str) -> HermesResult<String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(format!("a2a:{prompt}"))
        }
    }

    fn card() -> A2AAgentCard {
        A2AAgentCard {
            name: A2A_AGENT_NAME.to_owned(),
            description: "A2A mount integration test agent".to_owned(),
            url: "https://agent.example.invalid/a2a".to_owned(),
            version: "1.0.0".to_owned(),
            skills: vec![A2ASkill {
                id: "chat".to_owned(),
                name: "Chat".to_owned(),
                description: "Execute prompts".to_owned(),
            }],
            authentication: A2AAuthScheme::bearer(),
        }
    }

    fn auth() -> A2AAuthConfig {
        A2AAuthConfig::new(A2A_TEST_TOKEN).unwrap()
    }

    struct GatewayFixture {
        state: Arc<GatewayState>,
        directory: TempDir,
    }

    fn gateway_fixture() -> GatewayFixture {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config: HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                Arc::clone(&store),
                vec!["gateway test response".to_owned()],
            )
            .unwrap(),
        );
        let cron =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let state = Arc::new(GatewayState {
            agent,
            store,
            cron,
            coordinator: Arc::new(crate::guard::SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(
                PairingGate::new(b"a2a-router-mount-pairing").unwrap(),
            )),
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            config: GatewayConfig::default(),
        });
        GatewayFixture { state, directory }
    }

    fn mounted_router(backend: Arc<A2ATestBackend>) -> (Router, TempDir) {
        let GatewayFixture { state, directory } = gateway_fixture();
        (
            build_router_with_a2a(state, card(), auth(), backend),
            directory,
        )
    }

    fn production_mounted_router() -> (Router, TempDir) {
        let GatewayFixture { state, directory } = gateway_fixture();
        let runtime = runtime_from_gateway(&state, None, None, false);
        (
            router_from_runtime_with_a2a(
                runtime,
                crate::a2a::A2ARuntimeConfig {
                    card: card(),
                    auth: auth(),
                },
            ),
            directory,
        )
    }

    fn tasks_send_request(id: &str, prompt: &str) -> Value {
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tasks/send",
            "params": { "id": id, "prompt": prompt }
        })
    }

    struct TestServer {
        address: SocketAddr,
        client: reqwest::Client,
        task: JoinHandle<()>,
    }

    impl TestServer {
        async fn new(router: Router) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let task = tokio::spawn(async move {
                axum::serve(listener, router).await.unwrap();
            });
            Self {
                address,
                client: reqwest::Client::new(),
                task,
            }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{path}", self.address)
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    #[tokio::test]
    async fn default_router_does_not_mount_a2a_routes() {
        let GatewayFixture {
            state,
            directory: _directory,
        } = gateway_fixture();
        let server = TestServer::new(build_router(state)).await;

        let card_response = server
            .client
            .get(server.url("/.well-known/agent.json"))
            .send()
            .await
            .unwrap();
        assert_eq!(card_response.status(), StatusCode::NOT_FOUND);

        let rpc_response = server
            .client
            .post(server.url("/a2a"))
            .json(&tasks_send_request("unmounted", "hello"))
            .send()
            .await
            .unwrap();
        assert_eq!(rpc_response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn mounted_router_still_serves_health() {
        let (router, _directory) = mounted_router(Arc::new(A2ATestBackend::default()));
        let server = TestServer::new(router).await;

        let response = server
            .client
            .get(server.url("/healthz"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.json::<Value>().await.unwrap()["status"], "ok");
    }

    #[tokio::test]
    async fn mounted_router_serves_agent_card_with_a2a_headers() {
        let (router, _directory) = mounted_router(Arc::new(A2ATestBackend::default()));
        let server = TestServer::new(router).await;

        let response = server
            .client
            .get(server.url("/.well-known/agent.json"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get("x-content-type-options"),
            Some(&HeaderValue::from_static("nosniff"))
        );
        assert_eq!(
            response.headers().get(CACHE_CONTROL),
            Some(&HeaderValue::from_static("no-store"))
        );
        let card: Value = response.json().await.unwrap();
        assert_eq!(card["name"], A2A_AGENT_NAME);
    }

    #[tokio::test]
    async fn mounted_router_rejects_unauthenticated_a2a_with_bearer_challenge() {
        let (router, _directory) = mounted_router(Arc::new(A2ATestBackend::default()));
        let server = TestServer::new(router).await;

        let response = server
            .client
            .post(server.url("/a2a"))
            .json(&tasks_send_request("unauthenticated", "hello"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            response.headers().get(WWW_AUTHENTICATE),
            Some(&HeaderValue::from_static("Bearer"))
        );
        assert_eq!(
            response.headers().get("x-content-type-options"),
            Some(&HeaderValue::from_static("nosniff"))
        );
        assert_eq!(
            response.headers().get(CACHE_CONTROL),
            Some(&HeaderValue::from_static("no-store"))
        );
    }

    #[tokio::test]
    async fn mounted_router_completes_authenticated_tasks_send() {
        let backend = Arc::new(A2ATestBackend::default());
        let (router, _directory) = mounted_router(Arc::clone(&backend));
        let server = TestServer::new(router).await;

        let response = server
            .client
            .post(server.url("/a2a"))
            .bearer_auth(A2A_TEST_TOKEN)
            .json(&tasks_send_request("task-1", "hello"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["result"]["id"], "task-1");
        assert_eq!(body["result"]["state"], "completed");
        assert_eq!(body["result"]["output"], "a2a:hello");
        assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn production_runtime_mounts_a2a_and_executes_agent_task() {
        let (router, _directory) = production_mounted_router();
        let server = TestServer::new(router).await;

        let response = server
            .client
            .post(server.url("/a2a"))
            .bearer_auth(A2A_TEST_TOKEN)
            .json(&tasks_send_request("production-task", "hello"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["result"]["state"], "completed");
        assert_eq!(body["result"]["output"], "gateway test response");
    }

    #[tokio::test]
    async fn approve_all_settles_mixed_requests_at_their_own_offered_tier() {
        let broker = GatewayApprovalBroker::new();
        let always = broker.register_scoped(
            "request-always",
            "shared-session",
            true,
            true,
            "Shared chat approval — any authorized member of this chat can answer.",
        );
        let session_only =
            broker.register_scoped("request-session", "shared-session", false, true, "");
        let once_only = broker.register_scoped("request-once", "shared-session", false, false, "");

        let settled =
            broker.respond_all_for_session("shared-session", ApprovalChoice::ApproveAlways);

        assert_eq!(
            settled,
            vec![
                ApprovalChoice::ApproveAlways,
                ApprovalChoice::ApproveSession,
                ApprovalChoice::ApproveOnce,
            ]
        );
        assert_eq!(always.await.unwrap(), ApprovalChoice::ApproveAlways);
        assert_eq!(session_only.await.unwrap(), ApprovalChoice::ApproveSession);
        assert_eq!(once_only.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(broker.pending_count_for_session("shared-session"), 0);

        let forged = broker.register_scoped("forged-always", "shared-session", false, true, "");
        assert!(broker.respond_for_session(
            "shared-session",
            "forged-always",
            ApprovalChoice::ApproveAlways
        ));
        assert_eq!(forged.await.unwrap(), ApprovalChoice::ApproveSession);
    }
}
