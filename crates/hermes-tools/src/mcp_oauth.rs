#![forbid(unsafe_code)]

//! MCP OAuth connector worker, loopback redirect, rollback, and coordination contract.
//!
//! Ports the deterministic behavior of upstream `tools/connectors/mcp_oauth.py`:
//! RFC 8252 plain-HTTP loopback redirect validation, pinned loopback resolution,
//! start preflight checks, OAuth attempt polling normalization, callback receiver
//! classification, and the thread-safe in-memory authorization coordinator with
//! rollback, cancellation, and server-mutation fence semantics.

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use url::{Host, Url};

/// Timeout, in seconds, for waiting on an authorization URL.
pub const URL_TIMEOUT_SECONDS: f64 = 30.0;
/// Default callback path appended when a redirect URI names no path.
pub const DEFAULT_CALLBACK_PATH: &str = "/callback";
/// Maximum number of registered, unfinished OAuth flows retained by one coordinator.
pub const MAX_ACTIVE_OAUTH_FLOWS: usize = 256;
/// Maximum number of per-server mutation locks retained by one coordinator.
pub const MAX_SERVER_LOCKS: usize = 512;

const INVALID_REDIRECT_URI_MESSAGE: &str =
    "client_redirect_uri must be a loopback http URL like http://127.0.0.1:<port>/callback";
const AUTH_REQUIRED_MESSAGE: &str = "The server responded, but no OAuth token was obtained — this provider may require a manually-registered OAuth client.";
const EMPTY_FLOW_ERROR_MESSAGE: &str =
    "MCP OAuth flow failed before the callback was received (empty error message)";
const HTTP_SCHEME_PREFIX: &str = "http://";
const MAX_REDIRECT_URI_BYTES: usize = 4_096;
const MAX_FLOW_HOME_BYTES: usize = 4_096;
const MAX_FLOW_SERVER_NAME_BYTES: usize = 256;
const MAX_FLOW_ERROR_BYTES: usize = 4_096;

/// Errors returned by the MCP OAuth connector contract.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpOAuthError {
    /// A client redirect URI failed RFC 8252 loopback validation.
    #[error("{0}")]
    InvalidRedirectUri(String),
    /// OAuth start preflight rejected the server configuration.
    #[error("{0}")]
    Preflight(String),
    /// An OAuth flow failed or ended with an optional failure class.
    #[error("{message}")]
    Flow {
        /// Human-readable failure message.
        message: String,
        /// Optional machine-readable failure class.
        failure_class: Option<String>,
    },
    /// The attempt was canceled before it committed.
    #[error("canceled")]
    AttemptCanceled,
    /// The server configuration was rejected as suspicious.
    #[error("'{server_name}' was rejected: suspicious command/args configuration")]
    ConfigRejected {
        /// The rejected server name.
        server_name: String,
    },
    /// A bounded coordinator map or allocation limit was exceeded.
    #[error("{0}")]
    CapacityExceeded(String),
}

fn invalid_redirect_uri() -> McpOAuthError {
    McpOAuthError::InvalidRedirectUri(INVALID_REDIRECT_URI_MESSAGE.to_owned())
}

fn auth_required_error() -> McpOAuthError {
    McpOAuthError::Flow {
        message: AUTH_REQUIRED_MESSAGE.to_owned(),
        failure_class: Some("auth_required".to_owned()),
    }
}

/// Validate and canonicalize a client redirect URI against the RFC 8252
/// plain-HTTP loopback contract.
///
/// Only `http://127.0.0.1:<port>/...`, `http://localhost:<port>/...`, and
/// `http://[::1]:<port>/...` with an explicit non-zero port, no credentials,
/// and no control characters or backslashes are accepted. Query strings and
/// fragments are dropped; a missing path becomes [`DEFAULT_CALLBACK_PATH`].
pub fn validate_client_redirect_uri(uri: &str) -> Result<String, McpOAuthError> {
    if uri.len() > MAX_REDIRECT_URI_BYTES || uri.chars().any(char::is_control) || uri.contains('\\')
    {
        return Err(invalid_redirect_uri());
    }
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return Err(invalid_redirect_uri());
    }
    let has_http_prefix = trimmed
        .as_bytes()
        .get(..HTTP_SCHEME_PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(HTTP_SCHEME_PREFIX.as_bytes()));
    if !has_http_prefix {
        return Err(invalid_redirect_uri());
    }
    let Some(rest) = trimmed.get(HTTP_SCHEME_PREFIX.len()..) else {
        return Err(invalid_redirect_uri());
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let Some(authority) = rest.get(..authority_end) else {
        return Err(invalid_redirect_uri());
    };
    let Some(remainder) = rest.get(authority_end..) else {
        return Err(invalid_redirect_uri());
    };
    if authority.contains('@') {
        return Err(invalid_redirect_uri());
    }
    let Some(raw_host) = canonical_raw_loopback_host(authority) else {
        return Err(invalid_redirect_uri());
    };
    let Ok(parsed) = Url::parse(trimmed) else {
        return Err(invalid_redirect_uri());
    };
    if parsed.scheme() != "http" || !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(invalid_redirect_uri());
    }
    let parsed_host_matches = match parsed.host() {
        Some(Host::Ipv4(address)) => raw_host == "127.0.0.1" && address == Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(address)) => raw_host == "[::1]" && address == Ipv6Addr::LOCALHOST,
        Some(Host::Domain(domain)) => {
            raw_host == "localhost" && domain.eq_ignore_ascii_case("localhost")
        }
        None => false,
    };
    if !parsed_host_matches {
        return Err(invalid_redirect_uri());
    }
    let Some(port) = parsed
        .port()
        .or_else(|| {
            explicit_authority_port(authority)
                .and_then(|raw| raw.parse::<u16>().ok())
                .filter(|port| *port == 80)
        })
        .filter(|port| *port >= 1)
    else {
        return Err(invalid_redirect_uri());
    };
    let path = if remainder.starts_with('/') && !parsed.path().is_empty() {
        parsed.path().to_owned()
    } else {
        DEFAULT_CALLBACK_PATH.to_owned()
    };
    Ok(format!("http://{raw_host}:{port}{path}"))
}

fn canonical_raw_loopback_host(authority: &str) -> Option<&'static str> {
    let host = if let Some(without_open) = authority.strip_prefix('[') {
        let close = without_open.find(']')?;
        let end = close.saturating_add(2);
        let host = authority.get(..end)?;
        let after = authority.get(end..)?;
        if !after.is_empty() && !after.starts_with(':') {
            return None;
        }
        host
    } else {
        authority
            .rsplit_once(':')
            .map_or(authority, |(host, _port)| host)
    };
    if host.eq_ignore_ascii_case("localhost") {
        Some("localhost")
    } else if host == "127.0.0.1" {
        Some("127.0.0.1")
    } else if host == "[::1]" {
        Some("[::1]")
    } else {
        None
    }
}

fn explicit_authority_port(authority: &str) -> Option<&str> {
    if let Some(without_open) = authority.strip_prefix('[') {
        let close = without_open.find(']')?;
        let after = without_open.get(close.saturating_add(1)..)?;
        after.strip_prefix(':')
    } else {
        authority.rsplit_once(':').map(|(_, port)| port)
    }
}

fn value_is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn pinned_redirect_port(oauth: &Map<String, Value>) -> Option<u16> {
    let port = match oauth.get("redirect_port") {
        Some(Value::Number(number)) => number.as_u64().and_then(|port| u16::try_from(port).ok()),
        Some(Value::String(text)) if !text.is_empty() => text.parse::<u16>().ok(),
        _ => None,
    }?;
    (port >= 1).then_some(port)
}

/// Whether `cfg` pins a pre-registered loopback redirect.
///
/// True only when the server's `oauth` object has a truthy `client_id` and a
/// positive `redirect_port` in `1..=65535`.
#[must_use]
pub fn pinned_loopback(cfg: &Value) -> bool {
    let Some(oauth) = cfg.get("oauth").and_then(Value::as_object) else {
        return false;
    };
    let client_id_truthy = oauth.get("client_id").is_some_and(value_is_truthy);
    let port_truthy = pinned_redirect_port(oauth).is_some();
    client_id_truthy && port_truthy
}

/// Resolve the pinned loopback redirect URI for `cfg`.
///
/// `redirect_host` defaults to `127.0.0.1` when absent, null, or empty. The
/// constructed URI is validated through [`validate_client_redirect_uri`] as
/// defense-in-depth against CRLF or host injection.
pub fn pinned_redirect_uri(cfg: &Value) -> Result<String, McpOAuthError> {
    let oauth = cfg
        .get("oauth")
        .and_then(Value::as_object)
        .ok_or_else(invalid_redirect_uri)?;
    let host = match oauth.get("redirect_host") {
        None | Some(Value::Null) => "127.0.0.1",
        Some(Value::String(host)) if host.is_empty() => "127.0.0.1",
        Some(Value::String(host)) => host.as_str(),
        Some(_) => return Err(invalid_redirect_uri()),
    };
    let port = pinned_redirect_port(oauth).ok_or_else(invalid_redirect_uri)?;
    validate_client_redirect_uri(&format!("http://{host}:{port}{DEFAULT_CALLBACK_PATH}"))
}

/// Selected callback redirect URI and whether it uses an ephemeral port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallbackSelection {
    /// Canonical redirect URI consumed by the OAuth client.
    pub redirect_uri: String,
    /// Whether the URI was built from the ephemeral backend listener port.
    pub uses_ephemeral: bool,
}

/// Choose the OAuth callback redirect URI.
///
/// Priority: pinned loopback config, then an explicit client redirect URI,
/// then the ephemeral loopback listener port.
pub fn choose_redirect_uri(
    cfg: &Value,
    client_redirect_uri: Option<&str>,
    ephemeral_port: u16,
) -> Result<CallbackSelection, McpOAuthError> {
    if pinned_loopback(cfg) {
        return Ok(CallbackSelection {
            redirect_uri: pinned_redirect_uri(cfg)?,
            uses_ephemeral: false,
        });
    }
    if let Some(uri) = client_redirect_uri {
        return Ok(CallbackSelection {
            redirect_uri: validate_client_redirect_uri(uri)?,
            uses_ephemeral: false,
        });
    }
    if ephemeral_port == 0 {
        return Err(invalid_redirect_uri());
    }
    Ok(CallbackSelection {
        redirect_uri: format!("http://127.0.0.1:{ephemeral_port}{DEFAULT_CALLBACK_PATH}"),
        uses_ephemeral: true,
    })
}

/// Run the upstream OAuth start preflight against one server configuration.
///
/// Returns a cloned configuration object with `auth` set to `"oauth"` when the
/// server is configured, remote (`url` is truthy), and not using header auth
/// unless `auth` is already `"oauth"`.
pub fn validate_oauth_start_preflight(
    server_name: &str,
    cfg: &Value,
) -> Result<Map<String, Value>, McpOAuthError> {
    let Some(object) = cfg.as_object().filter(|object| !object.is_empty()) else {
        return Err(McpOAuthError::Preflight(format!(
            "'{server_name}' is not a configured MCP server"
        )));
    };
    if !object.get("url").is_some_and(value_is_truthy) {
        return Err(McpOAuthError::Preflight(format!(
            "'{server_name}' is a stdio server: it takes env keys, not OAuth"
        )));
    }
    if object.get("headers").is_some_and(value_is_truthy)
        && object.get("auth").and_then(Value::as_str) != Some("oauth")
    {
        return Err(McpOAuthError::Preflight(format!(
            "'{server_name}' uses header/API-key auth, not OAuth"
        )));
    }
    let mut authorized = object.clone();
    authorized.insert("auth".to_owned(), Value::String("oauth".to_owned()));
    Ok(authorized)
}

/// Page status rendered by the loopback callback receiver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallbackPageStatus {
    /// Authorization code received.
    Success,
    /// The user canceled authorization (`access_denied`).
    Canceled,
    /// Request or authorization failed.
    Error,
}

/// HTTP classification for one loopback callback request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallbackHttpResult {
    /// HTTP status code to return to the browser.
    pub http_status: u16,
    /// Callback page status, or `None` for unknown paths.
    pub page_status: Option<CallbackPageStatus>,
}

/// Classify one loopback callback request.
///
/// Unknown paths return `404` without a page. A rejected delivery returns
/// `400` with an error page; otherwise the browser page reflects `access_denied`,
/// another OAuth error or missing code, or success.
#[must_use]
pub fn classify_callback_request(
    path: &str,
    error_code: Option<&str>,
    code: Option<&str>,
    deliver_rejected: bool,
) -> CallbackHttpResult {
    let normalized = path.trim_end_matches('/');
    if !matches!(normalized, "/callback" | "") {
        return CallbackHttpResult {
            http_status: 404,
            page_status: None,
        };
    }
    if deliver_rejected {
        return CallbackHttpResult {
            http_status: 400,
            page_status: Some(CallbackPageStatus::Error),
        };
    }
    if error_code == Some("access_denied") {
        return CallbackHttpResult {
            http_status: 200,
            page_status: Some(CallbackPageStatus::Canceled),
        };
    }
    let has_error = error_code.is_some_and(|value| !value.is_empty());
    let has_code = code.is_some_and(|value| !value.is_empty());
    if has_error || !has_code {
        return CallbackHttpResult {
            http_status: 200,
            page_status: Some(CallbackPageStatus::Error),
        };
    }
    CallbackHttpResult {
        http_status: 200,
        page_status: Some(CallbackPageStatus::Success),
    }
}

fn deserialize_nullable_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

/// Snapshot of one OAuth flow's public state.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthFlowSnapshot {
    /// Flow status (`starting`, `authorization_required`, `approved`, `error`).
    #[serde(default)]
    pub status: String,
    /// Human-readable failure message, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Current authorization URL, if published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_url: Option<String>,
}

/// One discovered MCP tool recorded on an approved flow.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthToolSummary {
    /// Remote tool name; empty names are filtered out of poll results.
    #[serde(default, deserialize_with = "deserialize_nullable_string")]
    pub name: String,
    /// Remote tool description.
    #[serde(default, deserialize_with = "deserialize_nullable_string")]
    pub description: String,
}

/// Normalized poll response for an OAuth attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthPollResult {
    /// Normalized status: `pending`, `approved`, or `error`.
    pub status: String,
    /// Snapshot error message or an empty string.
    pub error: String,
    /// Non-empty tool names, exposed only when approved.
    pub tools: Vec<String>,
    /// Discovery error, exposed only when approved.
    pub discovery_error: String,
}

/// Pollable OAuth attempt view.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OAuthAttempt {
    /// Authorization URL published to the user, if any.
    pub auth_url: String,
    /// Current flow state snapshot.
    pub flow: OAuthFlowSnapshot,
    /// Tools discovered while authorizing.
    pub tools: Vec<OAuthToolSummary>,
    /// Tool-discovery error recorded after authorization.
    pub discovery_error: String,
    /// Optional transport or SSH hint detail.
    pub detail: String,
}

impl OAuthAttempt {
    /// Normalize this attempt for connection-card and gateway polling.
    #[must_use]
    pub fn poll(&self) -> OAuthPollResult {
        let status = match self.flow.status.as_str() {
            "approved" => "approved",
            "error" => "error",
            _ => "pending",
        };
        let approved = status == "approved";
        let tools = if approved {
            self.tools
                .iter()
                .map(|tool| tool.name.as_str())
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect()
        } else {
            Vec::new()
        };
        OAuthPollResult {
            status: status.to_owned(),
            error: self.flow.error.clone().unwrap_or_default(),
            tools,
            discovery_error: if approved {
                self.discovery_error.clone()
            } else {
                String::new()
            },
        }
    }
}

/// Opaque point-in-time snapshot of persisted OAuth tokens for one server.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct OAuthTokenSnapshot {
    payload: Option<String>,
}

impl OAuthTokenSnapshot {
    /// Create a snapshot representing no stored tokens.
    #[must_use]
    pub fn empty() -> Self {
        Self { payload: None }
    }

    /// Create a snapshot from opaque persisted token contents.
    #[must_use]
    pub fn from_payload(payload: impl Into<String>) -> Self {
        let payload = payload.into();
        Self {
            payload: (!payload.is_empty()).then_some(payload),
        }
    }

    /// Whether this snapshot contains no token material.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.payload.as_deref().is_none_or(str::is_empty)
    }

    /// Access the opaque token payload, when present.
    #[must_use]
    pub fn payload(&self) -> Option<&str> {
        self.payload.as_deref()
    }
}

impl std::fmt::Debug for OAuthTokenSnapshot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("OAuthTokenSnapshot")
            .field(&if self.is_empty() {
                "[empty]"
            } else {
                "[REDACTED]"
            })
            .finish()
    }
}

/// Persistent OAuth token storage used by authorization probes.
pub trait OAuthTokenStore: Send + Sync {
    /// Capture the currently persisted tokens for `server_name`.
    fn snapshot(&self, server_name: &str) -> OAuthTokenSnapshot;

    /// Restore a previously captured token snapshot for `server_name`.
    fn restore(&self, server_name: &str, snapshot: &OAuthTokenSnapshot);

    /// Whether persisted OAuth tokens exist for `server_name`.
    fn tokens_present(&self, server_name: &str) -> bool;
}

/// MCP server registry mutations used by authorization probes.
pub trait OAuthServerManager: Send + Sync {
    /// Remove `server_name` from the bound profile (and any pre-attempt token
    /// cache), returning its previous entry when present.
    fn remove(&self, server_name: &str, hermes_home: &str) -> Option<Value>;

    /// Restore the entry previously returned by [`OAuthServerManager::remove`].
    fn restore_entry(&self, server_name: &str, entry: Option<&Value>, hermes_home: &str);

    /// Persist the authorized server configuration; `false` rejects suspicious
    /// command/args configuration.
    fn save_server(&self, server_name: &str, cfg: &Map<String, Value>) -> bool;
}

/// Failure returned by an [`OAuthProbe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OAuthProbeFailure {
    /// Human-readable failure message.
    pub message: String,
    /// Whether the server answered `initialize` before failing.
    pub initialized: bool,
    /// Optional machine-readable failure class.
    pub failure_class: Option<String>,
}

/// Live MCP connection probe used by authorization.
pub trait OAuthProbe: Send + Sync {
    /// Connect to the server, initialize, and discover its tools.
    fn probe_tools(
        &self,
        server_name: &str,
        cfg: &Map<String, Value>,
    ) -> Result<Vec<OAuthToolSummary>, OAuthProbeFailure>;
}

/// Unique identifier for one registered OAuth flow within a coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OAuthFlowId(u64);

impl OAuthFlowId {
    /// Raw numeric identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for OAuthFlowId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, formatter)
    }
}

struct OAuthFlowInner {
    hermes_home: String,
    server_name: String,
    status: String,
    authorization_url: Option<String>,
    error: Option<String>,
    tools: Vec<OAuthToolSummary>,
    discovery_error: String,
    cancelled: bool,
    committed: bool,
    worker_done: bool,
    backup: Option<OAuthTokenSnapshot>,
    inherited_backup: Option<OAuthTokenSnapshot>,
    failure_class: Option<String>,
}

/// Shared handle to one registered OAuth attempt.
#[derive(Clone)]
pub struct OAuthFlow {
    id: OAuthFlowId,
    inner: Arc<Mutex<OAuthFlowInner>>,
}

impl std::fmt::Debug for OAuthFlow {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let record = self.lock();
        formatter
            .debug_struct("OAuthFlow")
            .field("id", &self.id)
            .field("server_name", &record.server_name)
            .field("status", &record.status)
            .field("cancelled", &record.cancelled)
            .field("committed", &record.committed)
            .finish_non_exhaustive()
    }
}

impl OAuthFlow {
    fn new(id: OAuthFlowId, hermes_home: &str, server_name: &str) -> Self {
        Self {
            id,
            inner: Arc::new(Mutex::new(OAuthFlowInner {
                hermes_home: hermes_home.to_owned(),
                server_name: server_name.to_owned(),
                status: "starting".to_owned(),
                authorization_url: None,
                error: None,
                tools: Vec::new(),
                discovery_error: String::new(),
                cancelled: false,
                committed: false,
                worker_done: false,
                backup: None,
                inherited_backup: None,
                failure_class: None,
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, OAuthFlowInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn key(&self) -> (String, String) {
        let record = self.lock();
        (record.hermes_home.clone(), record.server_name.clone())
    }

    fn backup(&self) -> Option<OAuthTokenSnapshot> {
        self.lock().backup.clone()
    }

    fn set_backup(&self, backup: OAuthTokenSnapshot) {
        self.lock().backup = Some(backup);
    }

    fn inherited_backup(&self) -> Option<OAuthTokenSnapshot> {
        self.lock().inherited_backup.clone()
    }

    fn set_inherited_backup(&self, backup: Option<OAuthTokenSnapshot>) {
        self.lock().inherited_backup = backup;
    }

    fn set_committed(&self, committed: bool) {
        self.lock().committed = committed;
    }

    fn set_failure_class(&self, failure_class: Option<String>) {
        self.lock().failure_class = failure_class;
    }

    /// Unique flow identifier within its coordinator.
    #[must_use]
    pub fn id(&self) -> OAuthFlowId {
        self.id
    }

    /// Current flow state snapshot.
    #[must_use]
    pub fn snapshot(&self) -> OAuthFlowSnapshot {
        let record = self.lock();
        OAuthFlowSnapshot {
            status: record.status.clone(),
            error: record.error.clone(),
            authorization_url: record.authorization_url.clone(),
        }
    }

    /// Build an attempt view suitable for [`OAuthAttempt::poll`].
    #[must_use]
    pub fn attempt(&self) -> OAuthAttempt {
        let record = self.lock();
        OAuthAttempt {
            auth_url: record.authorization_url.clone().unwrap_or_default(),
            flow: OAuthFlowSnapshot {
                status: record.status.clone(),
                error: record.error.clone(),
                authorization_url: record.authorization_url.clone(),
            },
            tools: record.tools.clone(),
            discovery_error: record.discovery_error.clone(),
            detail: String::new(),
        }
    }

    /// Normalize this flow's current state for polling.
    #[must_use]
    pub fn poll(&self) -> OAuthPollResult {
        self.attempt().poll()
    }

    /// Whether this attempt was canceled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.lock().cancelled
    }

    /// Whether this attempt committed its configuration.
    #[must_use]
    pub fn is_committed(&self) -> bool {
        self.lock().committed
    }

    /// Whether this attempt's worker finished.
    #[must_use]
    pub fn is_worker_done(&self) -> bool {
        self.lock().worker_done
    }

    /// Failure class recorded for this flow, when present.
    #[must_use]
    pub fn failure_class(&self) -> Option<String> {
        self.lock().failure_class.clone()
    }

    /// Record a terminal flow error unless the flow already ended.
    pub fn mark_error(&self, message: &str, cancelled: bool) {
        let mut record = self.lock();
        record.cancelled = record.cancelled || cancelled;
        if matches!(record.status.as_str(), "approved" | "error") {
            return;
        }
        "error".clone_into(&mut record.status);
        record.error = Some(if message.is_empty() {
            EMPTY_FLOW_ERROR_MESSAGE.to_owned()
        } else {
            let end = message.floor_char_boundary(MAX_FLOW_ERROR_BYTES);
            message.get(..end).unwrap_or(message).to_owned()
        });
    }

    /// Mark the flow approved with its discovered tools and discovery error.
    ///
    /// A canceled or already-ended flow cannot transition to `approved`.
    pub fn mark_approved(
        &self,
        tools: Vec<OAuthToolSummary>,
        discovery_error: String,
    ) -> Result<(), McpOAuthError> {
        let mut record = self.lock();
        if record.cancelled {
            return Err(McpOAuthError::AttemptCanceled);
        }
        if record.status == "error" {
            return Err(McpOAuthError::Flow {
                message: "OAuth flow already ended".to_owned(),
                failure_class: None,
            });
        }
        "approved".clone_into(&mut record.status);
        record.error = None;
        record.tools = tools;
        record.discovery_error = discovery_error;
        Ok(())
    }
}

type ActiveFlows = BTreeMap<(String, String), OAuthFlowId>;
type FlowRegistry = BTreeMap<OAuthFlowId, OAuthFlow>;
type ServerLocks = BTreeMap<(String, String), Arc<Mutex<()>>>;

/// Thread-safe in-memory coordinator for MCP OAuth attempt ownership,
/// atomic commit/cancel ordering, rollback, and server-mutation fencing.
pub struct OAuthCoordinator {
    commit_guard: Mutex<()>,
    active: Mutex<ActiveFlows>,
    flows: Mutex<FlowRegistry>,
    server_locks: Mutex<ServerLocks>,
    overflow_server_lock: Arc<Mutex<()>>,
    next_flow_id: AtomicU64,
}

impl Default for OAuthCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl OAuthCoordinator {
    /// Construct an empty coordinator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            commit_guard: Mutex::new(()),
            active: Mutex::new(BTreeMap::new()),
            flows: Mutex::new(BTreeMap::new()),
            server_locks: Mutex::new(BTreeMap::new()),
            overflow_server_lock: Arc::new(Mutex::new(())),
            next_flow_id: AtomicU64::new(1),
        }
    }

    fn lock_commit_guard(&self) -> MutexGuard<'_, ()> {
        self.commit_guard
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_active(&self) -> MutexGuard<'_, ActiveFlows> {
        self.active.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_flows(&self) -> MutexGuard<'_, FlowRegistry> {
        self.flows.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_server_locks(&self) -> MutexGuard<'_, ServerLocks> {
        self.server_locks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn active_owner(&self, hermes_home: &str, server_name: &str) -> Option<OAuthFlowId> {
        let key = (hermes_home.to_owned(), server_name.to_owned());
        let active = self.lock_active();
        active.get(&key).copied()
    }

    fn server_lock(&self, server_name: &str, hermes_home: &str) -> Arc<Mutex<()>> {
        if Self::validate_flow_identity(hermes_home, server_name).is_err() {
            return Arc::clone(&self.overflow_server_lock);
        }
        let key = (hermes_home.to_owned(), server_name.to_owned());
        let mut locks = self.lock_server_locks();
        if let Some(lock) = locks.get(&key) {
            return Arc::clone(lock);
        }
        if locks.len() >= MAX_SERVER_LOCKS {
            locks.retain(|_, lock| Arc::strong_count(lock) > 1);
        }
        if locks.len() >= MAX_SERVER_LOCKS {
            return Arc::clone(&self.overflow_server_lock);
        }
        let lock = Arc::new(Mutex::new(()));
        locks.insert(key, Arc::clone(&lock));
        lock
    }

    fn mark_canceled_unless_committed(flow: &OAuthFlow) -> bool {
        let mut record = flow.lock();
        if record.committed {
            true
        } else {
            record.cancelled = true;
            false
        }
    }

    fn is_terminal_inactive(flow: &OAuthFlow, active: &ActiveFlows) -> bool {
        let record = flow.lock();
        if record.worker_done {
            return true;
        }
        let key = (record.hermes_home.clone(), record.server_name.clone());
        if active.get(&key) == Some(&flow.id()) {
            return false;
        }
        record.cancelled || matches!(record.status.as_str(), "approved" | "error")
    }

    fn validate_flow_identity(hermes_home: &str, server_name: &str) -> Result<(), McpOAuthError> {
        if server_name.len() > MAX_FLOW_SERVER_NAME_BYTES || hermes_home.len() > MAX_FLOW_HOME_BYTES
        {
            return Err(McpOAuthError::CapacityExceeded(format!(
                "MCP OAuth flow identity exceeds the {MAX_FLOW_SERVER_NAME_BYTES}-byte server or {MAX_FLOW_HOME_BYTES}-byte home bound"
            )));
        }
        Ok(())
    }

    /// Number of registered, unfinished flows.
    #[must_use]
    pub fn active_flow_count(&self) -> usize {
        self.lock_flows().len()
    }

    /// Register a new OAuth flow for `(hermes_home, server_name)`.
    ///
    /// A still-running older attempt for the same server is superseded: the new
    /// flow inherits the older attempt's pre-attempt token snapshot and the
    /// older attempt is canceled so it cannot commit later.
    pub fn start_flow(
        &self,
        hermes_home: &str,
        server_name: &str,
    ) -> Result<OAuthFlow, McpOAuthError> {
        Self::validate_flow_identity(hermes_home, server_name)?;
        let key = (hermes_home.to_owned(), server_name.to_owned());
        let commit_guard = self.lock_commit_guard();
        let (flow, older) = {
            let mut registry = self.lock_flows();
            let mut active = self.lock_active();
            if registry.len() >= MAX_ACTIVE_OAUTH_FLOWS {
                registry.retain(|_, candidate| !Self::is_terminal_inactive(candidate, &active));
            }
            if registry.len() >= MAX_ACTIVE_OAUTH_FLOWS {
                return Err(McpOAuthError::CapacityExceeded(format!(
                    "MCP OAuth flow capacity of {MAX_ACTIVE_OAUTH_FLOWS} reached"
                )));
            }
            let flow_id = OAuthFlowId(self.next_flow_id.fetch_add(1, Ordering::Relaxed));
            let flow = OAuthFlow::new(flow_id, hermes_home, server_name);
            let older_id = active.insert(key, flow_id);
            let older = older_id.and_then(|id| registry.get(&id).cloned());
            registry.insert(flow_id, flow.clone());
            (flow, older)
        };
        if let Some(older) = older
            && !older.is_worker_done()
        {
            flow.set_inherited_backup(older.backup());
            let committed = Self::mark_canceled_unless_committed(&older);
            drop(commit_guard);
            if !committed {
                older.mark_error("canceled", true);
            }
        } else {
            drop(commit_guard);
        }
        Ok(flow)
    }

    /// Cancel a flow attempt.
    ///
    /// Returns `true` when the attempt had already committed: the authorization
    /// stays in place. Otherwise the attempt is marked canceled and `false` is
    /// returned.
    pub fn cancel_attempt(&self, flow: &OAuthFlow) -> bool {
        let committed = {
            let _commit_guard = self.lock_commit_guard();
            Self::mark_canceled_unless_committed(flow)
        };
        if committed {
            return true;
        }
        flow.mark_error("canceled", true);
        false
    }

    /// Serialize a config/runtime mutation for `(hermes_home, server_name)` and
    /// cancel any in-flight OAuth attempt for that server before mutating.
    pub fn fence_server_mutation<T>(
        &self,
        server_name: &str,
        hermes_home: &str,
        mutate: impl FnOnce() -> T,
    ) -> T {
        let server_lock = self.server_lock(server_name, hermes_home);
        let (stale_to_cancel, output) = {
            let _server_guard = server_lock.lock().unwrap_or_else(PoisonError::into_inner);
            let _commit_guard = self.lock_commit_guard();
            let key = (hermes_home.to_owned(), server_name.to_owned());
            let stale_id = {
                let mut active = self.lock_active();
                active.remove(&key)
            };
            let stale = stale_id.and_then(|id| self.lock_flows().get(&id).cloned());
            let stale_to_cancel = stale.filter(|flow| !Self::mark_canceled_unless_committed(flow));
            let output = mutate();
            (stale_to_cancel, output)
        };
        if let Some(flow) = stale_to_cancel {
            flow.mark_error("canceled", true);
        }
        output
    }

    fn commit(
        &self,
        server_name: &str,
        cfg: &Map<String, Value>,
        flow: Option<&OAuthFlow>,
        manager: &dyn OAuthServerManager,
    ) -> Result<(), McpOAuthError> {
        let _commit_guard = self.lock_commit_guard();
        if let Some(flow) = flow
            && flow.is_cancelled()
        {
            return Err(McpOAuthError::AttemptCanceled);
        }
        if !manager.save_server(server_name, cfg) {
            return Err(McpOAuthError::ConfigRejected {
                server_name: server_name.to_owned(),
            });
        }
        if let Some(flow) = flow {
            flow.set_committed(true);
        }
        Ok(())
    }

    /// Probe an MCP server and roll back unauthorized or failed attempts.
    ///
    /// The pre-attempt token snapshot and removed server entry are restored
    /// unless a newer attempt owns the same `(hermes_home, server_name)`. An
    /// answer to `initialize` is accepted only when an OAuth token landed; a
    /// missing token raises an `auth_required` flow error and rolls back.
    /// Authorization commits atomically against [`Self::cancel_attempt`].
    pub fn probe_with_rollback(
        &self,
        server_name: &str,
        cfg: &Map<String, Value>,
        hermes_home: &str,
        flow: Option<&OAuthFlow>,
        store: &dyn OAuthTokenStore,
        manager: &dyn OAuthServerManager,
        probe: &dyn OAuthProbe,
    ) -> Result<(), McpOAuthError> {
        if flow.is_some_and(OAuthFlow::is_cancelled) {
            return Err(McpOAuthError::AttemptCanceled);
        }

        let backup = flow
            .and_then(OAuthFlow::inherited_backup)
            .unwrap_or_else(|| store.snapshot(server_name));
        if let Some(flow) = flow {
            flow.set_backup(backup.clone());
        }

        let undo = |previous_entry: Option<&Value>| {
            let _commit_guard = self.lock_commit_guard();
            if let Some(flow) = flow
                && self.active_owner(hermes_home, server_name) != Some(flow.id())
            {
                return;
            }
            store.restore(server_name, &backup);
            manager.restore_entry(server_name, previous_entry, hermes_home);
        };

        let previous_entry = {
            let _commit_guard = self.lock_commit_guard();
            if flow.is_some_and(OAuthFlow::is_cancelled) {
                return Err(McpOAuthError::AttemptCanceled);
            }
            manager.remove(server_name, hermes_home)
        };
        let probe_result = probe.probe_tools(server_name, cfg);
        if flow.is_some_and(OAuthFlow::is_cancelled) {
            undo(previous_entry.as_ref());
            return Err(McpOAuthError::AttemptCanceled);
        }
        match probe_result {
            Ok(tools) => {
                if !store.tokens_present(server_name) {
                    if let Some(flow) = flow {
                        flow.set_failure_class(Some("auth_required".to_owned()));
                    }
                    undo(previous_entry.as_ref());
                    return Err(auth_required_error());
                }
                if let Err(error) = self.commit(server_name, cfg, flow, manager) {
                    undo(previous_entry.as_ref());
                    return Err(error);
                }
                if let Some(flow) = flow {
                    flow.mark_approved(tools, String::new())?;
                }
                Ok(())
            }
            Err(failure) => {
                if failure.initialized && store.tokens_present(server_name) {
                    if let Err(error) = self.commit(server_name, cfg, flow, manager) {
                        undo(previous_entry.as_ref());
                        return Err(error);
                    }
                    if let Some(flow) = flow {
                        flow.mark_approved(Vec::new(), failure.message)?;
                    }
                    Ok(())
                } else {
                    if let Some(flow) = flow {
                        flow.set_failure_class(failure.failure_class.clone());
                    }
                    undo(previous_entry.as_ref());
                    Err(McpOAuthError::Flow {
                        message: failure.message,
                        failure_class: failure.failure_class,
                    })
                }
            }
        }
    }

    /// Remove a finished flow from the coordinator registry and active owner
    /// slot, marking its worker done.
    pub fn finish_flow(&self, flow_id: OAuthFlowId) {
        let _commit_guard = self.lock_commit_guard();
        let removed = {
            let mut registry = self.lock_flows();
            registry.remove(&flow_id)
        };
        let Some(flow) = removed else {
            return;
        };
        let key = flow.key();
        {
            let mut record = flow.lock();
            record.worker_done = true;
        }
        let mut active = self.lock_active();
        if active.get(&key) == Some(&flow_id) {
            active.remove(&key);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use serde_json::json;

    use super::*;

    #[derive(Default)]
    struct FakeBackend {
        entries: Mutex<BTreeMap<(String, String), Value>>,
        tokens: Mutex<BTreeMap<String, Option<String>>>,
        save_accepts: AtomicBool,
        saves: Mutex<Vec<(String, Map<String, Value>)>>,
        removes: AtomicUsize,
    }

    impl FakeBackend {
        fn new() -> Self {
            let backend = Self::default();
            backend.save_accepts.store(true, Ordering::SeqCst);
            backend
        }

        fn with_entry(self, hermes_home: &str, server_name: &str, entry: Value) -> Self {
            self.entries
                .lock()
                .unwrap()
                .insert((hermes_home.to_owned(), server_name.to_owned()), entry);
            self
        }

        fn with_tokens(self, server_name: &str, payload: Option<&str>) -> Self {
            self.tokens
                .lock()
                .unwrap()
                .insert(server_name.to_owned(), payload.map(str::to_owned));
            self
        }

        fn entry(&self, hermes_home: &str, server_name: &str) -> Option<Value> {
            self.entries
                .lock()
                .unwrap()
                .get(&(hermes_home.to_owned(), server_name.to_owned()))
                .cloned()
        }

        fn token_payload(&self, server_name: &str) -> Option<String> {
            self.tokens
                .lock()
                .unwrap()
                .get(server_name)
                .cloned()
                .flatten()
        }

        fn save_count(&self) -> usize {
            self.saves.lock().unwrap().len()
        }

        fn remove_count(&self) -> usize {
            self.removes.load(Ordering::SeqCst)
        }
    }

    impl OAuthTokenStore for FakeBackend {
        fn snapshot(&self, server_name: &str) -> OAuthTokenSnapshot {
            match self.token_payload(server_name) {
                Some(payload) => OAuthTokenSnapshot::from_payload(payload),
                None => OAuthTokenSnapshot::empty(),
            }
        }

        fn restore(&self, server_name: &str, snapshot: &OAuthTokenSnapshot) {
            self.tokens.lock().unwrap().insert(
                server_name.to_owned(),
                snapshot.payload().map(str::to_owned),
            );
        }

        fn tokens_present(&self, server_name: &str) -> bool {
            self.token_payload(server_name)
                .is_some_and(|value| !value.is_empty())
        }
    }

    impl OAuthServerManager for FakeBackend {
        fn remove(&self, server_name: &str, hermes_home: &str) -> Option<Value> {
            self.removes.fetch_add(1, Ordering::SeqCst);
            self.tokens
                .lock()
                .unwrap()
                .insert(server_name.to_owned(), None);
            self.entries
                .lock()
                .unwrap()
                .remove(&(hermes_home.to_owned(), server_name.to_owned()))
        }

        fn restore_entry(&self, server_name: &str, entry: Option<&Value>, hermes_home: &str) {
            if let Some(entry) = entry {
                self.entries
                    .lock()
                    .unwrap()
                    .entry((hermes_home.to_owned(), server_name.to_owned()))
                    .or_insert_with(|| entry.clone());
            }
        }

        fn save_server(&self, server_name: &str, cfg: &Map<String, Value>) -> bool {
            if !self.save_accepts.load(Ordering::SeqCst) {
                return false;
            }
            self.saves
                .lock()
                .unwrap()
                .push((server_name.to_owned(), cfg.clone()));
            true
        }
    }

    struct FakeProbe<F> {
        outcome: F,
    }

    impl<F> FakeProbe<F>
    where
        F: Fn(&str, &Map<String, Value>) -> Result<Vec<OAuthToolSummary>, OAuthProbeFailure>
            + Send
            + Sync,
    {
        fn new(outcome: F) -> Self {
            Self { outcome }
        }
    }

    impl<F> OAuthProbe for FakeProbe<F>
    where
        F: Fn(&str, &Map<String, Value>) -> Result<Vec<OAuthToolSummary>, OAuthProbeFailure>
            + Send
            + Sync,
    {
        fn probe_tools(
            &self,
            server_name: &str,
            cfg: &Map<String, Value>,
        ) -> Result<Vec<OAuthToolSummary>, OAuthProbeFailure> {
            (self.outcome)(server_name, cfg)
        }
    }

    fn test_cfg() -> Map<String, Value> {
        Map::from_iter([(
            "url".to_owned(),
            Value::String("https://mcp.example.invalid/v1".to_owned()),
        )])
    }

    fn tool(name: &str, description: &str) -> OAuthToolSummary {
        OAuthToolSummary {
            name: name.to_owned(),
            description: description.to_owned(),
        }
    }

    #[test]
    fn validate_client_redirect_uri_accepts_explicit_default_http_port() {
        assert_eq!(
            validate_client_redirect_uri("http://127.0.0.1:80/callback").unwrap(),
            "http://127.0.0.1:80/callback"
        );
        assert_eq!(
            validate_client_redirect_uri("http://localhost:80").unwrap(),
            "http://localhost:80/callback"
        );
        assert_eq!(
            validate_client_redirect_uri("http://[::1]:80/cb").unwrap(),
            "http://[::1]:80/cb"
        );
    }

    #[test]
    fn pinned_redirect_port_80_is_accepted() {
        let cfg = json!({"oauth": {"client_id": "client", "redirect_port": 80}});
        assert!(pinned_loopback(&cfg));
        assert_eq!(
            pinned_redirect_uri(&cfg).unwrap(),
            "http://127.0.0.1:80/callback"
        );
        assert_eq!(
            choose_redirect_uri(&cfg, None, 0).unwrap(),
            CallbackSelection {
                redirect_uri: "http://127.0.0.1:80/callback".to_owned(),
                uses_ephemeral: false,
            }
        );
    }

    #[test]
    fn validate_client_redirect_uri_rejects_missing_or_empty_port() {
        for uri in [
            "http://127.0.0.1/callback",
            "http://127.0.0.1:/callback",
            "http://localhost/callback",
            "http://[::1]/callback",
            "http://127.0.0.1:0/callback",
        ] {
            assert!(
                matches!(
                    validate_client_redirect_uri(uri),
                    Err(McpOAuthError::InvalidRedirectUri(_))
                ),
                "{uri} should be rejected"
            );
        }
    }

    #[test]
    fn probe_with_rollback_restores_on_no_token_auth_required() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe = FakeProbe::new(|_, _| Ok(vec![tool("search", "Search notes")]));

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(
            error,
            McpOAuthError::Flow {
                message: AUTH_REQUIRED_MESSAGE.to_owned(),
                failure_class: Some("auth_required".to_owned()),
            }
        );
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        assert_eq!(backend.save_count(), 0);
        assert!(!flow.is_committed());
        assert_eq!(flow.failure_class().as_deref(), Some("auth_required"));
    }

    #[test]
    fn probe_with_rollback_restores_on_probe_error() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe = FakeProbe::new(|_, _| {
            Err(OAuthProbeFailure {
                message: "connection refused".to_owned(),
                initialized: false,
                failure_class: Some("connect_failed".to_owned()),
            })
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(
            error,
            McpOAuthError::Flow {
                message: "connection refused".to_owned(),
                failure_class: Some("connect_failed".to_owned()),
            }
        );
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        assert_eq!(backend.save_count(), 0);
        assert!(!flow.is_committed());
        assert_eq!(flow.failure_class().as_deref(), Some("connect_failed"));
    }

    #[test]
    fn probe_with_rollback_commits_authorization_before_exposing_discovery() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend
                .tokens
                .lock()
                .unwrap()
                .insert("notes".to_owned(), Some("fresh-token".to_owned()));
            Ok(vec![tool("search", "Search notes")])
        });

        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap();

        assert_eq!(backend.save_count(), 1);
        assert_eq!(flow.snapshot().status, "approved");
        let poll = flow.poll();
        assert_eq!(poll.status, "approved");
        assert_eq!(poll.tools, vec!["search".to_owned()]);
        assert_eq!(poll.discovery_error, "");
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("fresh-token")
        );
    }

    #[test]
    fn initialized_failure_with_token_commits_and_records_discovery_error() {
        let backend = FakeBackend::new().with_entry(
            "home",
            "notes",
            json!({"url": "https://mcp.example.invalid/v1"}),
        );
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend
                .tokens
                .lock()
                .unwrap()
                .insert("notes".to_owned(), Some("fresh-token".to_owned()));
            Err(OAuthProbeFailure {
                message: "tools/list failed".to_owned(),
                initialized: true,
                failure_class: None,
            })
        });

        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap();

        assert_eq!(backend.save_count(), 1);
        assert!(flow.is_committed());
        let poll = flow.poll();
        assert_eq!(poll.status, "approved");
        assert_eq!(poll.tools, Vec::<String>::new());
        assert_eq!(poll.discovery_error, "tools/list failed");
    }

    #[test]
    fn cancel_before_commit_aborts_and_rolls_back() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = Arc::new(OAuthCoordinator::new());
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe_flow = flow.clone();
        let probe = FakeProbe::new(move |_, _| {
            probe_backend
                .tokens
                .lock()
                .unwrap()
                .insert("notes".to_owned(), Some("fresh-token".to_owned()));
            assert!(!probe_coordinator.cancel_attempt(&probe_flow));
            Ok(vec![tool("search", "Search notes")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert!(!flow.is_committed());
        assert!(flow.is_cancelled());
        assert_eq!(backend.save_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        assert_eq!(flow.snapshot().status, "error");
        assert_eq!(flow.snapshot().error.as_deref(), Some("canceled"));
    }

    #[test]
    fn cancel_after_commit_keeps_authorization() {
        let backend = FakeBackend::new().with_entry(
            "home",
            "notes",
            json!({"url": "https://mcp.example.invalid/v1"}),
        );
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend
                .tokens
                .lock()
                .unwrap()
                .insert("notes".to_owned(), Some("fresh-token".to_owned()));
            Ok(vec![tool("search", "Search notes")])
        });

        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap();
        assert!(flow.is_committed());
        assert!(coordinator.cancel_attempt(&flow));
        assert_eq!(flow.snapshot().status, "approved");
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("fresh-token")
        );
        assert_eq!(backend.save_count(), 1);
    }

    #[test]
    fn config_rejection_rolls_back_tokens_and_server_entry() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        backend.save_accepts.store(false, Ordering::SeqCst);
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend
                .tokens
                .lock()
                .unwrap()
                .insert("notes".to_owned(), Some("fresh-token".to_owned()));
            Ok(vec![tool("search", "Search notes")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(
            error,
            McpOAuthError::ConfigRejected {
                server_name: "notes".to_owned()
            }
        );
        assert!(!flow.is_committed());
        assert_eq!(backend.save_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
    }

    #[test]
    fn superseded_attempt_inherits_backup_and_cannot_overwrite_newer_tokens() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("original-token"));
        let coordinator = Arc::new(OAuthCoordinator::new());
        let older_flow = coordinator.start_flow("home", "notes").unwrap();

        let newer_flow_slot: Arc<Mutex<Option<OAuthFlow>>> = Arc::new(Mutex::new(None));
        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe_slot = Arc::clone(&newer_flow_slot);
        let older_probe = FakeProbe::new(move |_, _| {
            probe_backend
                .tokens
                .lock()
                .unwrap()
                .insert("notes".to_owned(), Some("older-partial-token".to_owned()));
            let newer = probe_coordinator.start_flow("home", "notes").unwrap();
            *probe_slot.lock().unwrap() = Some(newer);
            Ok(vec![tool("older", "Older attempt tool")])
        });

        let older_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&older_flow),
                &backend,
                &backend,
                &older_probe,
            )
            .unwrap_err();

        assert_eq!(older_error, McpOAuthError::AttemptCanceled);
        assert!(older_flow.is_cancelled());
        // The older attempt must not restore its backup over the newer attempt.
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("older-partial-token")
        );
        let newer_flow = newer_flow_slot
            .lock()
            .unwrap()
            .clone()
            .expect("newer flow registered during older probe");

        let newer_probe = FakeProbe::new(move |_, _| {
            probe_backend
                .tokens
                .lock()
                .unwrap()
                .insert("notes".to_owned(), Some("newer-partial-token".to_owned()));
            Err(OAuthProbeFailure {
                message: "newer probe failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });
        let newer_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&newer_flow),
                &backend,
                &backend,
                &newer_probe,
            )
            .unwrap_err();
        assert_eq!(
            newer_error,
            McpOAuthError::Flow {
                message: "newer probe failed".to_owned(),
                failure_class: None,
            }
        );
        // The newer attempt's inherited backup is the state before either attempt.
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("original-token")
        );
    }

    #[test]
    fn fence_server_mutation_cancels_active_flow_before_mutating() {
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let flow_for_mutation = flow.clone();
        let mutated = coordinator.fence_server_mutation("notes", "home", move || {
            assert!(flow_for_mutation.is_cancelled());
            42
        });
        assert_eq!(mutated, 42);
        assert!(flow.is_cancelled());
        let snapshot = flow.snapshot();
        assert_eq!(snapshot.status, "error");
        assert_eq!(snapshot.error.as_deref(), Some("canceled"));
        assert!(!coordinator.cancel_attempt(&flow));
    }

    #[test]
    fn active_flow_capacity_is_bounded_and_finish_releases_slots() {
        let coordinator = OAuthCoordinator::new();
        let mut started_flows = Vec::with_capacity(MAX_ACTIVE_OAUTH_FLOWS);
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS {
            let flow = coordinator
                .start_flow("home", &format!("server-{index}"))
                .unwrap();
            started_flows.push(flow);
        }
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        let error = coordinator.start_flow("home", "overflow").unwrap_err();
        assert!(matches!(error, McpOAuthError::CapacityExceeded(_)));

        let first_id = started_flows[0].id();
        coordinator.finish_flow(first_id);
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS - 1);
        assert!(started_flows[0].is_worker_done());
        assert!(coordinator.start_flow("home", "replacement").is_ok());
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
    }

    #[test]
    fn probe_with_rollback_returns_canceled_before_removing_or_probing() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        assert!(!coordinator.cancel_attempt(&flow));
        let probe_called = AtomicBool::new(false);
        let probe = FakeProbe::new(|_, _| {
            probe_called.store(true, Ordering::SeqCst);
            Ok(vec![tool("search", "Search notes")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert_eq!(backend.remove_count(), 0);
        assert!(!probe_called.load(Ordering::SeqCst));
        assert_eq!(backend.save_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        assert!(flow.is_cancelled());
        assert!(!flow.is_committed());
    }

    #[test]
    fn stale_undo_after_fence_does_not_overwrite_fenced_mutation() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe_coordinator = &coordinator;
        let probe = FakeProbe::new(move |_, _| {
            probe_coordinator.fence_server_mutation("notes", "home", || {
                probe_backend.entries.lock().unwrap().insert(
                    ("home".to_owned(), "notes".to_owned()),
                    json!({"url": "https://mcp.example.invalid/fenced"}),
                );
                probe_backend
                    .tokens
                    .lock()
                    .unwrap()
                    .insert("notes".to_owned(), Some("fenced-token".to_owned()));
            });
            Ok(vec![tool("fenced", "Fenced tool")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert!(flow.is_cancelled());
        assert_eq!(backend.save_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("fenced-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/fenced"}))
        );
    }

    #[test]
    fn stale_undo_after_superseding_flow_finishes_does_not_overwrite_new_state() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let older_flow = coordinator.start_flow("home", "notes").unwrap();
        let newer_flow_slot: Arc<Mutex<Option<OAuthFlow>>> = Arc::new(Mutex::new(None));
        let probe_backend = &backend;
        let probe_coordinator = &coordinator;
        let probe_slot = Arc::clone(&newer_flow_slot);
        let older_probe = FakeProbe::new(move |_, _| {
            let newer = probe_coordinator.start_flow("home", "notes").unwrap();
            probe_backend
                .tokens
                .lock()
                .unwrap()
                .insert("notes".to_owned(), Some("newer-token".to_owned()));
            probe_backend.entries.lock().unwrap().insert(
                ("home".to_owned(), "notes".to_owned()),
                json!({"url": "https://mcp.example.invalid/newer"}),
            );
            probe_coordinator
                .commit("notes", &test_cfg(), Some(&newer), probe_backend)
                .unwrap();
            newer
                .mark_approved(vec![tool("newer", "Newer tool")], String::new())
                .unwrap();
            probe_coordinator.finish_flow(newer.id());
            *probe_slot.lock().unwrap() = Some(newer);
            Ok(vec![tool("older", "Older tool")])
        });

        let older_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&older_flow),
                &backend,
                &backend,
                &older_probe,
            )
            .unwrap_err();

        assert_eq!(older_error, McpOAuthError::AttemptCanceled);
        assert!(older_flow.is_cancelled());
        assert!(coordinator.active_owner("home", "notes").is_none());
        let newer_flow = newer_flow_slot
            .lock()
            .unwrap()
            .clone()
            .expect("newer flow registered during older probe");
        assert!(newer_flow.is_committed());
        assert_eq!(newer_flow.poll().status, "approved");
        assert_eq!(backend.save_count(), 1);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("newer-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/newer"}))
        );
    }

    #[test]
    fn fence_after_commit_preserves_flow_and_allows_approval() {
        let backend = FakeBackend::new();
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        coordinator
            .commit("notes", &test_cfg(), Some(&flow), &backend)
            .unwrap();
        assert!(flow.is_committed());

        let flow_for_mutation = flow.clone();
        coordinator.fence_server_mutation("notes", "home", move || {
            assert!(!flow_for_mutation.is_cancelled());
        });

        assert!(!flow.is_cancelled());
        assert_eq!(flow.snapshot().status, "starting");
        flow.mark_approved(vec![tool("search", "Search notes")], String::new())
            .unwrap();
        assert_eq!(flow.poll().status, "approved");
    }

    #[test]
    fn mark_approved_rejects_canceled_flow() {
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        coordinator.fence_server_mutation("notes", "home", || {});
        assert!(flow.is_cancelled());
        let error = flow
            .mark_approved(vec![tool("search", "Search notes")], String::new())
            .unwrap_err();
        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert_eq!(flow.snapshot().status, "error");
    }

    #[test]
    fn server_locks_prune_unreferenced_entries_and_fall_back_to_overflow() {
        let coordinator = OAuthCoordinator::new();
        let pinned = coordinator.server_lock("pinned", "home");
        for index in 0..MAX_SERVER_LOCKS - 1 {
            let lock = coordinator.server_lock(&format!("server-{index}"), "home");
            drop(lock);
        }
        assert_eq!(coordinator.lock_server_locks().len(), MAX_SERVER_LOCKS);

        let replacement = coordinator.server_lock("replacement", "home");
        {
            let locks = coordinator.lock_server_locks();
            assert_eq!(locks.len(), 2);
            assert!(Arc::ptr_eq(
                &pinned,
                locks
                    .get(&("home".to_owned(), "pinned".to_owned()))
                    .expect("pinned lock retained")
            ));
            assert!(locks.contains_key(&("home".to_owned(), "replacement".to_owned())));
        }
        assert!(!Arc::ptr_eq(&pinned, &replacement));
        drop(pinned);
        drop(replacement);

        let saturated = OAuthCoordinator::new();
        let held: Vec<_> = (0..MAX_SERVER_LOCKS)
            .map(|index| saturated.server_lock(&format!("held-{index}"), "home"))
            .collect();
        for lock in &held {
            assert_eq!(Arc::strong_count(lock), 2);
        }
        assert_eq!(saturated.lock_server_locks().len(), MAX_SERVER_LOCKS);
        let overflow = saturated.server_lock("overflow", "home");
        assert!(Arc::ptr_eq(&overflow, &saturated.overflow_server_lock));
        assert_eq!(saturated.lock_server_locks().len(), MAX_SERVER_LOCKS);
        drop(held);

        let after_release = saturated.server_lock("after-release", "home");
        assert!(!Arc::ptr_eq(
            &after_release,
            &saturated.overflow_server_lock
        ));
        assert_eq!(saturated.lock_server_locks().len(), 1);
    }

    #[test]
    fn server_locks_route_oversized_identities_to_overflow() {
        let coordinator = OAuthCoordinator::new();
        let oversized_server = "s".repeat(MAX_FLOW_SERVER_NAME_BYTES + 1);
        let server_overflow = coordinator.server_lock(&oversized_server, "home");
        assert!(Arc::ptr_eq(
            &server_overflow,
            &coordinator.overflow_server_lock
        ));
        assert_eq!(coordinator.lock_server_locks().len(), 0);

        let oversized_home = "h".repeat(MAX_FLOW_HOME_BYTES + 1);
        let home_overflow = coordinator.server_lock("notes", &oversized_home);
        assert!(Arc::ptr_eq(
            &home_overflow,
            &coordinator.overflow_server_lock
        ));
        assert_eq!(coordinator.lock_server_locks().len(), 0);
    }

    #[test]
    fn start_flow_evicts_superseded_and_terminal_inactive_flows() {
        let superseding = OAuthCoordinator::new();
        for _ in 0..MAX_ACTIVE_OAUTH_FLOWS {
            superseding.start_flow("home", "notes").unwrap();
        }
        assert_eq!(superseding.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        let latest = superseding.start_flow("home", "notes").unwrap();
        assert_eq!(superseding.active_owner("home", "notes"), Some(latest.id()));
        assert_eq!(superseding.active_flow_count(), 2);

        let capped = OAuthCoordinator::new();
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS {
            capped
                .start_flow("home", &format!("server-{index}"))
                .unwrap();
        }
        assert_eq!(capped.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS / 2 {
            capped.fence_server_mutation(&format!("server-{index}"), "home", || {});
        }
        assert_eq!(capped.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        capped.start_flow("home", "replacement").unwrap();
        assert_eq!(
            capped.active_flow_count(),
            MAX_ACTIVE_OAUTH_FLOWS - MAX_ACTIVE_OAUTH_FLOWS / 2 + 1
        );
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS - MAX_ACTIVE_OAUTH_FLOWS / 2 - 1 {
            capped
                .start_flow("home", &format!("extra-{index}"))
                .unwrap();
        }
        assert_eq!(capped.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        let error = capped.start_flow("home", "over-capacity").unwrap_err();
        assert!(matches!(error, McpOAuthError::CapacityExceeded(_)));
    }
}
