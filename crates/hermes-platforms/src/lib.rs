//! `hermes-platforms`: production-grade, pure-Rust adapters for extended chat
//! platforms.
//!
//! The crate ships two adapters on top of the shared
//! [`hermes_gateway::PlatformAdapter`] contract:
//!
//! - [`whatsapp`]: WhatsApp Cloud API (Graph API `v21.0`) with webhook
//!   challenge and `X-Hub-Signature-256` verification, inbound message
//!   parsing, pairing-gated senders, and chunked outbound text delivery;
//! - [`msgraph`]: Microsoft Graph / Teams change notifications with
//!   `clientState` verification, subscription-token validation, and outbound
//!   plain-text chat/channel messages.
//!
//! [`delivery`] provides the shared outbound plumbing: UTF-8-boundary-safe
//! text chunking, a bounded idempotent delivery ledger, and a media sniffer
//! that rejects executable/HTML polyglot payloads.
//!
//! Security invariants (mirroring `hermes-gateway`):
//!
//! - every outbound URL is resolved and validated with
//!   [`SsrfPolicy::resolve_and_validate_url`] and the connection is pinned to
//!   the vetted addresses;
//! - HTTP clients disable redirects so an approved URL cannot bounce a request
//!   into a private address;
//! - bearer tokens and secrets are held in [`Zeroizing`] buffers and never
//!   appear in `Debug` output;
//! - webhook token and signature comparisons use
//!   [`Redactor::constant_time_eq`] so they do not leak timing information;
//! - inbound senders are admitted only through a per-platform
//!   [`PairingGate`].

#![forbid(unsafe_code)]

pub mod delivery;
pub mod msgraph;
pub mod whatsapp;

use std::fmt;
use std::net::SocketAddr;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{IntoPairingGate, OutboundMessage};
use hermes_security::{PairingGate, Redactor, SsrfPolicy};
use serde::Serialize;
use url::Url;

pub use delivery::{
    DeliveryLedger, DeliveryRecord, DeliveryStatus, MAX_LEDGER_ENTRIES, MediaKind,
    chunk_platform_text, sniff_media_kind, validate_media_payload,
};
pub use msgraph::{MsGraphAdapter, MsGraphConfig};
pub use whatsapp::{WhatsAppAdapter, WhatsAppConfig};

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Maximum number of raw bytes streamed from an upstream error response body.
pub(crate) const MAX_ERROR_BODY_BYTES: usize = 8_192;

/// Maximum number of characters of an upstream response body echoed in errors.
pub(crate) const MAX_ERROR_BODY_CHARS: usize = 512;

/// Validate a non-empty, bounded, control-character-free configuration field.
pub(crate) fn validate_identity_field(
    kind: &str,
    value: &str,
    max_chars: usize,
) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if value.chars().count() > max_chars {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {max_chars} characters"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain control characters"
        )));
    }
    Ok(())
}

/// Validate platform identity and non-empty addressing for an outbound message.
pub(crate) fn validate_outbound(
    msg: &OutboundMessage,
    expected_platform: &str,
) -> HermesResult<()> {
    if !msg.platform.eq_ignore_ascii_case(expected_platform) {
        return Err(HermesError::Validation(format!(
            "expected platform '{expected_platform}', got '{}'",
            msg.platform
        )));
    }
    if msg.channel_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "outbound channel id must not be empty".to_owned(),
        ));
    }
    if msg.text.is_empty() {
        return Err(HermesError::Validation(
            "outbound message text must not be empty".to_owned(),
        ));
    }
    Ok(())
}

/// Shared, cloneable pairing-gate holder used by every adapter in this crate.
#[derive(Clone)]
pub(crate) struct PairingAuth {
    gate: Arc<RwLock<PairingGate>>,
}

impl PairingAuth {
    /// Build shared auth state from a gate or raw pairing secret.
    pub(crate) fn new(pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Ok(Self {
            gate: Arc::new(RwLock::new(pairing.into_pairing_gate()?)),
        })
    }

    /// Authorize a sender on a platform or return a security refusal.
    pub(crate) fn authorize(&self, platform: &str, sender_id: &str) -> HermesResult<()> {
        if self.is_authorized(platform, sender_id) {
            Ok(())
        } else {
            Err(HermesError::Security(format!(
                "sender '{sender_id}' is not paired for platform '{platform}'"
            )))
        }
    }

    /// Whether a sender has completed pairing on a platform.
    pub(crate) fn is_authorized(&self, platform: &str, sender_id: &str) -> bool {
        if sender_id.trim().is_empty() {
            return false;
        }
        self.read_gate().is_authorized(platform, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub(crate) fn issue_code(&self) -> HermesResult<String> {
        self.write_gate().issue_code()
    }

    /// Redeem a pairing code for a sender.
    pub(crate) fn pair(&self, platform: &str, sender_id: &str, code: &str) -> HermesResult<()> {
        self.write_gate().pair(platform, sender_id, code)
    }

    /// Acquire the gate for reading, recovering from lock poisoning.
    fn read_gate(&self) -> RwLockReadGuard<'_, PairingGate> {
        match self.gate.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Acquire the gate for mutation, recovering from lock poisoning.
    fn write_gate(&self) -> RwLockWriteGuard<'_, PairingGate> {
        match self.gate.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl fmt::Debug for PairingAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PairingAuth")
            .finish_non_exhaustive()
    }
}

/// Build a redirect-disabled, proxy-bypass-immune HTTP client whose DNS answers
/// are pinned to SSRF-vetted addresses, closing the rebinding window between
/// validation and connection.
pub(crate) fn pinned_http_client(
    domain: Option<&str>,
    addrs: &[SocketAddr],
) -> HermesResult<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(30));
    if let Some(domain) = domain {
        builder = builder.resolve_to_addrs(domain, addrs);
    }
    builder.build().map_err(|error| {
        HermesError::Provider(format!(
            "failed to build pinned platform HTTP client: {}",
            error.without_url()
        ))
    })
}

/// Resolve, validate, and pin the destination of an outbound URL.
pub(crate) async fn resolve_and_validate(
    target: &str,
    allow_private: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    let owned = target.to_owned();
    tokio::task::spawn_blocking(move || SsrfPolicy::resolve_and_validate_url(&owned, allow_private))
        .await
        .map_err(|error| HermesError::Protocol(format!("DNS resolution task failed: {error}")))?
}

/// Read at most `max_bytes` from an HTTP error response using streaming chunks
/// so an oversized upstream error payload cannot cause unbounded allocation.
async fn read_error_body_bounded(mut response: reqwest::Response, max_bytes: usize) -> String {
    let mut bytes = Vec::new();
    while bytes.len() < max_bytes {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                let remaining = max_bytes.saturating_sub(bytes.len());
                let take = chunk.len().min(remaining);
                bytes.extend_from_slice(&chunk[..take]);
                if bytes.len() >= max_bytes {
                    break;
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Scrub secrets and any echoed `bearer_token` from an upstream error string
/// before bounding it to [`MAX_ERROR_BODY_CHARS`].
fn scrub_error_preview(raw: &str, bearer_token: &str) -> String {
    let stripped = if bearer_token.is_empty() {
        raw.to_owned()
    } else {
        raw.replace(bearer_token, "[REDACTED]")
    };
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(MAX_ERROR_BODY_CHARS).collect()
}

/// POST a JSON payload with a bearer token, translating transport and HTTP
/// failures into bounded, secret-redacted provider errors without echoing
/// credential-bearing URLs or tokens.
pub(crate) async fn post_bearer_json<B: Serialize>(
    client: &reqwest::Client,
    url: &str,
    bearer_token: &str,
    payload: &B,
    operation: &str,
) -> HermesResult<()> {
    let response = client
        .post(url)
        .bearer_auth(bearer_token)
        .json(payload)
        .send()
        .await
        .map_err(|error| {
            let detail = scrub_error_preview(&error.without_url().to_string(), bearer_token);
            HermesError::Provider(format!("{operation} transport failure: {detail}"))
        })?;

    let status = response.status();
    if status.is_success() {
        return Ok(());
    }
    let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
    let preview = scrub_error_preview(&body, bearer_token);
    Err(HermesError::Provider(format!(
        "{operation} returned HTTP {status}: {preview}"
    )))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
pub(crate) mod testutil {
    //! Shared test helpers: a capturing Axum mock HTTP server.

    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::header::AUTHORIZATION;
    use axum::http::{HeaderMap, Method, StatusCode, Uri};
    use axum::routing::post;
    use serde_json::Value;
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;

    /// One captured HTTP request made by an adapter under test.
    #[derive(Debug, Clone)]
    pub(crate) struct CapturedRequest {
        /// HTTP method as text (for example `POST`).
        pub(crate) method: String,
        /// Request path (for example `/1234567890/messages`).
        pub(crate) path: String,
        /// Raw `Authorization` header, when present.
        pub(crate) authorization: Option<String>,
        /// Request body parsed as JSON (`Null` when not valid JSON).
        pub(crate) body: Value,
    }

    /// Local Axum server that records every POST it receives.
    pub(crate) struct MockServer {
        /// Bound loopback address of the server.
        pub(crate) address: SocketAddr,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
        _task: JoinHandle<()>,
    }

    impl MockServer {
        /// Spawn a mock server on a random loopback port that always answers
        /// with `status`.
        pub(crate) async fn spawn(status: StatusCode) -> Self {
            let requests: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
            let requests_for_handler = requests.clone();
            let app = Router::new().route(
                "/{*path}",
                post(
                    move |method: Method, uri: Uri, headers: HeaderMap, body: Bytes| {
                        let requests = requests_for_handler.clone();
                        async move {
                            let parsed =
                                serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
                            requests
                                .lock()
                                .expect("mock request log is not poisoned")
                                .push(CapturedRequest {
                                    method: method.to_string(),
                                    path: uri.path().to_owned(),
                                    authorization: headers
                                        .get(AUTHORIZATION)
                                        .and_then(|value| value.to_str().ok())
                                        .map(str::to_owned),
                                    body: parsed,
                                });
                            status
                        }
                    },
                ),
            );
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("mock server binds a loopback port");
            let address = listener
                .local_addr()
                .expect("mock server reports its address");
            let task = tokio::spawn(async move {
                axum::serve(listener, app)
                    .await
                    .expect("mock server serves until the test ends");
            });
            Self {
                address,
                requests,
                _task: task,
            }
        }

        /// Snapshot of every request captured so far.
        pub(crate) fn captured(&self) -> Vec<CapturedRequest> {
            self.requests
                .lock()
                .expect("mock request log is not poisoned")
                .clone()
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::post;
    use serde_json::json;
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn post_bearer_json_bounds_and_redacts_error_bodies() {
        let bearer = "wa-custom-bearer-secret-9876543210";
        let api_key = "sk-proj_1234567890abcdefghijklmnop";
        let huge_tail = "Z".repeat(65_536);
        let response_body = format!(
            "upstream rejected token {bearer} and key {api_key} with \"password\": \"top_secret_pw_123\" {huge_tail}"
        );

        let body_for_route = response_body.clone();
        let app = Router::new().route(
            "/fail",
            post(move || {
                let payload = body_for_route.clone();
                async move { (StatusCode::BAD_GATEWAY, payload) }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = pinned_http_client(None, &[addr]).unwrap();
        let url = format!("http://{addr}/fail");
        let err = post_bearer_json(
            &client,
            &url,
            bearer,
            &json!({"msg": "hi"}),
            "platform test",
        )
        .await
        .unwrap_err();

        let msg = err.to_string();
        assert!(matches!(err, HermesError::Provider(_)), "{msg}");
        assert!(msg.contains("502"), "{msg}");
        assert!(!msg.contains(bearer), "bearer token leaked: {msg}");
        assert!(!msg.contains(api_key), "API key leaked: {msg}");
        assert!(
            !msg.contains("top_secret_pw_123"),
            "password field leaked: {msg}"
        );
        assert!(
            msg.contains("[REDACTED]"),
            "expected redaction marker: {msg}"
        );
        assert!(
            msg.chars().count() <= MAX_ERROR_BODY_CHARS + 128,
            "error body not bounded: len={}",
            msg.chars().count()
        );
    }
}
