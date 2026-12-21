//! `hermes-platforms`: production-grade, pure-Rust adapters for extended chat
//! platforms.
//!
//! The crate ships nineteen adapters on top of the shared
//! [`hermes_gateway::PlatformAdapter`] contract:
//!
//! - [`whatsapp`]: WhatsApp Cloud API (Graph API `v21.0`) with webhook
//!   challenge and `X-Hub-Signature-256` verification, inbound message
//!   parsing, pairing-gated senders, and chunked outbound text delivery;
//! - [`msgraph`]: Microsoft Graph / Teams change notifications with
//!   `clientState` verification, subscription-token validation, and outbound
//!   plain-text chat/channel messages;
//! - [`ntfy`]: self-hosted ntfy notifications with SSRF-validated server URLs,
//!   strictly validated topics, and chunked plain-text publishing;
//! - [`matrix`]: self-hosted Matrix Client-Server `m.room.message` delivery
//!   with strictly validated room ids, SSRF-validated homeserver URLs, and
//!   chunked sends under unique transaction ids;
//! - [`mattermost`]: self-hosted Mattermost REST API v4 post delivery with
//!   strictly validated channel ids, SSRF-validated server URLs, optional
//!   thread replies, and chunked JSON sends;
//! - [`signal`]: signal-cli REST bridge delivery with validated E.164 and
//!   group targets, optional zeroizing bridge credentials, envelope parsing,
//!   and chunked `/v2/send` requests;
//! - [`google_chat`]: Google Chat API v1 message creation with strict space
//!   and thread resource names, constant-time callback-token verification, and
//!   chunked JSON sends;
//! - [`line`]: LINE Messaging API v2 push/reply delivery with constant-time
//!   `X-Line-Signature` verification, validated user/group/room ids, and
//!   five-message API batches;
//! - [`bluebubbles`]: BlueBubbles REST text delivery with validated chat GUIDs,
//!   constant-time webhook credentials, and redacted password query handling;
//! - [`sms`]: Twilio Messages delivery with strict account/phone validation,
//!   constant-time `X-Twilio-Signature` verification, and chunked form sends;
//! - [`email`]: HTTP email-gateway delivery with header-injection defenses,
//!   constant-time webhook secrets, and optional subject/threading fields;
//! - [`irc`]: RFC 1459/IRCv3 parsing and formatting with strict nick/channel
//!   grammars, byte-bounded `PRIVMSG` splitting, and a validated relay;
//! - [`simplex`]: SimpleX bridge delivery with strict `@contact`/`#group`
//!   targets, command-injection defenses, and `newChatItem` event parsing;
//! - [`dingtalk`]: DingTalk custom robots with timestamped HMAC-SHA256
//!   signatures, replay bounds, and validated conversation identifiers;
//! - [`feishu`]: Feishu / Lark event callbacks with SHA-256 signatures,
//!   verification-token checks, challenge handling, and tenant-token sends;
//! - [`wecom`]: WeCom callbacks with pure-Rust SHA-1 `msg_signature`
//!   verification, DOCTYPE-free XML parsing, and recipient validation;
//! - [`weixin`]: Weixin Official Account callbacks with SHA-1 signatures,
//!   bounded entity-free XML parsing, and custom-message delivery;
//! - [`qq`]: QQ Bot v2 delivery with pure-Rust Ed25519 or HMAC-SHA256
//!   signature verification and opcode 13 validation handling;
//! - [`home_assistant`]: Home Assistant notify and Assist calls with strict
//!   `domain.service` grammar and constant-time webhook secrets.
//!
//! [`delivery`] provides the shared outbound plumbing: UTF-8-boundary-safe
//! text chunking, a bounded idempotent delivery ledger, a media sniffer that
//! rejects executable/HTML polyglot payloads, and outbound marker, profile
//! export, and media-file path safety enforced with
//! [`hermes_security::OutboundSafetyPolicy`].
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

/// BlueBubbles Private/REST outbound adapter.
pub mod bluebubbles;
pub mod delivery;
/// DingTalk custom robot adapter.
pub mod dingtalk;
/// HTTP email-gateway and webhook-ingress adapter.
pub mod email;
/// Feishu / Lark Open Platform adapter.
pub mod feishu;
/// Google Chat API v1 adapter.
pub mod google_chat;
/// Home Assistant notify and Assist adapter.
pub mod home_assistant;
/// IRC protocol parser, formatter, and relay adapter.
pub mod irc;
/// LINE Messaging API v2 adapter.
pub mod line;
/// Self-hosted Matrix Client-Server outbound adapter.
pub mod matrix;
/// Self-hosted Mattermost REST API v4 outbound adapter.
pub mod mattermost;
pub mod msgraph;
/// Self-hosted ntfy notification adapter.
pub mod ntfy;
/// QQ Bot Open API v2 adapter.
pub mod qq;
/// signal-cli REST bridge adapter.
pub mod signal;
/// SimpleX Chat bridge adapter.
pub mod simplex;
/// Twilio SMS adapter.
pub mod sms;
/// WeCom (WeChat Work) adapter.
pub mod wecom;
/// Weixin Official Account adapter.
pub mod weixin;
pub mod whatsapp;

use std::fmt;
use std::net::SocketAddr;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{IntoPairingGate, OutboundMessage};
use hermes_security::{PairingGate, Redactor, SsrfPolicy};
use serde::Serialize;
use serde_json::Value;
use url::Url;

pub use bluebubbles::{BlueBubblesAdapter, BlueBubblesConfig};
pub use delivery::{
    DEFAULT_LONG_REPLY_PREVIEW_CHARS, DEFAULT_MAX_INLINE_CHUNKS, DeliveryLedger, DeliveryRecord,
    DeliveryStatus, LONG_REPLY_CONTENT_TYPE, LongReplyPlan, MAX_LEDGER_ENTRIES,
    MAX_LONG_REPLY_BYTES, MediaKind, SafeProfileExportFile, ValidatedOutboundMedia,
    chunk_platform_text, extract_safe_media_markers_with_policy,
    filter_safe_media_markers_with_policy, open_safe_profile_export_files, plan_long_reply,
    read_safe_outbound_media_file, read_safe_outbound_media_file_with_secrets,
    sanitize_attachment_stem, sniff_media_kind, validate_media_payload,
    write_long_reply_attachment,
};
pub use dingtalk::{DingTalkAdapter, DingTalkConfig};
pub use email::{EmailAdapter, EmailConfig, EmailInbound};
pub use feishu::{FeishuAdapter, FeishuConfig};
pub use google_chat::{GoogleChatAdapter, GoogleChatConfig};
pub use home_assistant::{HomeAssistantAdapter, HomeAssistantConfig};
pub use irc::{IrcAdapter, IrcConfig, IrcMessage};
pub use line::{LineAdapter, LineConfig};
pub use matrix::{MatrixAdapter, MatrixConfig};
pub use mattermost::{MattermostAdapter, MattermostConfig};
pub use msgraph::{MsGraphAdapter, MsGraphConfig};
pub use ntfy::{NtfyAdapter, NtfyConfig};
pub use qq::{QqAdapter, QqConfig};
pub use signal::{SignalAdapter, SignalConfig};
pub use simplex::{SimpleXAdapter, SimpleXConfig};
pub use sms::{SmsAdapter, SmsConfig};
pub use wecom::{WecomAdapter, WecomConfig, WecomEncryptedEnvelope};
pub use weixin::{WeixinAdapter, WeixinConfig};
pub use whatsapp::{WhatsAppAdapter, WhatsAppConfig};

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Maximum number of raw bytes streamed from an upstream error response body.
pub(crate) const MAX_ERROR_BODY_BYTES: usize = 8_192;

/// Maximum number of raw bytes read from a successful response to inspect an
/// application-level error envelope.
pub(crate) const MAX_APPLICATION_BODY_BYTES: usize = 64 * 1024;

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
///
/// Media-unaware platforms reject any nonempty `msg.media` before the adapter
/// performs network I/O, so attachments are never silently dropped.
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
            "outbound message channel id must not be empty".to_owned(),
        ));
    }
    if !msg.media.is_empty() {
        return Err(HermesError::Validation(format!(
            "{expected_platform} does not support outbound media attachments"
        )));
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

/// Maximum concurrent blocking DNS lookups across platform transports.
const DNS_LOOKUP_CONCURRENCY: usize = 16;

/// Timeout applied separately to acquiring a DNS lookup slot and awaiting DNS resolution.
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

static DNS_SEMAPHORE: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(DNS_LOOKUP_CONCURRENCY);

/// Build a redirect-disabled, proxy-bypass-immune HTTP client whose DNS answers
/// are pinned to SSRF-vetted addresses, closing the rebinding window between
/// validation and connection.
pub(crate) fn pinned_http_client(
    domain: Option<&str>,
    addrs: &[SocketAddr],
) -> HermesResult<reqwest::Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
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

/// Resolve, validate, and pin the destination of an outbound URL under a bounded
/// concurrency semaphore and timeout.
pub(crate) async fn resolve_and_validate(
    target: &str,
    allow_private: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    let owned = target.to_owned();
    let permit = tokio::time::timeout(DNS_LOOKUP_TIMEOUT, DNS_SEMAPHORE.acquire())
        .await
        .map_err(|_| HermesError::Timeout("timed out waiting for a DNS lookup slot".to_owned()))?
        .map_err(|error| HermesError::Protocol(format!("DNS lookup semaphore failed: {error}")))?;
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        SsrfPolicy::resolve_and_validate_url(&owned, allow_private)
            .map_err(|error| sanitize_url_error(error, &owned))
    });
    tokio::time::timeout(DNS_LOOKUP_TIMEOUT, handle)
        .await
        .map_err(|_| HermesError::Timeout("DNS lookup timed out".to_owned()))?
        .map_err(|error| HermesError::Protocol(format!("DNS resolution task failed: {error}")))?
}

fn sanitize_url_message(message: &str, raw_url: &str) -> String {
    let mut sanitized = message.to_owned();
    if !raw_url.is_empty() {
        let trimmed = raw_url.trim();
        let parsed = Url::parse(trimmed).ok();
        let replacement = parsed.as_ref().map_or_else(
            || "[REDACTED_URL]".to_owned(),
            |url| {
                if url.cannot_be_a_base() {
                    return "[REDACTED_URL]".to_owned();
                }
                match url.host_str() {
                    Some(host) => match url.port() {
                        Some(port) => format!("{}://{host}:{port}", url.scheme()),
                        None => format!("{}://{host}", url.scheme()),
                    },
                    None => "[REDACTED_URL]".to_owned(),
                }
            },
        );
        sanitized = sanitized.replace(raw_url, &replacement);
        if trimmed != raw_url {
            sanitized = sanitized.replace(trimmed, &replacement);
        }
        if let Some(url) = parsed {
            sanitized = sanitized.replace(url.as_str(), &replacement);
            if let Some(query) = url.query().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("?{query}"), "");
                sanitized = sanitized.replace(query, "[REDACTED]");
            }
            if let Some(fragment) = url.fragment().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("#{fragment}"), "");
                sanitized = sanitized.replace(fragment, "[REDACTED]");
            }
            if !url.username().is_empty() || url.password().is_some() {
                let authority = match url.password() {
                    Some(password) => format!("{}:{password}@", url.username()),
                    None => format!("{}@", url.username()),
                };
                sanitized = sanitized.replace(&authority, "");
                if let Some(password) = url.password().filter(|value| !value.is_empty()) {
                    sanitized = sanitized.replace(password, "[REDACTED]");
                }
            }
        }
    }
    Redactor::redact_text(&sanitized, None)
}

pub(crate) fn sanitize_url_error(error: HermesError, raw_url: &str) -> HermesError {
    match error {
        HermesError::Security(message) => {
            HermesError::Security(sanitize_url_message(&message, raw_url))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_url_message(&message, raw_url))
        }
        HermesError::Provider(message) => {
            HermesError::Provider(sanitize_url_message(&message, raw_url))
        }
        HermesError::Protocol(message) => {
            HermesError::Protocol(sanitize_url_message(&message, raw_url))
        }
        HermesError::Config(message) => {
            HermesError::Config(sanitize_url_message(&message, raw_url))
        }
        HermesError::Tool(message) => HermesError::Tool(sanitize_url_message(&message, raw_url)),
        other => other,
    }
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

/// Extract a non-zero integer application error code from a JSON response body.
///
/// Empty, non-JSON, and non-object bodies yield `None`, so 2xx responses
/// without an application envelope remain successful. A present integer field
/// that is nonzero always yields `Some`, so callers fail closed.
pub(crate) fn application_error_code(body: &str, field: &str) -> Option<i64> {
    let body = body.trim();
    if body.is_empty() {
        return None;
    }
    serde_json::from_str::<Value>(body)
        .ok()?
        .get(field)
        .and_then(Value::as_i64)
        .filter(|code| *code != 0)
}

/// Scrub secrets and any echoed `bearer_token` from an upstream error string
/// before bounding it to [`MAX_ERROR_BODY_CHARS`].
pub(crate) fn scrub_error_preview(raw: &str, bearer_token: &str) -> String {
    let stripped = if bearer_token.is_empty() {
        raw.to_owned()
    } else {
        raw.replace(bearer_token, "[REDACTED]")
    };
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(MAX_ERROR_BODY_CHARS).collect()
}

/// Render a server URL as `scheme://host[:port]path` for `Debug` output,
/// dropping any userinfo, query, or fragment that could leak credentials.
pub(crate) fn scrub_url_for_debug(raw: &str) -> String {
    let Ok(url) = Url::parse(raw) else {
        return "[REDACTED_URL]".to_owned();
    };
    let Some(host) = url.host_str().filter(|host| !host.is_empty()) else {
        return "[REDACTED_URL]".to_owned();
    };
    let port = match url.port() {
        Some(port) => format!(":{port}"),
        None => String::new(),
    };
    format!("{}://{host}{port}{}", url.scheme(), url.path())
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
        /// Raw query string, when present.
        pub(crate) query: Option<String>,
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
        /// with `status` and an empty body.
        pub(crate) async fn spawn(status: StatusCode) -> Self {
            Self::spawn_with_body(status, "").await
        }

        /// Spawn a mock server on a random loopback port that always answers
        /// with `status` and the supplied response body.
        pub(crate) async fn spawn_with_body(status: StatusCode, body: impl Into<String>) -> Self {
            let response_body = body.into();
            let requests: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
            let requests_for_handler = requests.clone();
            let body_for_handler = response_body.clone();
            let app = Router::new().route(
                "/{*path}",
                post(
                    move |method: Method, uri: Uri, headers: HeaderMap, body: Bytes| {
                        let requests = requests_for_handler.clone();
                        let response_body = body_for_handler.clone();
                        async move {
                            let parsed =
                                serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
                            requests
                                .lock()
                                .expect("mock request log is not poisoned")
                                .push(CapturedRequest {
                                    method: method.to_string(),
                                    path: uri.path().to_owned(),
                                    query: uri.query().map(str::to_owned),
                                    authorization: headers
                                        .get(AUTHORIZATION)
                                        .and_then(|value| value.to_str().ok())
                                        .map(str::to_owned),
                                    body: parsed,
                                });
                            (status, response_body)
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
        let bearer = format!("{}-custom-{}-{}", "wa", "bearer", "placeholder");
        let api_key = format!("{}-proj_{}{}", "sk", "1234567890", "abcdefghijklmnop");
        let password_value = format!("{}_{}", "top-secret", "placeholder");
        let huge_tail = "Z".repeat(65_536);
        let response_body = format!(
            "upstream rejected token {bearer} and key {api_key} with \"password\": \"{password_value}\" {huge_tail}"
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
            &bearer,
            &json!({"msg": "hi"}),
            "platform test",
        )
        .await
        .unwrap_err();

        let msg = err.to_string();
        assert!(matches!(err, HermesError::Provider(_)), "{msg}");
        assert!(msg.contains("502"), "{msg}");
        assert!(!msg.contains(&bearer), "bearer token leaked: {msg}");
        assert!(!msg.contains(&api_key), "API key leaked: {msg}");
        assert!(
            !msg.contains(&password_value),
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

    #[tokio::test]
    async fn resolve_and_validate_sanitizes_credentials_and_query() {
        let raw = "https://user:pw_plat_secret@10.0.0.5/hook?token=tok_plat_88#frag";
        let err = resolve_and_validate(raw, false)
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("pw_plat_secret"), "{err}");
        assert!(!err.contains("tok_plat_88"), "{err}");
        assert!(!err.contains("user:"), "{err}");
        assert!(!err.contains("frag"), "{err}");
    }

    #[test]
    fn validate_outbound_rejects_media_on_every_media_unaware_platform() {
        let platforms = [
            "whatsapp",
            "msgraph",
            "mattermost",
            "ntfy",
            "matrix",
            "signal",
            "google_chat",
            "line",
            "bluebubbles",
            "sms",
            "email",
            "irc",
            "simplex",
            "dingtalk",
            "feishu",
            "wecom",
            "weixin",
            "qq",
            "home_assistant",
        ];
        assert_eq!(platforms.len(), 19);
        for platform in platforms {
            assert!(
                validate_outbound(
                    &OutboundMessage::new(platform, "channel-1", "summary text"),
                    platform,
                )
                .is_ok(),
                "{platform}: valid text rejected"
            );
            let mut text_and_media = OutboundMessage::new(platform, "channel-1", "summary text");
            text_and_media
                .media
                .push("https://example.com/chart.png".to_owned());
            let mut media_only = OutboundMessage::new(platform, "channel-1", "");
            media_only.media.push("/tmp/secret-chart.png".to_owned());
            for message in [text_and_media, media_only] {
                let error = validate_outbound(&message, platform).unwrap_err();
                let rendered = error.to_string();
                assert!(
                    matches!(error, HermesError::Validation(_)),
                    "{platform}: {rendered}"
                );
                assert!(
                    rendered.contains("does not support outbound media attachments"),
                    "{platform}: {rendered}"
                );
            }
        }
    }
}
