//! Self-hosted Matrix Client-Server outbound adapter.
//!
//! [`MatrixAdapter`] publishes plain-text `m.room.message` events to a Matrix
//! homeserver through the Client-Server REST API:
//!
//! - the homeserver base URL is validated with [`SsrfPolicy::validate_url`]
//!   (HTTPS-only, no userinfo, query, or fragment; loopback `http` requires
//!   the test-only `allow_private` flag) and re-validated on every adapter
//!   construction and send, so flipping private access back off fails
//!   closed;
//! - the access token is required, held in a [`Zeroizing`] buffer, validated
//!   upfront as header-safe `Bearer` material, and never appears in `Debug`
//!   output or error messages;
//! - room ids are strictly validated against the Matrix identifier grammar
//!   (`!{opaque}:{server}`), so a room id can never smuggle path traversal,
//!   extra path segments, percent-encoding, or header-breaking characters
//!   into the request target;
//! - long bodies are chunked at 4096 characters (at most 32 chunks), the
//!   destination is resolved and address-pinned once per batch, and every
//!   chunk is PUT with a unique transaction id, making retries idempotent;
//!   non-2xx responses surface as static provider errors that never echo the
//!   token, the homeserver URL, or the upstream body.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{OutboundMessage, PlatformAdapter};
use hermes_security::SsrfPolicy;
use reqwest::header::{AUTHORIZATION, HeaderValue};
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    pinned_http_client, resolve_and_validate, sanitize_url_error, scrub_error_preview,
    scrub_url_for_debug, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const MATRIX_PLATFORM: &str = "matrix";

/// Maximum Matrix room id length in bytes (per the Matrix Client-Server spec).
pub const MATRIX_MAX_ROOM_ID_BYTES: usize = 255;

/// Maximum UTF-8 characters per outbound Matrix message chunk.
pub const MATRIX_MAX_MESSAGE_CHARS: usize = 4_096;

/// Maximum homeserver base-path length in bytes.
pub const MATRIX_MAX_BASE_PATH_BYTES: usize = 256;

/// Maximum homeserver host name length in bytes.
const MATRIX_MAX_SERVER_HOST_BYTES: usize = 253;

/// Maximum length of a homeserver port suffix, in ASCII digits.
const MATRIX_MAX_PORT_DIGITS: usize = 5;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum access-token length, in characters.
const MAX_TOKEN_CHARS: usize = 1024;

/// Validate a Matrix room id of the form `!{opaque}:{server_name}`.
///
/// Room ids are the only caller-supplied URL path component, so the whole id
/// is bounded to [`MATRIX_MAX_ROOM_ID_BYTES`], must not carry leading or
/// trailing whitespace, must start with `!`, and must contain exactly one
/// `:` server-name separator. The opaque local part is restricted to ASCII
/// letters, digits, `-`, `_`, and `.` (rejecting `.`, `..`, traversal,
/// separators, percent-encoding, whitespace, and control characters), and the
/// server name must be a `host[:port]` pair of DNS-safe labels with an
/// optional decimal port.
///
/// # Errors
/// Returns a static validation error for empty, oversized, or malformed room
/// ids; the rejected value is never echoed.
pub fn validate_matrix_room_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "matrix room id must not be empty".to_owned(),
        ));
    }
    if trimmed.len() != raw.len() {
        return Err(HermesError::Validation(
            "matrix room id must not contain leading or trailing whitespace".to_owned(),
        ));
    }
    if raw.len() > MATRIX_MAX_ROOM_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "matrix room id must be at most {MATRIX_MAX_ROOM_ID_BYTES} bytes"
        )));
    }
    let Some(rest) = raw.strip_prefix('!') else {
        return Err(HermesError::Validation(
            "matrix room id must start with '!'".to_owned(),
        ));
    };
    let Some((opaque_id, server_name)) = rest.split_once(':') else {
        return Err(HermesError::Validation(
            "matrix room id must contain a ':' server-name separator".to_owned(),
        ));
    };
    if opaque_id.is_empty()
        || opaque_id == "."
        || opaque_id == ".."
        || !opaque_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(HermesError::Validation(
            "matrix room id local part must contain only ASCII letters, digits, '-', '_', '.'"
                .to_owned(),
        ));
    }
    validate_matrix_server_name(server_name)?;
    Ok(raw)
}

/// Validate the `host[:port]` server-name part of a Matrix room id.
///
/// The host must be non-empty DNS-style labels of ASCII letters, digits, `-`,
/// and `.` (each label 1..=63 bytes, no leading or trailing dot, at most 253
/// bytes overall); the optional port must be 1..=5 decimal digits parsing to
/// a non-zero `u16`.
///
/// # Errors
/// Returns a static validation error for malformed hosts or ports.
fn validate_matrix_server_name(server_name: &str) -> HermesResult<()> {
    let (host, port) = match server_name.split_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (server_name, None),
    };
    let host_valid = !host.is_empty()
        && host.len() <= MATRIX_MAX_SERVER_HOST_BYTES
        && !host.starts_with('.')
        && !host.ends_with('.')
        && host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
        && host.split('.').all(|label| (1..=63).contains(&label.len()));
    if !host_valid {
        return Err(HermesError::Validation(
            "matrix room id server name must be a valid host".to_owned(),
        ));
    }
    if let Some(port) = port {
        let port_valid = port.len() <= MATRIX_MAX_PORT_DIGITS
            && port.bytes().all(|byte| byte.is_ascii_digit())
            && port.parse::<u16>().is_ok_and(|value| value >= 1);
        if !port_valid {
            return Err(HermesError::Validation(
                "matrix room id server name must carry a valid port".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Configuration for the Matrix adapter.
///
/// The access token is required and held in a [`Zeroizing`] buffer, the
/// `Debug` implementation redacts it and scrubs the homeserver URL, and the
/// homeserver URL is validated with [`SsrfPolicy::validate_url`]; loopback
/// targets require the test-only `allow_private` flag.
#[derive(Clone)]
pub struct MatrixConfig {
    /// Validated homeserver base URL without a trailing slash.
    homeserver_url: String,
    /// Homeserver access token.
    access_token: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl MatrixConfig {
    /// Construct a configuration that refuses private destinations.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid homeserver
    /// URL or access token.
    pub fn new(
        homeserver_url: impl AsRef<str>,
        access_token: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(homeserver_url, access_token, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    ///
    /// `allow_private` should only be enabled for local test harnesses; the
    /// access token is still required and validated upfront.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid homeserver
    /// URL or access token.
    pub fn new_with_private_access(
        homeserver_url: impl AsRef<str>,
        access_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let homeserver_url = normalize_homeserver_url(homeserver_url.as_ref(), allow_private)?;
        let access_token = Zeroizing::new(validate_access_token(access_token.as_ref())?.to_owned());
        Ok(Self {
            homeserver_url,
            access_token,
            allow_private,
        })
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Toggling back to `false` fails closed: the stored homeserver URL is
    /// re-validated against the new policy before the change is kept.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the stored homeserver
    /// URL is not allowed under the new private-access policy.
    pub fn with_private_access(mut self, allow_private: bool) -> HermesResult<Self> {
        self.allow_private = allow_private;
        self.homeserver_url = normalize_homeserver_url(&self.homeserver_url, allow_private)?;
        Ok(self)
    }

    /// Validated homeserver base URL.
    pub fn homeserver_url(&self) -> &str {
        &self.homeserver_url
    }

    /// Whether private/loopback destinations are allowed (tests only).
    pub fn allow_private(&self) -> bool {
        self.allow_private
    }

    /// Whether an access token is configured.
    pub fn has_access_token(&self) -> bool {
        !self.access_token.is_empty()
    }
}

impl fmt::Debug for MatrixConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MatrixConfig")
            .field("homeserver_url", &scrub_url_for_debug(&self.homeserver_url))
            .field("access_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Matrix homeserver base URL.
///
/// # Errors
/// Returns a validation or security refusal for empty, non-HTTPS,
/// credential-bearing, query/fragment-carrying, control-character-bearing,
/// oversized-path, or private server URLs.
fn normalize_homeserver_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "matrix homeserver URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "matrix homeserver URL must not contain control characters".to_owned(),
        ));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "matrix homeserver URL must not contain a query or fragment".to_owned(),
        ));
    }
    let loopback = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    });
    if url.scheme() != "https" && !(allow_private && loopback && url.scheme() == "http") {
        return Err(HermesError::Validation(
            "matrix homeserver URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    if url.path().len() > MATRIX_MAX_BASE_PATH_BYTES {
        return Err(HermesError::Validation(format!(
            "matrix homeserver base path must be at most {MATRIX_MAX_BASE_PATH_BYTES} bytes"
        )));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a required, bounded, header-safe homeserver access token in place.
///
/// The token must round-trip through [`HeaderValue::from_str`] as
/// `Bearer {token}` so it can never inject headers or fail later during
/// request construction; the token value itself is never echoed. The trimmed
/// slice is borrowed from the caller's buffer, so callers wrap it in
/// [`Zeroizing`] only when storing it and no unzeroized copy of the secret is
/// ever created.
///
/// # Errors
/// Returns a validation error for empty, oversized, control-character-bearing
/// tokens (header injection) and tokens with non-ASCII or otherwise
/// header-invalid characters.
fn validate_access_token(raw: &str) -> HermesResult<&str> {
    validate_identity_field("matrix access token", raw, MAX_TOKEN_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    if HeaderValue::from_str(header.as_str()).is_err() {
        return Err(HermesError::Validation(
            "matrix access token must contain only valid HTTP header characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Matrix Client-Server adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct MatrixAdapter {
    /// Validated configuration.
    config: MatrixConfig,
    /// Monotonic transaction-id sequence for unique, idempotent PUTs.
    txn_counter: Arc<AtomicU64>,
}

impl MatrixAdapter {
    /// Construct an adapter, re-validating the stored homeserver URL and
    /// access token against the current private-access policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the homeserver URL or
    /// access token no longer passes validation.
    pub fn new(mut config: MatrixConfig) -> HermesResult<Self> {
        config.homeserver_url =
            normalize_homeserver_url(config.homeserver_url.as_str(), config.allow_private)?;
        config.access_token =
            Zeroizing::new(validate_access_token(config.access_token.as_str())?.to_owned());
        Ok(Self {
            config,
            txn_counter: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &MatrixConfig {
        &self.config
    }

    /// Next unique transaction id of the form `hermes-{nanos}-{seq}`.
    ///
    /// The counter makes ids unique and strictly monotonic even within the
    /// same nanosecond, and the character set is a safe URL path segment.
    fn next_txn_id(&self) -> String {
        let seq = self.txn_counter.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        format!("hermes-{nanos}-{seq}")
    }

    /// Build the `rooms/{room_id}/send/m.room.message/{txn_id}` endpoint URL
    /// below a validated homeserver base URL.
    ///
    /// # Errors
    /// Returns a static validation error when the homeserver URL cannot be
    /// parsed or cannot serve as a URL base.
    fn build_message_url(homeserver: &str, room_id: &str, txn_id: &str) -> HermesResult<Url> {
        let Ok(mut url) = Url::parse(homeserver) else {
            return Err(HermesError::Validation(
                "matrix homeserver URL is invalid".to_owned(),
            ));
        };
        let Ok(mut segments) = url.path_segments_mut() else {
            return Err(HermesError::Validation(
                "matrix homeserver URL cannot be a base".to_owned(),
            ));
        };
        segments.pop_if_empty().extend([
            "_matrix",
            "client",
            "v3",
            "rooms",
            room_id,
            "send",
            "m.room.message",
            txn_id,
        ]);
        drop(segments);
        Ok(url)
    }

    /// Publish a plain-text `m.room.message` to `room_id`.
    ///
    /// Long bodies are split into chunks of at most [`MATRIX_MAX_MESSAGE_CHARS`]
    /// characters (at most 32 chunks) and every chunk is PUT with a unique
    /// transaction id, so retries are idempotent. The destination is resolved,
    /// SSRF-validated, and address-pinned once per batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed room ids or oversized text, a
    /// security refusal for unvetted destinations, and provider errors for
    /// transport failures or non-2xx responses.
    pub async fn send_text(&self, room_id: &str, text: &str) -> HermesResult<()> {
        let room_id = validate_matrix_room_id(room_id)?;
        // Fail closed before any network I/O when the stored URL no longer
        // passes the (possibly flipped-back) private-access policy.
        let base =
            normalize_homeserver_url(&self.config.homeserver_url, self.config.allow_private)?;
        validate_access_token(self.config.access_token.as_str())?;
        // The byte bound is checked before the whitespace no-op so an
        // oversized whitespace-only body fails closed with a validation
        // error instead of silently being dropped (matching the ntfy adapter).
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "matrix outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, MATRIX_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "matrix outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let (resolved, addrs) = resolve_and_validate(&base, self.config.allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        let bearer = Zeroizing::new(format!("Bearer {}", self.config.access_token.as_str()));
        let mut auth_header = HeaderValue::from_str(bearer.as_str()).map_err(|_| {
            HermesError::Validation("matrix access token is not valid header text".to_owned())
        })?;
        auth_header.set_sensitive(true);
        for chunk in &chunks {
            let txn_id = self.next_txn_id();
            let url = Self::build_message_url(&base, room_id, &txn_id)?;
            let response = client
                .put(url)
                .header(AUTHORIZATION, auth_header.clone())
                .json(&serde_json::json!({ "msgtype": "m.text", "body": chunk }))
                .send()
                .await
                .map_err(|error| transport_error(error, self.config.access_token.as_str()))?;
            let status = response.status();
            if !status.is_success() {
                // Static status-only message: never echo the upstream body
                // (which may contain secrets) or the raw homeserver URL.
                return Err(HermesError::Provider(format!(
                    "matrix publish returned HTTP {status}"
                )));
            }
        }
        Ok(())
    }
}

impl fmt::Debug for MatrixAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MatrixAdapter")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for MatrixAdapter {
    fn platform(&self) -> &str {
        MATRIX_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, MATRIX_PLATFORM)?;
        self.send_text(&msg.channel_id, &msg.text).await
    }
}

/// Map a reqwest transport failure to a bounded, secret-free provider error.
///
/// The URL is stripped from the error and the access token (plus generic
/// secret patterns) is redacted by [`scrub_error_preview`] before the detail
/// is embedded, bounding the message to the shared error preview budget.
fn transport_error(error: reqwest::Error, token: &str) -> HermesError {
    let detail = scrub_error_preview(&error.without_url().to_string(), token);
    HermesError::Provider(format!("matrix publish transport failure: {detail}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::Bytes;
    use axum::extract::Path;
    use axum::http::{HeaderMap, StatusCode};
    use axum::routing::put;
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;

    /// One PUT captured by the Matrix mock server.
    #[derive(Debug, Clone)]
    struct CapturedPut {
        room_id: String,
        txn_id: String,
        authorization: Option<String>,
        body: Value,
    }

    /// Spawn a loopback Axum server that records every Matrix message PUT
    /// (decoded room id and transaction id, headers, JSON body) and always
    /// answers with `status` and `body`.
    async fn spawn_matrix_mock(
        status: StatusCode,
        body: &'static str,
    ) -> (SocketAddr, Arc<Mutex<Vec<CapturedPut>>>) {
        let captured: Arc<Mutex<Vec<CapturedPut>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/_matrix/client/v3/rooms/{room_id}/send/m.room.message/{txn_id}",
            put(
                move |Path((room_id, txn_id)): Path<(String, String)>,
                      headers: HeaderMap,
                      bytes: Bytes| {
                    let log = captured_for_handler.clone();
                    async move {
                        log.lock()
                            .expect("mock request log is not poisoned")
                            .push(CapturedPut {
                                room_id,
                                txn_id,
                                authorization: headers
                                    .get("authorization")
                                    .and_then(|value| value.to_str().ok())
                                    .map(str::to_owned),
                                body: serde_json::from_slice::<Value>(&bytes)
                                    .unwrap_or(Value::Null),
                            });
                        (status, body)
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
        tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("mock server serves until the test ends");
        });
        (address, captured)
    }

    /// Loopback config with an access token and private access enabled.
    fn loopback_config(address: &SocketAddr) -> MatrixConfig {
        MatrixConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "test-matrix-token",
            true,
        )
        .expect("loopback matrix config is valid")
    }

    /// Adapter wired to the loopback mock server.
    fn loopback_adapter(address: &SocketAddr) -> MatrixAdapter {
        MatrixAdapter::new(loopback_config(address)).expect("loopback matrix adapter is valid")
    }

    #[test]
    fn validate_matrix_room_id_accepts_and_rejects() {
        assert_eq!(
            validate_matrix_room_id("!abc_1-2.3:matrix.example.org").unwrap(),
            "!abc_1-2.3:matrix.example.org"
        );
        assert_eq!(
            validate_matrix_room_id("!room:matrix.example.org:8448").unwrap(),
            "!room:matrix.example.org:8448"
        );
        // Uppercase and lowercase local parts are both allowed.
        assert!(validate_matrix_room_id("!RoomX:matrix.example.org").is_ok());
        for bad in [
            "",
            "   ",
            " !room:matrix.example.org",
            "!room:matrix.example.org ",
            "room:matrix.example.org",
            "!roommatrix.example.org",
            "!:matrix.example.org",
            "!.:matrix.example.org",
            "!..:matrix.example.org",
            "!a/b:matrix.example.org",
            "!a\\b:matrix.example.org",
            "!a%2fb:matrix.example.org",
            "!a?b:matrix.example.org",
            "!a#b:matrix.example.org",
            "!a b:matrix.example.org",
            "!a\nb:matrix.example.org",
            "!a\u{1}b:matrix.example.org",
            "!room:",
            "!room:.",
            "!room:..",
            "!room:matrix..example.org",
            "!room:.matrix.example.org",
            "!room:matrix.example.org.",
            "!room:matrix.example.org:",
            "!room:matrix.example.org:0",
            "!room:matrix.example.org:99999",
            "!room:matrix.example.org:abc",
            "!room:matrix.example.org:8448:extra",
        ] {
            let result = validate_matrix_room_id(bad);
            assert!(result.is_err(), "room id accepted: {bad:?}");
            if !bad.trim().is_empty() {
                let rendered = result.unwrap_err().to_string();
                assert!(!rendered.contains(bad), "room id echoed: {rendered}");
            }
        }
        // The 255-byte bound is enforced on the whole id.
        let max_local = "a".repeat(255 - "!:matrix.example.org".len());
        assert!(validate_matrix_room_id(&format!("!{max_local}:matrix.example.org")).is_ok());
        let over_local = "a".repeat(256 - "!:matrix.example.org".len());
        assert!(validate_matrix_room_id(&format!("!{over_local}:matrix.example.org")).is_err());
    }

    #[test]
    fn config_and_adapter_validation_fail_closed() {
        // Access tokens are required and must be header-safe.
        assert!(MatrixConfig::new("https://matrix.example.org", "").is_err());
        assert!(MatrixConfig::new("https://matrix.example.org", "   ").is_err());
        assert!(MatrixConfig::new("https://matrix.example.org", "bad\r\ntoken").is_err());
        assert!(MatrixConfig::new("https://matrix.example.org", "tok-é-secret").is_err());
        assert!(
            MatrixConfig::new(
                "https://matrix.example.org",
                "t".repeat(MAX_TOKEN_CHARS + 1)
            )
            .is_err()
        );
        assert!(MatrixConfig::new("https://matrix.example.org", "good-token").is_ok());

        // URLs that fail closed while private access is off.
        for bad in [
            "",
            "   ",
            "http://matrix.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://matrix.example.org",
            "https://user:secret@matrix.example.org",
            "https://matrix.example.org?token=1",
            "https://matrix.example.org#frag",
        ] {
            assert!(MatrixConfig::new(bad, "token").is_err(), "{bad}");
        }

        // Trailing slashes are stripped from valid base URLs.
        let config = MatrixConfig::new("https://matrix.example.org/", "matrix-token").unwrap();
        assert_eq!(config.homeserver_url(), "https://matrix.example.org");
        assert!(!config.allow_private());
        assert!(config.has_access_token());

        // Loopback HTTP requires the test-only private-access flag.
        let loopback =
            MatrixConfig::new_with_private_access("http://127.0.0.1:8080", "matrix-token", true)
                .unwrap();
        assert!(loopback.allow_private());
        assert!(MatrixAdapter::new(loopback.clone()).is_ok());
        // Flipping private access back off fails closed at the builder.
        assert!(loopback.with_private_access(false).is_err());

        // Control characters in the path and oversized base paths are
        // rejected (the URL parser strips CRLF, so the raw input is checked).
        assert!(MatrixConfig::new("https://matrix.example.org/a\r\nb", "t").is_err());
        let deep = format!(
            "https://matrix.example.org/{}",
            "a".repeat(MATRIX_MAX_BASE_PATH_BYTES + 1)
        );
        assert!(MatrixConfig::new(deep, "t").is_err());
        let shallow = format!(
            "https://matrix.example.org/{}",
            "a".repeat(MATRIX_MAX_BASE_PATH_BYTES - 1)
        );
        assert!(MatrixConfig::new(shallow, "t").is_ok());
    }

    #[test]
    fn debug_output_redacts_access_token_and_url() {
        let config = MatrixConfig::new(
            "https://matrix.example.org",
            "matrix-secret-token-9876543210",
        )
        .unwrap();
        let rendered = format!("{config:?}");
        assert!(
            !rendered.contains("matrix-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains("matrix.example.org"), "{rendered}");

        let adapter = MatrixAdapter::new(config).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(
            !rendered.contains("matrix-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("MatrixConfig"), "{rendered}");
    }

    #[tokio::test]
    async fn empty_body_is_a_noop_and_invalid_input_skips_network() {
        let (address, captured) = spawn_matrix_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);

        // Mismatched platforms never reach the network.
        let error = adapter
            .send(OutboundMessage::new(
                "whatsapp",
                "!abc123:example.org",
                "hi",
            ))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Malformed room ids never reach the network.
        for room in [
            "",
            "  ",
            "abc123:example.org",
            "!abc/def:example.org",
            "!abc:exam ple.org",
            "!abc:example.org:99999",
        ] {
            let result = adapter.send_text(room, "hi").await;
            assert!(result.is_err(), "room accepted: {room:?}");
        }

        // Oversized bodies are rejected before chunking and any network I/O.
        let oversized = "\u{1F600}".repeat(MAX_OUTBOUND_BYTES / 4 + 1);
        let error = adapter
            .send_text("!abc123:example.org", &oversized)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Empty and whitespace-only bodies are no-ops.
        adapter.send_text("!abc123:example.org", "").await.unwrap();
        adapter
            .send_text("!abc123:example.org", "   ")
            .await
            .unwrap();
        // Platform sends still require non-empty text before chunking.
        let result = adapter
            .send(OutboundMessage::new("matrix", "!abc123:example.org", ""))
            .await;
        assert!(result.is_err());

        assert_eq!(captured.lock().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn send_puts_chunked_messages_with_distinct_txn_ids_and_bearer_header() {
        let (address, captured) = spawn_matrix_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new("matrix", "!abc123:example.org", &text))
            .await
            .unwrap();

        let puts = captured.lock().unwrap().clone();
        assert_eq!(puts.len(), 3);
        let mut txn_ids = Vec::new();
        for put in &puts {
            assert_eq!(put.room_id, "!abc123:example.org");
            assert_eq!(
                put.authorization.as_deref(),
                Some("Bearer test-matrix-token")
            );
            assert_eq!(put.body["msgtype"], "m.text");
            txn_ids.push(put.txn_id.as_str());
        }
        // Transaction ids are distinct and URL-safe path segments.
        let mut sorted = txn_ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), puts.len(), "txn ids must be distinct");
        for txn_id in &txn_ids {
            assert!(txn_id.starts_with("hermes-"), "unexpected shape: {txn_id}");
            assert!(
                txn_id.bytes().all(|byte| {
                    byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
                }),
                "txn id is not URL-safe: {txn_id}"
            );
        }
        assert_eq!(
            puts[0].body["body"].as_str().unwrap().chars().count(),
            MATRIX_MAX_MESSAGE_CHARS
        );
        assert_eq!(
            puts[1].body["body"].as_str().unwrap().chars().count(),
            MATRIX_MAX_MESSAGE_CHARS
        );
        assert_eq!(
            puts[2].body["body"].as_str().unwrap().chars().count(),
            9_000 - 2 * MATRIX_MAX_MESSAGE_CHARS
        );
        let joined: String = puts
            .iter()
            .map(|put| put.body["body"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_surfaces_http_errors_without_leaking() {
        let (address, captured) = spawn_matrix_mock(
            StatusCode::FORBIDDEN,
            "upstream echoed test-matrix-token and super-secret-matrix-body",
        )
        .await;
        let adapter = loopback_adapter(&address);

        let error = adapter
            .send_text("!abc123:example.org", "hello")
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("403"), "{rendered}");
        assert!(!rendered.contains("test-matrix-token"), "{rendered}");
        assert!(!rendered.contains("super-secret-matrix-body"), "{rendered}");
        assert_eq!(captured.lock().unwrap().len(), 1);
    }

    #[test]
    fn cloned_adapter_shares_txn_counter() {
        let adapter = MatrixAdapter::new(
            MatrixConfig::new("https://matrix.example.org", "matrix-token").unwrap(),
        )
        .unwrap();
        // Clones share the Arc-backed transaction counter, so ids issued
        // through the original and its clone never collide.
        let clone = adapter.clone();
        let first = adapter.next_txn_id();
        let second = clone.next_txn_id();
        assert_ne!(first, second);
        assert_ne!(adapter.next_txn_id(), clone.next_txn_id());
    }

    #[tokio::test]
    async fn oversized_whitespace_and_chunk_overflow_fail_before_network() {
        let (address, captured) = spawn_matrix_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);

        // An oversized whitespace-only body fails closed with a validation
        // error instead of silently becoming a no-op.
        let oversized_whitespace = " ".repeat(MAX_OUTBOUND_BYTES + 1);
        let error = adapter
            .send_text("!abc123:example.org", &oversized_whitespace)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // 32 full 4096-character chunks plus one more character stay under
        // the byte budget but exceed the chunk budget.
        let too_many_chunks = "a".repeat(MATRIX_MAX_MESSAGE_CHARS * MAX_OUTBOUND_CHUNKS + 1);
        let error = adapter
            .send_text("!abc123:example.org", &too_many_chunks)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("chunks"), "{error}");

        // Neither rejection touched the network.
        assert_eq!(captured.lock().unwrap().len(), 0);

        // Control characters beyond CR/LF/TAB in the homeserver URL are
        // rejected with a static message that never echoes the URL.
        let error = MatrixConfig::new("https://matrix.example.org/a\u{1}b", "t").unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("control characters"), "{rendered}");
        assert!(!rendered.contains("example.org"), "{rendered}");
    }

    #[test]
    fn build_message_url_preserves_non_root_base_path() {
        let url = MatrixAdapter::build_message_url(
            "https://example.org/sub/matrix/",
            "!abc123:example.org",
            "hermes-1-0",
        )
        .unwrap();
        assert_eq!(url.scheme(), "https");
        assert_eq!(url.domain(), Some("example.org"));
        // The Client-Server API route is appended below the base path
        // instead of replacing it.
        assert_eq!(
            url.path(),
            "/sub/matrix/_matrix/client/v3/rooms/!abc123:example.org/send/m.room.message/hermes-1-0"
        );
    }

    #[test]
    fn transport_detail_redacts_token_and_bounds_length() {
        // Transport details are bounded to the shared preview budget even
        // for oversized upstream strings, and never leak the token.
        let token = "tok-matrix-secret-9876543210";
        let raw = format!("connect failed for {token} and {}", "x".repeat(2_000));
        let detail = scrub_error_preview(&raw, token);
        assert!(
            detail.chars().count() <= crate::MAX_ERROR_BODY_CHARS,
            "detail not bounded: {}",
            detail.chars().count()
        );
        assert!(!detail.contains(token), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");
    }
}
