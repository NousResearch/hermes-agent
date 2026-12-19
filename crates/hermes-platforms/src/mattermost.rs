//! Self-hosted Mattermost REST API v4 outbound adapter.
//!
//! [`MattermostAdapter`] publishes plain-text posts (and optional thread
//! replies) to a Mattermost server through the REST API v4:
//!
//! - the server base URL is validated with [`SsrfPolicy::validate_url`]
//!   (HTTPS-only, no userinfo, query, or fragment; loopback `http` requires
//!   the test-only `allow_private` flag) and re-validated on every adapter
//!   construction and send, so flipping private access back off fails
//!   closed;
//! - the bot token is required, held in a [`Zeroizing`] buffer, validated
//!   upfront as header-safe `Bearer` material, and never appears in `Debug`
//!   output or error messages;
//! - channel ids and optional thread-reply `root_id`s are strictly validated
//!   against the Mattermost identifier grammar (ASCII lowercase letters and
//!   digits, at most [`MATTERMOST_MAX_CHANNEL_ID_BYTES`] bytes), so an id can
//!   never smuggle path traversal, extra path segments, percent-encoding, or
//!   header-breaking characters into the request;
//! - long bodies are chunked at 4096 characters (at most 32 chunks), the
//!   destination is resolved and address-pinned once per batch, and every
//!   chunk is POST as JSON to `api/v4/posts` with a sensitive `Bearer`
//!   authorization header; non-2xx responses surface as static provider
//!   errors that never echo the token, the server URL, or the upstream body.

use std::fmt;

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
pub const MATTERMOST_PLATFORM: &str = "mattermost";

/// Maximum Mattermost identifier length in bytes.
///
/// Standard Mattermost channel and post ids are 26-character lowercase
/// z-base-32 strings; capping identifiers at 64 ASCII lowercase alphanumeric
/// bytes admits the standard ids plus test and custom ids while rejecting
/// path traversal, separators, uppercase, and whitespace.
pub const MATTERMOST_MAX_CHANNEL_ID_BYTES: usize = 64;

/// Maximum UTF-8 characters per outbound Mattermost message chunk.
pub const MATTERMOST_MAX_MESSAGE_CHARS: usize = 4_096;

/// Maximum server base-path length in bytes.
pub const MATTERMOST_MAX_BASE_PATH_BYTES: usize = 256;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum bot-token length, in characters.
const MAX_TOKEN_CHARS: usize = 1024;

/// Validate a Mattermost identifier segment shared by channel and root ids.
///
/// Identifiers must be non-empty, at most [`MATTERMOST_MAX_CHANNEL_ID_BYTES`]
/// bytes, and consist solely of ASCII lowercase letters and digits, so they
/// are always safe to embed in a JSON body or URL segment.
///
/// # Errors
/// Returns a static validation error for empty, oversized, or malformed
/// identifiers; the rejected value is never echoed.
fn validate_id_segment<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    if raw.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if raw.len() > MATTERMOST_MAX_CHANNEL_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {MATTERMOST_MAX_CHANNEL_ID_BYTES} bytes"
        )));
    }
    if !raw
        .bytes()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
    {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only ASCII lowercase letters and digits"
        )));
    }
    Ok(raw)
}

/// Validate a Mattermost channel id.
///
/// Channel ids are the only caller-supplied addressing values and are
/// strictly validated even though they travel in the JSON body, never the URL
/// path: non-empty, at most [`MATTERMOST_MAX_CHANNEL_ID_BYTES`] bytes of
/// ASCII lowercase letters and digits, rejecting whitespace, control
/// characters, separators, traversal, percent-encoding, uppercase, and
/// non-ASCII.
///
/// # Errors
/// Returns a static validation error for empty, oversized, or malformed
/// channel ids; the rejected value is never echoed.
pub fn validate_mattermost_channel_id(raw: &str) -> HermesResult<&str> {
    validate_id_segment("mattermost channel id", raw)
}

/// Validate an optional Mattermost thread-reply `root_id`.
///
/// Root ids share the channel-id grammar (non-empty, at most
/// [`MATTERMOST_MAX_CHANNEL_ID_BYTES`] bytes of ASCII lowercase letters and
/// digits), so a reply target can never smuggle traversal or header-breaking
/// characters into the request.
///
/// # Errors
/// Returns a static validation error for empty, oversized, or malformed root
/// ids; the rejected value is never echoed.
pub fn validate_mattermost_root_id(raw: &str) -> HermesResult<&str> {
    validate_id_segment("mattermost root id", raw)
}

/// Configuration for the Mattermost adapter.
///
/// The bot token is required and held in a [`Zeroizing`] buffer, the
/// `Debug` implementation redacts it and scrubs the server URL, and the
/// server URL is validated with [`SsrfPolicy::validate_url`]; loopback
/// targets require the test-only `allow_private` flag.
#[derive(Clone)]
pub struct MattermostConfig {
    /// Validated server base URL without a trailing slash.
    server_url: String,
    /// Mattermost bot token.
    bot_token: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl MattermostConfig {
    /// Construct a configuration that refuses private destinations.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid server URL or
    /// bot token.
    pub fn new(server_url: impl AsRef<str>, bot_token: impl AsRef<str>) -> HermesResult<Self> {
        Self::new_with_private_access(server_url, bot_token, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    ///
    /// `allow_private` should only be enabled for local test harnesses; the
    /// bot token is still required and validated upfront.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid server URL or
    /// bot token.
    pub fn new_with_private_access(
        server_url: impl AsRef<str>,
        bot_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let server_url = normalize_server_url(server_url.as_ref(), allow_private)?;
        let bot_token = Zeroizing::new(validate_bot_token(bot_token.as_ref())?.to_owned());
        Ok(Self {
            server_url,
            bot_token,
            allow_private,
        })
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Toggling back to `false` fails closed: the stored server URL is
    /// re-validated against the new policy before the change is kept.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the stored server URL
    /// is not allowed under the new private-access policy.
    pub fn with_private_access(mut self, allow_private: bool) -> HermesResult<Self> {
        self.allow_private = allow_private;
        self.server_url = normalize_server_url(&self.server_url, allow_private)?;
        Ok(self)
    }

    /// Validated server base URL.
    pub fn server_url(&self) -> &str {
        &self.server_url
    }

    /// Whether private/loopback destinations are allowed (tests only).
    pub fn allow_private(&self) -> bool {
        self.allow_private
    }

    /// Whether a bot token is configured.
    pub fn has_bot_token(&self) -> bool {
        !self.bot_token.is_empty()
    }
}

impl fmt::Debug for MattermostConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MattermostConfig")
            .field("server_url", &scrub_url_for_debug(&self.server_url))
            .field("bot_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Mattermost server base URL.
///
/// # Errors
/// Returns a validation or security refusal for empty, non-HTTPS,
/// credential-bearing, query/fragment-carrying, control-character-bearing,
/// oversized-path, or private server URLs.
fn normalize_server_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "mattermost server URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "mattermost server URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "mattermost server URL must not contain a query or fragment".to_owned(),
        ));
    }
    let loopback = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    });
    if url.scheme() != "https" && !(allow_private && loopback && url.scheme() == "http") {
        return Err(HermesError::Validation(
            "mattermost server URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    if url.path().len() > MATTERMOST_MAX_BASE_PATH_BYTES {
        return Err(HermesError::Validation(format!(
            "mattermost server base path must be at most {MATTERMOST_MAX_BASE_PATH_BYTES} bytes"
        )));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a required, bounded, header-safe Mattermost bot token in place.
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
fn validate_bot_token(raw: &str) -> HermesResult<&str> {
    validate_identity_field("mattermost bot token", raw, MAX_TOKEN_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    if HeaderValue::from_str(header.as_str()).is_err() {
        return Err(HermesError::Validation(
            "mattermost bot token must contain only valid HTTP header characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Mattermost REST API v4 adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct MattermostAdapter {
    /// Validated configuration.
    config: MattermostConfig,
}

impl MattermostAdapter {
    /// Construct an adapter, re-validating the stored server URL and bot
    /// token against the current private-access policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the server URL or bot
    /// token no longer passes validation.
    pub fn new(mut config: MattermostConfig) -> HermesResult<Self> {
        config.server_url = normalize_server_url(config.server_url.as_str(), config.allow_private)?;
        config.bot_token =
            Zeroizing::new(validate_bot_token(config.bot_token.as_str())?.to_owned());
        Ok(Self { config })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &MattermostConfig {
        &self.config
    }

    /// Build the `api/v4/posts` endpoint URL below a validated server base
    /// URL.
    ///
    /// # Errors
    /// Returns a static validation error when the server URL cannot be
    /// parsed or cannot serve as a URL base.
    fn build_posts_url(server_url: &str) -> HermesResult<Url> {
        let Ok(mut url) = Url::parse(server_url) else {
            return Err(HermesError::Validation(
                "mattermost server URL is invalid".to_owned(),
            ));
        };
        let Ok(mut segments) = url.path_segments_mut() else {
            return Err(HermesError::Validation(
                "mattermost server URL cannot be a base".to_owned(),
            ));
        };
        segments.pop_if_empty().extend(["api", "v4", "posts"]);
        drop(segments);
        Ok(url)
    }

    /// Publish a plain-text post (or thread reply) to `channel_id`.
    ///
    /// Long bodies are split into chunks of at most
    /// [`MATTERMOST_MAX_MESSAGE_CHARS`] characters (at most 32 chunks) and
    /// every chunk is POST as JSON to `api/v4/posts`; when `root_id` is
    /// supplied, every chunk replies in that thread. The destination is
    /// resolved, SSRF-validated, and address-pinned once per batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed channel/root ids or oversized
    /// text, a security refusal for unvetted destinations, and provider
    /// errors for transport failures or non-2xx responses.
    pub async fn send_post(
        &self,
        channel_id: &str,
        message: &str,
        root_id: Option<&str>,
    ) -> HermesResult<()> {
        let channel_id = validate_mattermost_channel_id(channel_id)?;
        let root_id = root_id.map(validate_mattermost_root_id).transpose()?;
        // Fail closed before any network I/O when the stored URL no longer
        // passes the (possibly flipped-back) private-access policy.
        let base = normalize_server_url(&self.config.server_url, self.config.allow_private)?;
        let token = validate_bot_token(self.config.bot_token.as_str())?;
        // The byte bound is checked before the whitespace no-op so an
        // oversized whitespace-only body fails closed with a validation
        // error instead of silently being dropped (matching the matrix
        // adapter).
        if message.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "mattermost outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if message.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(message, MATTERMOST_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "mattermost outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let (resolved, addrs) = resolve_and_validate(&base, self.config.allow_private).await?;
        let client = pinned_http_client(resolved.domain(), &addrs)?;
        let url = Self::build_posts_url(&base)?;
        let bearer = Zeroizing::new(format!("Bearer {token}"));
        let mut auth_header = HeaderValue::from_str(bearer.as_str()).map_err(|_| {
            HermesError::Validation("mattermost bot token is not valid header text".to_owned())
        })?;
        auth_header.set_sensitive(true);
        for chunk in &chunks {
            let payload = match root_id {
                Some(root_id) => serde_json::json!({
                    "channel_id": channel_id,
                    "message": chunk,
                    "root_id": root_id,
                }),
                None => serde_json::json!({
                    "channel_id": channel_id,
                    "message": chunk,
                }),
            };
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, auth_header.clone())
                .json(&payload)
                .send()
                .await
                .map_err(|error| transport_error(error, token))?;
            let status = response.status();
            if !status.is_success() {
                // Static status-only message: never echo the upstream body
                // (which may contain secrets) or the raw server URL.
                return Err(HermesError::Provider(format!(
                    "mattermost publish returned HTTP {status}"
                )));
            }
        }
        Ok(())
    }
}

impl fmt::Debug for MattermostAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MattermostAdapter")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for MattermostAdapter {
    fn platform(&self) -> &str {
        MATTERMOST_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, MATTERMOST_PLATFORM)?;
        self.send_post(&msg.channel_id, &msg.text, None).await
    }
}

/// Map a reqwest transport failure to a bounded, secret-free provider error.
///
/// The URL is stripped from the error and the bot token (plus generic secret
/// patterns) is redacted by [`scrub_error_preview`] before the detail is
/// embedded, bounding the message to the shared error preview budget.
fn transport_error(error: reqwest::Error, token: &str) -> HermesError {
    let detail = scrub_error_preview(&error.without_url().to_string(), token);
    HermesError::Provider(format!("mattermost publish transport failure: {detail}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode, Uri};
    use axum::routing::post;
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;

    /// One POST captured by the Mattermost mock server.
    #[derive(Debug, Clone)]
    struct CapturedPost {
        path: String,
        authorization: Option<String>,
        body: Value,
    }

    /// Spawn a loopback Axum server that records every Mattermost post
    /// (path, authorization header, JSON body) and always answers with
    /// `status` and `body`.
    async fn spawn_mattermost_mock(
        status: StatusCode,
        body: &'static str,
    ) -> (SocketAddr, Arc<Mutex<Vec<CapturedPost>>>) {
        let captured: Arc<Mutex<Vec<CapturedPost>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/api/v4/posts",
            post(move |uri: Uri, headers: HeaderMap, bytes: Bytes| {
                let log = captured_for_handler.clone();
                async move {
                    log.lock()
                        .expect("mock request log is not poisoned")
                        .push(CapturedPost {
                            path: uri.path().to_owned(),
                            authorization: headers
                                .get("authorization")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            body: serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                        });
                    (status, body)
                }
            }),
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

    /// Loopback config with a bot token and private access enabled.
    fn loopback_config(address: &SocketAddr) -> MattermostConfig {
        MattermostConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "test-mattermost-token",
            true,
        )
        .expect("loopback mattermost config is valid")
    }

    /// Adapter wired to the loopback mock server.
    fn loopback_adapter(address: &SocketAddr) -> MattermostAdapter {
        MattermostAdapter::new(loopback_config(address))
            .expect("loopback mattermost adapter is valid")
    }

    #[test]
    fn validate_mattermost_ids_accept_and_reject() {
        // Standard 26-character lowercase z-base-32 channel and root ids.
        assert_eq!(
            validate_mattermost_channel_id("q7sjztstjtyjy8mkaidhbtqk9w").unwrap(),
            "q7sjztstjtyjy8mkaidhbtqk9w"
        );
        assert_eq!(
            validate_mattermost_root_id("abcdefghij0123456789klmnop").unwrap(),
            "abcdefghij0123456789klmnop"
        );
        // Shorter test/custom ids stay valid within the 64-byte bound.
        assert_eq!(validate_mattermost_channel_id("abc123").unwrap(), "abc123");
        assert_eq!(validate_mattermost_root_id("r00t1d").unwrap(), "r00t1d");
        for bad in [
            "",
            "   ",
            "ABC123",
            "abc-123",
            "abc_123",
            "abc.123",
            "abc/123",
            "abc\\123",
            "abc%2f123",
            "abc?123",
            "abc#123",
            "abc 123",
            "abc\n123",
            "abc\u{1}123",
            "abcé123",
        ] {
            let result = validate_mattermost_channel_id(bad);
            assert!(result.is_err(), "channel id accepted: {bad:?}");
            if !bad.is_empty() {
                let rendered = result.unwrap_err().to_string();
                assert!(!rendered.contains(bad), "channel id echoed: {rendered}");
            }
            assert!(
                validate_mattermost_root_id(bad).is_err(),
                "root id accepted: {bad:?}"
            );
        }
        // The 64-byte bound is enforced on both validators.
        let max = "a".repeat(MATTERMOST_MAX_CHANNEL_ID_BYTES);
        assert!(validate_mattermost_channel_id(&max).is_ok());
        assert!(validate_mattermost_root_id(&max).is_ok());
        let over = "a".repeat(MATTERMOST_MAX_CHANNEL_ID_BYTES + 1);
        assert!(validate_mattermost_channel_id(&over).is_err());
        assert!(validate_mattermost_root_id(&over).is_err());
    }

    #[test]
    fn config_and_adapter_validation_fail_closed() {
        // Bot tokens are required and must be header-safe.
        assert!(MattermostConfig::new("https://mattermost.example.org", "").is_err());
        assert!(MattermostConfig::new("https://mattermost.example.org", "   ").is_err());
        assert!(MattermostConfig::new("https://mattermost.example.org", "bad\r\ntoken").is_err());
        assert!(MattermostConfig::new("https://mattermost.example.org", "tok-é-secret").is_err());
        assert!(
            MattermostConfig::new(
                "https://mattermost.example.org",
                "t".repeat(MAX_TOKEN_CHARS + 1)
            )
            .is_err()
        );
        assert!(MattermostConfig::new("https://mattermost.example.org", "good-token").is_ok());

        // URLs that fail closed while private access is off: plain HTTP
        // (loopback or not), private/metadata targets, non-HTTP schemes,
        // userinfo, query, and fragment.
        for bad in [
            "",
            "   ",
            "http://mattermost.example.org",
            "http://127.0.0.1:8065",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://mattermost.example.org",
            "https://user:secret@mattermost.example.org",
            "https://mattermost.example.org?token=1",
            "https://mattermost.example.org#frag",
        ] {
            assert!(MattermostConfig::new(bad, "token").is_err(), "{bad}");
        }

        // Trailing slashes are stripped from valid base URLs.
        let config =
            MattermostConfig::new("https://mattermost.example.org/", "mattermost-token").unwrap();
        assert_eq!(config.server_url(), "https://mattermost.example.org");
        assert!(!config.allow_private());
        assert!(config.has_bot_token());

        // Loopback HTTP requires the test-only private-access flag.
        let loopback = MattermostConfig::new_with_private_access(
            "http://127.0.0.1:8065",
            "mattermost-token",
            true,
        )
        .unwrap();
        assert!(loopback.allow_private());
        assert!(MattermostAdapter::new(loopback.clone()).is_ok());
        // Flipping private access back off fails closed at the builder.
        assert!(loopback.with_private_access(false).is_err());

        // Control characters in the path are rejected with a static message
        // that never echoes the URL (the parser strips CRLF, so the raw
        // input is checked).
        assert!(MattermostConfig::new("https://mattermost.example.org/a\r\nb", "t").is_err());
        let error =
            MattermostConfig::new("https://mattermost.example.org/a\u{1}b", "t").unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("control characters"), "{rendered}");
        assert!(!rendered.contains("example.org"), "{rendered}");

        // Oversized base paths are rejected.
        let deep = format!(
            "https://mattermost.example.org/{}",
            "a".repeat(MATTERMOST_MAX_BASE_PATH_BYTES + 1)
        );
        assert!(MattermostConfig::new(deep, "t").is_err());
        let shallow = format!(
            "https://mattermost.example.org/{}",
            "a".repeat(MATTERMOST_MAX_BASE_PATH_BYTES - 1)
        );
        assert!(MattermostConfig::new(shallow, "t").is_ok());
    }

    #[test]
    fn debug_output_redacts_token_and_url() {
        let config = MattermostConfig::new(
            "https://mattermost.example.org",
            "mattermost-secret-token-9876543210",
        )
        .unwrap();
        let rendered = format!("{config:?}");
        assert!(
            !rendered.contains("mattermost-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains("mattermost.example.org"), "{rendered}");

        let adapter = MattermostAdapter::new(config).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(
            !rendered.contains("mattermost-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("MattermostConfig"), "{rendered}");
    }

    #[tokio::test]
    async fn invalid_input_empty_and_oversized_skip_network() {
        let (address, captured) = spawn_mattermost_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);

        // Mismatched platforms never reach the network.
        let error = adapter
            .send(OutboundMessage::new("whatsapp", "abc123", "hi"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Malformed channel and root ids never reach the network.
        for channel in ["", "  ", "ABC123", "abc/123", "abc?123"] {
            let result = adapter.send_post(channel, "hi", None).await;
            assert!(result.is_err(), "channel accepted: {channel:?}");
        }
        for root in ["", "ABC123", "abc/123"] {
            let result = adapter.send_post("abc123", "hi", Some(root)).await;
            assert!(result.is_err(), "root id accepted: {root:?}");
        }

        // Oversized bodies are rejected before chunking and any network I/O.
        let oversized = "\u{1F600}".repeat(MAX_OUTBOUND_BYTES / 4 + 1);
        let error = adapter
            .send_post("abc123", &oversized, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // Empty and whitespace-only bodies are no-ops.
        adapter.send_post("abc123", "", None).await.unwrap();
        adapter.send_post("abc123", "   ", None).await.unwrap();
        // Platform sends still require non-empty text before chunking.
        let result = adapter
            .send(OutboundMessage::new("mattermost", "abc123", ""))
            .await;
        assert!(result.is_err());

        // An oversized whitespace-only body fails closed with a validation
        // error instead of silently becoming a no-op.
        let oversized_whitespace = " ".repeat(MAX_OUTBOUND_BYTES + 1);
        let error = adapter
            .send_post("abc123", &oversized_whitespace, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");

        // 32 full 4096-character chunks plus one more character stay under
        // the byte budget but exceed the chunk budget.
        let too_many_chunks = "a".repeat(MATTERMOST_MAX_MESSAGE_CHARS * MAX_OUTBOUND_CHUNKS + 1);
        let error = adapter
            .send_post("abc123", &too_many_chunks, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("chunks"), "{error}");

        // Nothing above touched the network.
        assert_eq!(captured.lock().unwrap().len(), 0);
    }

    #[test]
    fn build_posts_url_preserves_non_root_base_path() {
        let url =
            MattermostAdapter::build_posts_url("https://example.org/sub/mattermost/").unwrap();
        assert_eq!(url.scheme(), "https");
        assert_eq!(url.domain(), Some("example.org"));
        // The REST API v4 route is appended below the base path instead of
        // replacing it.
        assert_eq!(url.path(), "/sub/mattermost/api/v4/posts");
    }

    #[tokio::test]
    async fn send_posts_chunked_messages_with_optional_root_id_and_bearer() {
        let (address, captured) = spawn_mattermost_mock(StatusCode::OK, "{}").await;
        let adapter = loopback_adapter(&address);
        let text = "a".repeat(8_000);

        adapter
            .send(OutboundMessage::new("mattermost", "abc123", &text))
            .await
            .unwrap();

        let posts = captured.lock().unwrap().clone();
        assert_eq!(posts.len(), 2);
        for post in &posts {
            assert_eq!(post.path, "/api/v4/posts");
            assert_eq!(
                post.authorization.as_deref(),
                Some("Bearer test-mattermost-token")
            );
            assert_eq!(post.body["channel_id"], "abc123");
            // Plain sends never carry a root_id field.
            assert!(post.body.get("root_id").is_none());
        }
        assert_eq!(
            posts[0].body["message"].as_str().unwrap().chars().count(),
            MATTERMOST_MAX_MESSAGE_CHARS
        );
        assert_eq!(
            posts[1].body["message"].as_str().unwrap().chars().count(),
            8_000 - MATTERMOST_MAX_MESSAGE_CHARS
        );
        let joined: String = posts
            .iter()
            .map(|post| post.body["message"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);

        // An optional root_id threads the reply under the same bearer auth.
        adapter
            .send_post("abc123", "threaded reply", Some("root123"))
            .await
            .unwrap();
        let posts = captured.lock().unwrap().clone();
        assert_eq!(posts.len(), 3);
        assert_eq!(posts[2].body["root_id"], "root123");
        assert_eq!(posts[2].body["channel_id"], "abc123");
        assert_eq!(posts[2].body["message"], "threaded reply");
    }

    #[tokio::test]
    async fn send_surfaces_http_errors_without_leaking() {
        let (address, captured) = spawn_mattermost_mock(
            StatusCode::FORBIDDEN,
            "upstream echoed test-mattermost-token and super-secret-mattermost-body",
        )
        .await;
        let adapter = loopback_adapter(&address);

        let error = adapter
            .send_post("abc123", "hello", None)
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("403"), "{rendered}");
        assert!(!rendered.contains("test-mattermost-token"), "{rendered}");
        assert!(
            !rendered.contains("super-secret-mattermost-body"),
            "{rendered}"
        );
        assert_eq!(captured.lock().unwrap().len(), 1);
    }

    #[test]
    fn transport_detail_redacts_token_and_bounds_length() {
        // Transport details are bounded to the shared preview budget even
        // for oversized upstream strings, and never leak the token.
        let token = "tok-mattermost-secret-9876543210";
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
