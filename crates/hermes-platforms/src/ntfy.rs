//! Self-hosted ntfy notification adapter.
//!
//! [`NtfyAdapter`] publishes plain-text notifications to an ntfy server (by
//! default the public `ntfy.sh` instance):
//!
//! - the server base URL is validated with [`SsrfPolicy::validate_url`]
//!   (HTTPS-only, no userinfo, query, or fragment; loopback `http` requires
//!   the test-only `allow_private` flag) and re-validated on every adapter
//!   construction and send, so flipping private access back off fails
//!   closed;
//! - the optional bearer token lives in a [`Zeroizing`] buffer and never
//!   appears in [`Debug`] output;
//! - topics, titles, tags, and priorities are strictly validated, so they can
//!   never smuggle path traversal or HTTP header injection into the request
//!   target or headers;
//! - long bodies are chunked at 4096 characters (at most 32 chunks), the
//!   destination is resolved and address-pinned once per batch, and every
//!   chunk POSTs as `text/plain` with the ntfy `X-Title`, `X-Priority`, and
//!   `X-Tags` headers; non-2xx responses surface as static provider errors
//!   that never echo the token, the server URL, or the upstream body.

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{OutboundMessage, PlatformAdapter};
use hermes_security::SsrfPolicy;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{pinned_http_client, resolve_and_validate, validate_identity_field, validate_outbound};

/// Stable lowercase platform label.
const NTFY_PLATFORM: &str = "ntfy";

/// Default public ntfy server base URL.
pub const DEFAULT_NTFY_SERVER_URL: &str = "https://ntfy.sh";

/// Maximum UTF-8 characters per outbound ntfy message chunk.
pub const NTFY_MAX_MESSAGE_CHARS: usize = 4_096;

/// Maximum ntfy topic length in ASCII bytes.
pub const NTFY_MAX_TOPIC_BYTES: usize = 64;

/// Maximum ntfy `X-Title` header length in UTF-8 bytes.
const NTFY_MAX_TITLE_BYTES: usize = 256;

/// Maximum number of tags accepted per notification.
const NTFY_MAX_TAGS: usize = 8;

/// Maximum length of one ntfy tag in ASCII bytes.
const NTFY_MAX_TAG_BYTES: usize = 32;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum auth-token length, in characters.
const MAX_TOKEN_CHARS: usize = 1024;

/// Configuration for the ntfy adapter.
///
/// The optional bearer token is held in a [`Zeroizing`] buffer, the
/// [`Debug`] implementation redacts it and scrubs the server URL, and the
/// server URL is validated with [`SsrfPolicy::validate_url`]; loopback
/// targets require the test-only `allow_private` flag.
#[derive(Clone)]
pub struct NtfyConfig {
    /// Validated server base URL without a trailing slash.
    server_url: String,
    /// Optional bearer token for protected topics.
    auth_token: Option<Zeroizing<String>>,
    /// Default `X-Priority` applied when a send omits one.
    default_priority: Option<u8>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl NtfyConfig {
    /// Construct a configuration targeting the public ntfy server.
    pub fn new() -> Self {
        Self {
            server_url: DEFAULT_NTFY_SERVER_URL.to_owned(),
            auth_token: None,
            default_priority: None,
            allow_private: false,
        }
    }

    /// Set the self-hosted server base URL (trimmed, trailing `/` stripped).
    ///
    /// # Errors
    /// Returns a validation or security refusal for empty, non-HTTPS,
    /// credential-bearing, query/fragment-carrying, or private server URLs.
    pub fn with_server_url(mut self, url: impl Into<String>) -> HermesResult<Self> {
        self.server_url = normalize_server_url(&url.into(), self.allow_private)?;
        Ok(self)
    }

    /// Set the bearer token used for protected topics.
    ///
    /// # Errors
    /// Returns a validation error for empty, oversized, or
    /// control-character-bearing tokens (header injection).
    pub fn with_auth_token(mut self, token: impl Into<String>) -> HermesResult<Self> {
        self.auth_token = Some(Zeroizing::new(validate_auth_token(&token.into())?));
        Ok(self)
    }

    /// Set the default notification priority applied when a send omits one.
    ///
    /// # Errors
    /// Returns a validation error unless `priority` is `1..=5`.
    pub fn with_default_priority(mut self, priority: u8) -> HermesResult<Self> {
        self.default_priority = Some(validate_priority(priority)?);
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Toggling back to `false` fails closed: the stored server URL is
    /// re-validated by [`NtfyAdapter::new`] and on every send.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated server base URL.
    pub fn server_url(&self) -> &str {
        &self.server_url
    }

    /// Whether a bearer token is configured.
    pub fn has_auth_token(&self) -> bool {
        self.auth_token.is_some()
    }

    /// Default notification priority, when configured.
    pub fn default_priority(&self) -> Option<u8> {
        self.default_priority
    }

    /// Whether private/loopback destinations are allowed (tests only).
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }
}

impl Default for NtfyConfig {
    /// Defaults to the public ntfy server without a token.
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for NtfyConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NtfyConfig")
            .field("server_url", &crate::scrub_url_for_debug(&self.server_url))
            .field(
                "auth_token",
                &self.auth_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("default_priority", &self.default_priority)
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the ntfy server base URL.
fn normalize_server_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "ntfy server URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| crate::sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "ntfy server URL must not contain a query or fragment".to_owned(),
        ));
    }
    let loopback = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    });
    if url.scheme() != "https" && !(allow_private && loopback && url.scheme() == "http") {
        return Err(HermesError::Validation(
            "ntfy server URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, control-character-free bearer token that is safe to
/// embed in an `Authorization` header.
///
/// The token must round-trip through [`HeaderValue::from_str`] as
/// `Bearer {token}` so it can never inject headers or fail later during
/// request construction; the token value itself is never echoed.
///
/// # Errors
/// Returns a validation error for empty, oversized, control-character-bearing
/// tokens (header injection) and tokens with non-ASCII or otherwise
/// header-invalid characters.
fn validate_auth_token(raw: &str) -> HermesResult<String> {
    validate_identity_field("ntfy auth token", raw, MAX_TOKEN_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    if HeaderValue::from_str(header.as_str()).is_err() {
        return Err(HermesError::Validation(
            "ntfy auth token must contain only valid HTTP header characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate an ntfy topic name.
///
/// Topics are the only caller-supplied URL path component, so the name is
/// bounded to [`NTFY_MAX_TOPIC_BYTES`] and restricted to ASCII letters,
/// digits, `-`, and `_`, rejecting traversal, separators, percent-encoding,
/// whitespace, and control characters.
///
/// # Errors
/// Returns a validation error for empty, oversized, or malformed topics.
pub fn validate_ntfy_topic(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "ntfy topic must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > NTFY_MAX_TOPIC_BYTES {
        return Err(HermesError::Validation(format!(
            "ntfy topic must be at most {NTFY_MAX_TOPIC_BYTES} bytes"
        )));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
    {
        return Err(HermesError::Validation(
            "ntfy topic must contain only ASCII letters, digits, '-', '_'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate an `X-Title` header value.
///
/// Titles must be non-empty, control-character-free ASCII bounded to
/// [`NTFY_MAX_TITLE_BYTES`] that round-trips through
/// [`HeaderValue::from_str`], so a title can never inject headers or fail
/// later during request construction.
///
/// # Errors
/// Returns a validation error for empty, oversized, non-ASCII, or
/// header-invalid titles.
fn validate_title(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "ntfy title must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > NTFY_MAX_TITLE_BYTES || !trimmed.is_ascii() {
        return Err(HermesError::Validation(format!(
            "ntfy title must be ASCII of at most {NTFY_MAX_TITLE_BYTES} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) || HeaderValue::from_str(trimmed).is_err() {
        return Err(HermesError::Validation(
            "ntfy title must not contain control or invalid header characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate and join `X-Tag` values into the comma-separated `X-Tags` header.
///
/// # Errors
/// Returns a validation error when there are more than [`NTFY_MAX_TAGS`]
/// tags or any tag is empty, oversized, or contains characters outside ASCII
/// letters, digits, `-`, `_`, `+`.
fn validate_tags(tags: &[&str]) -> HermesResult<String> {
    if tags.len() > NTFY_MAX_TAGS {
        return Err(HermesError::Validation(format!(
            "ntfy notifications accept at most {NTFY_MAX_TAGS} tags"
        )));
    }
    let mut validated: Vec<&str> = Vec::with_capacity(tags.len());
    for tag in tags {
        let trimmed = tag.trim();
        if trimmed.is_empty() || trimmed.len() > NTFY_MAX_TAG_BYTES {
            return Err(HermesError::Validation(format!(
                "ntfy tags must be 1..={NTFY_MAX_TAG_BYTES} bytes"
            )));
        }
        if !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'+'))
        {
            return Err(HermesError::Validation(
                "ntfy tags must contain only ASCII letters, digits, '-', '_', '+'".to_owned(),
            ));
        }
        validated.push(trimmed);
    }
    Ok(validated.join(","))
}

/// Validate an ntfy priority.
///
/// # Errors
/// Returns a validation error outside the supported `1..=5` range.
fn validate_priority(priority: u8) -> HermesResult<u8> {
    (1..=5)
        .contains(&priority)
        .then_some(priority)
        .ok_or_else(|| HermesError::Validation("ntfy priority must be between 1 and 5".to_owned()))
}

/// ntfy notification adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct NtfyAdapter {
    /// Validated configuration.
    config: NtfyConfig,
}

impl NtfyAdapter {
    /// Construct an adapter, re-validating the stored server URL and default
    /// priority against the current private-access policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal when the server URL or
    /// default priority no longer passes validation.
    pub fn new(config: NtfyConfig) -> HermesResult<Self> {
        normalize_server_url(&config.server_url, config.allow_private)?;
        if let Some(priority) = config.default_priority {
            validate_priority(priority)?;
        }
        Ok(Self { config })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &NtfyConfig {
        &self.config
    }

    /// Publish a plain-text notification to `topic`.
    ///
    /// Long bodies are split into chunks of at most [`NTFY_MAX_MESSAGE_CHARS`]
    /// characters (at most 32 chunks). `title`, `priority`, and `tags` are
    /// attached as the ntfy `X-Title`, `X-Priority`, and `X-Tags` headers on
    /// every chunk so each delivered notification carries the full context.
    /// The destination is resolved, SSRF-validated, and address-pinned once
    /// per batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed topics, titles, priorities, or
    /// tags, a security refusal for unvetted destinations, and provider
    /// errors for transport failures or non-2xx responses.
    pub async fn send_notification(
        &self,
        topic: &str,
        body: &str,
        title: Option<&str>,
        priority: Option<u8>,
        tags: &[&str],
    ) -> HermesResult<()> {
        let topic = validate_ntfy_topic(topic)?;
        let title = title.map(validate_title).transpose()?;
        let priority = match priority.or(self.config.default_priority) {
            Some(priority) => Some(validate_priority(priority)?),
            None => None,
        };
        let tags = if tags.is_empty() {
            None
        } else {
            Some(validate_tags(tags)?)
        };
        // Fail closed before any network I/O when the stored URL no longer
        // passes the (possibly flipped-back) private-access policy.
        normalize_server_url(&self.config.server_url, self.config.allow_private)?;
        if body.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "ntfy outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        let chunks = chunk_platform_text(body, NTFY_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "ntfy outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let target = format!("{}/{topic}", self.config.server_url);
        let (url, addrs) = resolve_and_validate(&target, self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for chunk in &chunks {
            self.post_chunk(
                &client,
                url.as_str(),
                chunk,
                title,
                priority,
                tags.as_deref(),
            )
            .await?;
        }
        Ok(())
    }

    /// POST one chunk as `text/plain` with the ntfy headers attached.
    async fn post_chunk(
        &self,
        client: &reqwest::Client,
        url: &str,
        body: &str,
        title: Option<&str>,
        priority: Option<u8>,
        tags: Option<&str>,
    ) -> HermesResult<()> {
        let mut request = client
            .post(url)
            .header(CONTENT_TYPE, "text/plain; charset=utf-8")
            .body(body.to_owned());
        if let Some(token) = self.config.auth_token.as_ref() {
            let mut value =
                HeaderValue::from_str(&format!("Bearer {}", token.as_str())).map_err(|_| {
                    HermesError::Validation("ntfy auth token is not valid header text".to_owned())
                })?;
            value.set_sensitive(true);
            request = request.header(AUTHORIZATION, value);
        }
        if let Some(title) = title {
            request = request.header("X-Title", title);
        }
        if let Some(priority) = priority {
            request = request.header("X-Priority", priority.to_string());
        }
        if let Some(tags) = tags {
            request = request.header("X-Tags", tags);
        }
        let response = request.send().await.map_err(|error| {
            transport_error(error, self.config.auth_token.as_deref().map(String::as_str))
        })?;
        let status = response.status();
        if status.is_success() {
            Ok(())
        } else {
            // Static status-only message: never echo the upstream body (which
            // may contain secrets) or the raw server URL.
            Err(HermesError::Provider(format!(
                "ntfy publish returned HTTP {status}"
            )))
        }
    }
}

impl fmt::Debug for NtfyAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NtfyAdapter")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for NtfyAdapter {
    fn platform(&self) -> &str {
        NTFY_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, NTFY_PLATFORM)?;
        self.send_notification(&msg.channel_id, &msg.text, None, None, &[])
            .await
    }
}

/// Map a reqwest transport failure to a bounded, secret-free provider error.
///
/// The URL is stripped from the error and the configured token (plus generic
/// secret patterns) is redacted by [`crate::scrub_error_preview`] before the
/// detail is embedded, so the message is always bounded to the shared error
/// preview budget.
fn transport_error(error: reqwest::Error, token: Option<&str>) -> HermesError {
    let detail = crate::scrub_error_preview(&error.without_url().to_string(), token.unwrap_or(""));
    HermesError::Provider(format!("ntfy publish transport failure: {detail}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode, Uri};
    use axum::routing::post;
    use tokio::net::TcpListener;

    use super::*;

    /// One POST captured by the ntfy mock server.
    #[derive(Debug, Clone)]
    struct CapturedPost {
        path: String,
        authorization: Option<String>,
        content_type: Option<String>,
        title: Option<String>,
        priority: Option<String>,
        tags: Option<String>,
        body: String,
    }

    /// Read one header off a captured request as an owned string.
    fn header_value(headers: &HeaderMap, name: &'static str) -> Option<String> {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    }

    /// Spawn a loopback Axum server that records every POST (path, headers,
    /// raw text body) and always answers with `status` and `body`.
    async fn spawn_ntfy_mock(
        status: StatusCode,
        body: &'static str,
    ) -> (SocketAddr, Arc<Mutex<Vec<CapturedPost>>>) {
        let captured: Arc<Mutex<Vec<CapturedPost>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/{*path}",
            post(move |uri: Uri, headers: HeaderMap, bytes: Bytes| {
                let log = captured_for_handler.clone();
                async move {
                    log.lock()
                        .expect("mock request log is not poisoned")
                        .push(CapturedPost {
                            path: uri.path().to_owned(),
                            authorization: header_value(&headers, "authorization"),
                            content_type: header_value(&headers, "content-type"),
                            title: header_value(&headers, "x-title"),
                            priority: header_value(&headers, "x-priority"),
                            tags: header_value(&headers, "x-tags"),
                            body: String::from_utf8_lossy(&bytes).into_owned(),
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

    /// Loopback config with a token and default priority 4.
    fn loopback_config(address: &SocketAddr) -> NtfyConfig {
        NtfyConfig::new()
            .with_private_access(true)
            .with_server_url(format!("http://127.0.0.1:{}", address.port()))
            .and_then(|config| config.with_auth_token("test-ntfy-token"))
            .and_then(|config| config.with_default_priority(4))
            .expect("loopback ntfy config is valid")
    }

    /// Adapter wired to the loopback mock server.
    fn loopback_adapter(address: &SocketAddr) -> NtfyAdapter {
        NtfyAdapter::new(loopback_config(address)).expect("loopback ntfy adapter is valid")
    }

    #[test]
    fn validate_ntfy_topic_accepts_and_rejects() {
        assert_eq!(
            validate_ntfy_topic("madronis_alerts-1").unwrap(),
            "madronis_alerts-1"
        );
        assert_eq!(validate_ntfy_topic("  topic_2  ").unwrap(), "topic_2");
        for bad in ["", "   ", "../admin", "a/b", "a?x=1", "a b", "a.b"] {
            assert!(validate_ntfy_topic(bad).is_err(), "topic accepted: {bad:?}");
        }
        assert!(validate_ntfy_topic(&"t".repeat(NTFY_MAX_TOPIC_BYTES)).is_ok());
        assert!(validate_ntfy_topic(&"t".repeat(NTFY_MAX_TOPIC_BYTES + 1)).is_err());
    }

    #[test]
    fn config_and_adapter_validation_fail_closed() {
        let config = NtfyConfig::new();
        assert_eq!(config.server_url(), DEFAULT_NTFY_SERVER_URL);
        assert!(!config.has_auth_token());
        assert_eq!(config.default_priority(), None);
        assert!(!config.allows_private_targets());

        // http, private, loopback, and metadata targets are refused while
        // private access is off, and so are userinfo, query, and fragment.
        for bad in [
            "",
            "   ",
            "http://ntfy.example.com",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://ntfy.example.com",
            "https://user:secret@ntfy.example.com",
            "https://ntfy.example.com?token=1",
            "https://ntfy.example.com#frag",
        ] {
            assert!(NtfyConfig::new().with_server_url(bad).is_err(), "{bad}");
        }

        let trimmed = NtfyConfig::new()
            .with_server_url("https://ntfy.example.com/")
            .unwrap();
        assert_eq!(trimmed.server_url(), "https://ntfy.example.com");

        let loopback = NtfyConfig::new()
            .with_private_access(true)
            .with_server_url("http://127.0.0.1:8080")
            .unwrap();
        assert!(loopback.allows_private_targets());
        assert!(NtfyAdapter::new(loopback.clone()).is_ok());
        // Flipping private access back off fails closed at construction.
        assert!(NtfyAdapter::new(loopback.with_private_access(false)).is_err());

        assert!(NtfyConfig::new().with_default_priority(0).is_err());
        assert!(NtfyConfig::new().with_default_priority(6).is_err());
        assert!(NtfyConfig::new().with_default_priority(1).is_ok());
        assert!(NtfyConfig::new().with_default_priority(5).is_ok());

        assert!(NtfyConfig::new().with_auth_token("").is_err());
        assert!(NtfyConfig::new().with_auth_token("   ").is_err());
        assert!(NtfyConfig::new().with_auth_token("bad\r\ntoken").is_err());
        assert!(NtfyConfig::new().with_auth_token("good-token").is_ok());
    }

    #[test]
    fn debug_output_redacts_auth_token() {
        let config = NtfyConfig::new()
            .with_auth_token("ntfy-secret-token-9876543210")
            .unwrap();
        let rendered = format!("{config:?}");
        assert!(
            !rendered.contains("ntfy-secret-token-9876543210"),
            "{rendered}"
        );
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        let adapter = NtfyAdapter::new(config).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(
            !rendered.contains("ntfy-secret-token-9876543210"),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn send_notification_rejects_invalid_input_without_network_io() {
        let (address, captured) = spawn_ntfy_mock(StatusCode::OK, "").await;
        let adapter = loopback_adapter(&address);

        let long_title = "t".repeat(NTFY_MAX_TITLE_BYTES + 1);
        for title in ["bad\r\ntitle", "créative title", long_title.as_str()] {
            let result = adapter
                .send_notification("alerts", "hello", Some(title), None, &[])
                .await;
            assert!(
                matches!(result.unwrap_err(), HermesError::Validation(_)),
                "title accepted: {title:?}"
            );
        }

        let too_many_tags = vec!["tag"; NTFY_MAX_TAGS + 1];
        for tags in [
            vec!["warning", "has,comma"],
            vec!["has space"],
            vec!["good", ""],
            too_many_tags,
        ] {
            let result = adapter
                .send_notification("alerts", "hi", None, None, &tags)
                .await;
            assert!(result.is_err(), "tags accepted: {tags:?}");
        }

        for priority in [0_u8, 6] {
            let result = adapter
                .send_notification("alerts", "hi", None, Some(priority), &[])
                .await;
            assert!(result.is_err(), "priority accepted: {priority}");
        }
        for topic in ["", "  ", "../admin", "a/b"] {
            let result = adapter
                .send_notification(topic, "hi", None, None, &[])
                .await;
            assert!(result.is_err(), "topic accepted: {topic:?}");
        }

        assert_eq!(captured.lock().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn send_posts_chunked_notifications_with_headers() {
        let (address, captured) = spawn_ntfy_mock(StatusCode::OK, "").await;
        let adapter = loopback_adapter(&address);
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new("ntfy", "alerts", &text))
            .await
            .unwrap();

        let posts = captured.lock().unwrap().clone();
        assert_eq!(posts.len(), 3);
        for post in &posts {
            assert_eq!(post.path, "/alerts");
            assert_eq!(
                post.authorization.as_deref(),
                Some("Bearer test-ntfy-token")
            );
            assert_eq!(post.priority.as_deref(), Some("4"));
            assert_eq!(
                post.content_type.as_deref(),
                Some("text/plain; charset=utf-8")
            );
        }
        assert_eq!(posts[0].body.chars().count(), NTFY_MAX_MESSAGE_CHARS);
        assert_eq!(posts[1].body.chars().count(), NTFY_MAX_MESSAGE_CHARS);
        assert_eq!(
            posts[2].body.chars().count(),
            9_000 - 2 * NTFY_MAX_MESSAGE_CHARS
        );
        let joined: String = posts.iter().map(|post| post.body.as_str()).collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_notification_includes_optional_headers() {
        let (address, captured) = spawn_ntfy_mock(StatusCode::OK, "").await;
        let adapter = loopback_adapter(&address);

        adapter
            .send_notification(
                "alerts",
                "disk almost full",
                Some("  Disk Alert  "),
                Some(5),
                &["warning", "disk_full"],
            )
            .await
            .unwrap();

        let posts = captured.lock().unwrap().clone();
        assert_eq!(posts.len(), 1);
        let post = &posts[0];
        assert_eq!(post.path, "/alerts");
        assert_eq!(post.title.as_deref(), Some("Disk Alert"));
        assert_eq!(post.priority.as_deref(), Some("5"));
        assert_eq!(post.tags.as_deref(), Some("warning,disk_full"));
        assert_eq!(post.body, "disk almost full");
    }

    #[tokio::test]
    async fn send_surfaces_http_errors_without_leaking() {
        let (address, captured) = spawn_ntfy_mock(
            StatusCode::INTERNAL_SERVER_ERROR,
            "upstream echoed test-ntfy-token and secret-body-payload",
        )
        .await;
        let adapter = loopback_adapter(&address);

        let error = adapter
            .send_notification("alerts", "hello", None, None, &[])
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(!rendered.contains("test-ntfy-token"), "{rendered}");
        assert!(!rendered.contains("secret-body-payload"), "{rendered}");
        assert_eq!(captured.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn empty_body_is_a_noop() {
        let (address, captured) = spawn_ntfy_mock(StatusCode::OK, "").await;
        let adapter = loopback_adapter(&address);

        adapter
            .send_notification("alerts", "", None, None, &[])
            .await
            .unwrap();
        // Platform sends still require non-empty text before chunking.
        let result = adapter
            .send(OutboundMessage::new("ntfy", "alerts", ""))
            .await;
        assert!(result.is_err());
        assert_eq!(captured.lock().unwrap().len(), 0);
    }

    #[test]
    fn non_ascii_auth_token_is_rejected_without_echoing() {
        // Non-ASCII printable characters pass the identity check but can
        // never form a valid HTTP header value, so they must be rejected
        // upfront without echoing the token.
        let error = NtfyConfig::new()
            .with_auth_token("tok-é-secret")
            .unwrap_err()
            .to_string();
        assert!(error.contains("HTTP header"), "{error}");
        assert!(!error.contains("tok-é-secret"), "{error}");
        assert!(!error.contains('é'), "{error}");

        assert!(NtfyConfig::new().with_auth_token("ascii-token").is_ok());
    }

    #[test]
    fn transport_detail_redacts_token_and_bounds_length() {
        // Transport details are bounded to the shared preview budget even
        // for oversized upstream strings, and never leak the token.
        let token = "tok-ntfy-secret-9876543210";
        let raw = format!("connect failed for {token} and {}", "x".repeat(2_000));
        let detail = crate::scrub_error_preview(&raw, token);
        assert!(
            detail.chars().count() <= crate::MAX_ERROR_BODY_CHARS,
            "detail not bounded: {}",
            detail.chars().count()
        );
        assert!(!detail.contains(token), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");
    }
}
