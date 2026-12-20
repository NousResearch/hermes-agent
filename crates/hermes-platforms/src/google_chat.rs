//! Google Chat API v1 adapter.
//!
//! [`GoogleChatAdapter`] accepts native Chat callback envelopes and Workspace
//! Add-on message payloads, verifies a configured ingress token in constant
//! time, and sends text through `spaces/{space}/messages`:
//!
//! - the API base defaults to `https://chat.googleapis.com`, is validated with
//!   [`SsrfPolicy::validate_url`], resolved, and address-pinned for each send
//!   batch;
//! - the bearer credential and optional webhook token live in [`Zeroizing`]
//!   buffers and never appear in [`Debug`] output;
//! - space and thread resource names are validated segment-by-segment, so
//!   traversal, separators, percent-encoding, and control characters cannot
//!   alter the request path;
//! - `MESSAGE` events become [`InboundMessage`] values only after the sender
//!   passes a [`PairingGate`], and long replies are chunked at 4000 characters
//!   with an optional `thread.name` on every outbound body.

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::HeaderValue;
use serde_json::Value;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    PairingAuth, pinned_http_client, post_bearer_json, resolve_and_validate, sanitize_url_error,
    scrub_url_for_debug, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const GOOGLE_CHAT_PLATFORM: &str = "google_chat";

/// Default Google Chat API origin.
pub const DEFAULT_GOOGLE_CHAT_API_BASE: &str = "https://chat.googleapis.com";

/// Maximum UTF-8 characters per outbound message chunk.
pub const GOOGLE_CHAT_MAX_MESSAGE_CHARS: usize = 4_000;

/// Maximum space or thread resource-id segment length in bytes.
pub const GOOGLE_CHAT_MAX_RESOURCE_ID_BYTES: usize = 128;

/// Maximum accepted webhook credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum accepted sender identity length, in characters.
const MAX_SENDER_CHARS: usize = 320;

/// Maximum accepted resource-name length in bytes.
const MAX_RESOURCE_NAME_BYTES: usize = 512;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Reply fallback query value required when a thread is supplied.
const THREAD_REPLY_OPTION: &str = "REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD";

/// Configuration for the Google Chat adapter.
///
/// The API bearer credential is required. The ingress verification token is
/// optional, but verification fails closed when it is absent. Both credentials
/// use [`Zeroizing`] storage and are redacted from [`Debug`] output.
#[derive(Clone)]
pub struct GoogleChatConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Chat API bearer credential.
    bearer_token: Zeroizing<String>,
    /// Optional callback verification credential.
    webhook_token: Option<Zeroizing<String>>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl GoogleChatConfig {
    /// Construct a configuration with the default Chat API base.
    pub fn new(bearer_token: impl AsRef<str>) -> HermesResult<Self> {
        Self::new_with_private_access(DEFAULT_GOOGLE_CHAT_API_BASE, bearer_token, false)
    }

    /// Construct a configuration with an ingress verification token.
    pub fn new_with_webhook_token(
        bearer_token: impl AsRef<str>,
        webhook_token: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new(bearer_token)?.with_webhook_token(webhook_token)
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        bearer_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let bearer_token = Zeroizing::new(validate_header_secret(
            "google chat bearer token",
            bearer_token.as_ref(),
        )?);
        Ok(Self {
            api_base,
            bearer_token,
            webhook_token: None,
            allow_private,
        })
    }

    /// Attach or replace the API bearer credential.
    pub fn with_bearer_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        self.bearer_token = Zeroizing::new(validate_header_secret(
            "google chat bearer token",
            token.as_ref(),
        )?);
        Ok(self)
    }

    /// Attach or replace the callback verification token.
    pub fn with_webhook_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        validate_identity_field(
            "google chat webhook token",
            token.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        self.webhook_token = Some(Zeroizing::new(token.as_ref().trim().to_owned()));
        Ok(self)
    }

    /// Replace the API base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every send re-validate the base URL, so
    /// clearing the flag fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Whether a callback verification token is configured.
    pub fn has_webhook_token(&self) -> bool {
        self.webhook_token.is_some()
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }
}

impl fmt::Debug for GoogleChatConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleChatConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("bearer_token", &"[REDACTED]")
            .field(
                "webhook_token",
                &self.webhook_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Google Chat API base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "google chat API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "google chat API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "google chat API base URL must not contain a query or fragment".to_owned(),
        ));
    }
    let loopback = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    });
    let valid_scheme =
        url.scheme() == "https" || (allow_private && loopback && url.scheme() == "http");
    if !valid_scheme {
        return Err(HermesError::Validation(
            "google chat API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe bearer credential.
fn validate_header_secret(kind: &str, raw: &str) -> HermesResult<String> {
    validate_identity_field(kind, raw, MAX_SECRET_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    let valid_header = HeaderValue::from_str(header.as_str()).is_ok();
    drop(header);
    if !valid_header {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only valid HTTP header characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Validate one resource-id segment.
fn validate_resource_id<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    if raw.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if raw.len() > GOOGLE_CHAT_MAX_RESOURCE_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {GOOGLE_CHAT_MAX_RESOURCE_ID_BYTES} bytes"
        )));
    }
    if !raw
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only ASCII letters, digits, '-', '_'"
        )));
    }
    Ok(raw)
}

/// Validate a `spaces/<id>` resource name.
pub fn validate_google_chat_space_name(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_RESOURCE_NAME_BYTES {
        return Err(HermesError::Validation(
            "google chat space name must be non-empty and bounded".to_owned(),
        ));
    }
    let mut parts = trimmed.split('/');
    let Some(collection) = parts.next() else {
        return Err(HermesError::Validation(
            "google chat space name must match 'spaces/<id>'".to_owned(),
        ));
    };
    let Some(space_id) = parts.next() else {
        return Err(HermesError::Validation(
            "google chat space name must match 'spaces/<id>'".to_owned(),
        ));
    };
    if collection != "spaces" || parts.next().is_some() {
        return Err(HermesError::Validation(
            "google chat space name must match 'spaces/<id>'".to_owned(),
        ));
    }
    validate_resource_id("google chat space id", space_id)?;
    Ok(trimmed)
}

/// Validate a `spaces/<id>/threads/<id>` resource name.
pub fn validate_google_chat_thread_name(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_RESOURCE_NAME_BYTES {
        return Err(HermesError::Validation(
            "google chat thread name must be non-empty and bounded".to_owned(),
        ));
    }
    let mut parts = trimmed.split('/');
    let collection = parts.next();
    let space_id = parts.next();
    let thread_collection = parts.next();
    let thread_id = parts.next();
    if collection != Some("spaces")
        || thread_collection != Some("threads")
        || parts.next().is_some()
    {
        return Err(HermesError::Validation(
            "google chat thread name must match 'spaces/<id>/threads/<id>'".to_owned(),
        ));
    }
    let Some(space_id) = space_id else {
        return Err(HermesError::Validation(
            "google chat thread name must match 'spaces/<id>/threads/<id>'".to_owned(),
        ));
    };
    let Some(thread_id) = thread_id else {
        return Err(HermesError::Validation(
            "google chat thread name must match 'spaces/<id>/threads/<id>'".to_owned(),
        ));
    };
    validate_resource_id("google chat space id", space_id)?;
    validate_resource_id("google chat thread id", thread_id)?;
    Ok(trimmed)
}

/// Return the space portion of a validated thread resource name.
fn thread_space_name(thread_name: &str) -> HermesResult<&str> {
    let validated = validate_google_chat_thread_name(thread_name)?;
    validated.split_once("/threads/").map_or_else(
        || {
            Err(HermesError::Validation(
                "google chat thread name must match 'spaces/<id>/threads/<id>'".to_owned(),
            ))
        },
        |(space, _)| Ok(space),
    )
}

/// Google Chat API v1 adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct GoogleChatAdapter {
    /// Validated configuration.
    config: GoogleChatConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl GoogleChatAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: GoogleChatConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.bearer_token = Zeroizing::new(validate_header_secret(
            "google chat bearer token",
            config.bearer_token.as_str(),
        )?);
        if let Some(token) = config.webhook_token.as_ref() {
            validate_identity_field(
                "google chat webhook token",
                token.as_str(),
                MAX_SECRET_CHARS,
            )?;
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &GoogleChatConfig {
        &self.config
    }

    /// Verify a callback credential in constant time.
    ///
    /// A `Bearer ` prefix is accepted for convenience. An absent configured
    /// token, an empty value, or any mismatch returns `false`.
    pub fn verify_webhook_token(&self, supplied: &str) -> bool {
        let Some(expected) = self.config.webhook_token.as_ref() else {
            return false;
        };
        let supplied = supplied.trim();
        let supplied = supplied
            .strip_prefix("Bearer ")
            .or_else(|| supplied.strip_prefix("bearer "))
            .unwrap_or(supplied);
        !expected.as_str().is_empty()
            && !supplied.is_empty()
            && Redactor::constant_time_eq(supplied.as_bytes(), expected.as_str().as_bytes())
    }

    /// Alias for [`GoogleChatAdapter::verify_webhook_token`].
    pub fn verify_webhook_authorization(&self, supplied: &str) -> bool {
        self.verify_webhook_token(supplied)
    }

    /// Alias for [`GoogleChatAdapter::verify_webhook_token`].
    pub fn verify_webhook(&self, supplied: &str) -> bool {
        self.verify_webhook_token(supplied)
    }

    /// Parse native Chat callbacks and Workspace Add-on message payloads.
    ///
    /// Only `MESSAGE` events with a nonempty text body, a valid space resource
    /// name, and a human sender are returned. Bot senders, malformed resource
    /// names, non-message events, and attachment-only messages are skipped.
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        let Some((message, space)) = google_message_and_space(payload) else {
            return Ok(messages);
        };
        let Some(space) = space else {
            return Ok(messages);
        };
        if payload.get("type").and_then(Value::as_str) != Some("MESSAGE")
            && payload.pointer("/chat/messagePayload").is_none()
            && payload.get("type").is_some()
        {
            return Ok(messages);
        }
        let Some(sender) = message.get("sender").filter(|value| value.is_object()) else {
            return Ok(messages);
        };
        if sender.get("type").and_then(Value::as_str) == Some("BOT") {
            return Ok(messages);
        }
        let Some(space_name) = space.get("name").and_then(Value::as_str) else {
            return Ok(messages);
        };
        let Ok(space_name) = validate_google_chat_space_name(space_name) else {
            return Ok(messages);
        };
        if let Some(thread_name) = message.pointer("/thread/name").and_then(Value::as_str)
            && validate_google_chat_thread_name(thread_name).is_err()
        {
            return Ok(messages);
        }
        let email = sender
            .get("email")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_ascii_lowercase);
        let resource_name = sender
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let Some(sender_id) = email.as_deref().or(resource_name) else {
            return Ok(messages);
        };
        if validate_identity_field("google chat sender", sender_id, MAX_SENDER_CHARS).is_err() {
            return Ok(messages);
        }
        let text = message
            .get("argumentText")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .or_else(|| {
                message
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
            });
        let Some(text) = text else {
            return Ok(messages);
        };
        messages.push(InboundMessage {
            platform: GOOGLE_CHAT_PLATFORM.to_owned(),
            channel_id: space_name.to_owned(),
            sender_id: sender_id.to_owned(),
            text: text.to_owned(),
            timestamp: google_chat_timestamp(message.get("createTime")),
        });
        Ok(messages)
    }

    /// Alias for [`GoogleChatAdapter::parse_webhook_events`].
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`GoogleChatAdapter::parse_webhook_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`GoogleChatAdapter::parse_webhook_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Authorize an inbound Google Chat message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(GOOGLE_CHAT_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{GOOGLE_CHAT_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(GOOGLE_CHAT_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(GOOGLE_CHAT_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(GOOGLE_CHAT_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(GOOGLE_CHAT_PLATFORM, sender_id, code)
    }

    /// Send text to a validated `spaces/<id>` resource.
    ///
    /// Long bodies are split at [`GOOGLE_CHAT_MAX_MESSAGE_CHARS`] characters
    /// (at most 32 chunks). When `thread_name` is present it must belong to the
    /// same space; every chunk carries `thread.name` and the required reply
    /// fallback query option.
    pub async fn send_message(
        &self,
        space_name: &str,
        text: &str,
        thread_name: Option<&str>,
    ) -> HermesResult<()> {
        let space_name = validate_google_chat_space_name(space_name)?;
        let thread_name = thread_name
            .map(validate_google_chat_thread_name)
            .transpose()?;
        if let Some(thread_name) = thread_name
            && thread_space_name(thread_name)? != space_name
        {
            return Err(HermesError::Validation(
                "google chat thread name must belong to the target space".to_owned(),
            ));
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        validate_header_secret(
            "google chat bearer token",
            self.config.bearer_token.as_str(),
        )?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "google chat outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, GOOGLE_CHAT_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "google chat outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_messages_url(&base, space_name, thread_name)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for chunk in &chunks {
            let payload = if let Some(thread_name) = thread_name {
                serde_json::json!({
                    "text": chunk.as_str(),
                    "thread": { "name": thread_name },
                })
            } else {
                serde_json::json!({ "text": chunk.as_str() })
            };
            post_bearer_json(
                &client,
                url.as_str(),
                self.config.bearer_token.as_str(),
                &payload,
                "google chat messages POST",
            )
            .await?;
        }
        Ok(())
    }

    /// Alias for [`GoogleChatAdapter::send_message`] without a thread target.
    pub async fn send_text(&self, space_name: &str, text: &str) -> HermesResult<()> {
        self.send_message(space_name, text, None).await
    }
}

impl fmt::Debug for GoogleChatAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleChatAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for GoogleChatAdapter {
    fn platform(&self) -> &str {
        GOOGLE_CHAT_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, GOOGLE_CHAT_PLATFORM)?;
        validate_google_chat_space_name(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text, None).await
    }
}

/// Extract a native or Workspace Add-on message and its optional space object.
fn google_message_and_space(payload: &Value) -> Option<(&Value, Option<&Value>)> {
    if let Some(wrapper) = payload.pointer("/chat/messagePayload") {
        let message = wrapper.get("message")?;
        let space = wrapper.get("space").or_else(|| message.get("space"));
        return Some((message, space));
    }
    let message = payload.get("message")?;
    let space = payload.get("space").or_else(|| message.get("space"));
    Some((message, space))
}

/// Build the `v1/spaces/{space}/messages` endpoint below a validated base.
fn build_messages_url(
    api_base: &str,
    space_name: &str,
    thread_name: Option<&str>,
) -> HermesResult<Url> {
    let space_name = validate_google_chat_space_name(space_name)?;
    let Some(space_id) = space_name.strip_prefix("spaces/") else {
        return Err(HermesError::Validation(
            "google chat space name must match 'spaces/<id>'".to_owned(),
        ));
    };
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "google chat API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "google chat API base URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["v1", "spaces", space_id, "messages"]);
    drop(segments);
    if thread_name.is_some() {
        url.query_pairs_mut()
            .append_pair("messageReplyOption", THREAD_REPLY_OPTION);
    }
    Ok(url)
}

/// Parse a Chat `createTime` timestamp.
fn google_chat_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    raw.and_then(Value::as_str)
        .and_then(|value| OffsetDateTime::parse(value, &Rfc3339).ok())
        .unwrap_or_else(OffsetDateTime::now_utc)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::net::SocketAddr;

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{StatusCode, Uri};
    use axum::routing::post;
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;
    use crate::testutil::MockServer;

    /// Build a synthetic credential without a production-shaped literal.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> GoogleChatAdapter {
        let config =
            GoogleChatConfig::new_with_webhook_token(test_secret("bearer"), test_secret("webhook"))
                .unwrap();
        GoogleChatAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter wired to a local mock.
    fn loopback_adapter(server: &MockServer) -> GoogleChatAdapter {
        let config = GoogleChatConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_secret("bearer"),
            true,
        )
        .unwrap()
        .with_webhook_token(test_secret("webhook"))
        .unwrap();
        GoogleChatAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Spawn a mock returning a fixed error body.
    async fn spawn_error_mock(status: StatusCode, body: &'static str) -> SocketAddr {
        let app = Router::new().route(
            "/{*path}",
            post(move |_uri: Uri| async move { (status, body) }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        address
    }

    /// One captured request including its query.
    #[derive(Debug, Clone)]
    struct CapturedPost {
        path: String,
        query: Option<String>,
        authorization: Option<String>,
        body: Value,
    }

    /// Spawn a mock that records paths, queries, authorization, and bodies.
    async fn spawn_capture_mock(
        status: StatusCode,
    ) -> (
        SocketAddr,
        std::sync::Arc<std::sync::Mutex<Vec<CapturedPost>>>,
    ) {
        use std::sync::{Arc, Mutex};
        let captured: Arc<Mutex<Vec<CapturedPost>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/{*path}",
            post(
                move |uri: Uri, headers: axum::http::HeaderMap, bytes: Bytes| {
                    let log = captured_for_handler.clone();
                    async move {
                        log.lock()
                            .expect("mock log is available")
                            .push(CapturedPost {
                                path: uri.path().to_owned(),
                                query: uri.query().map(str::to_owned),
                                authorization: headers
                                    .get("authorization")
                                    .and_then(|value| value.to_str().ok())
                                    .map(str::to_owned),
                                body: serde_json::from_slice::<Value>(&bytes)
                                    .unwrap_or(Value::Null),
                            });
                        (status, "{}")
                    }
                },
            ),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (address, captured)
    }

    #[test]
    fn space_and_thread_names_accept_and_reject() {
        assert_eq!(
            validate_google_chat_space_name("spaces/AAAA_bb-12").unwrap(),
            "spaces/AAAA_bb-12"
        );
        assert_eq!(
            validate_google_chat_thread_name("spaces/AAAA/threads/BBBB-1").unwrap(),
            "spaces/AAAA/threads/BBBB-1"
        );
        for bad in [
            "",
            "spaces",
            "spaces/",
            "spaces//messages",
            "spaces/../admin",
            "spaces/a/b",
            "spaces/AAAA?x=1",
            "spaces/AAAA#fragment",
            "spaces/AAAA%2fBBBB",
            "spaces/AAAA BBB",
            "spaces/AAAA\nBBBB",
            "rooms/AAAA",
        ] {
            assert!(
                validate_google_chat_space_name(bad).is_err(),
                "space accepted: {bad:?}"
            );
        }
        for bad in [
            "",
            "spaces/AAAA",
            "spaces/AAAA/threads/",
            "spaces/AAAA/threads/BBBB/extra",
            "spaces/../threads/BBBB",
            "spaces/AAAA/threads/../BBBB",
            "spaces/AAAA/threads/BB%2FBB",
            "spaces/AAAA/threads/BB BB",
            "spaces/AAAA/threads/BB\nBB",
        ] {
            assert!(
                validate_google_chat_thread_name(bad).is_err(),
                "thread accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn config_refuses_private_targets_and_control_characters() {
        let userinfo_url = format!("https://{}", ["user:secret", "chat.example.org"].join("@"));
        for bad in [
            "",
            "   ",
            "http://chat.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://chat.example.org",
            userinfo_url.as_str(),
            "https://chat.example.org?key=1",
            "https://chat.example.org#fragment",
        ] {
            assert!(
                GoogleChatConfig::new_with_private_access(bad, test_secret("bearer"), false)
                    .is_err(),
                "URL accepted: {bad}"
            );
        }
        let error = GoogleChatConfig::new_with_private_access(
            "https://chat.example.org/\u{1}path",
            test_secret("bearer"),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("control characters"), "{error}");
        assert!(!error.contains("chat.example.org"), "{error}");

        let config = GoogleChatConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_secret("bearer"),
            true,
        )
        .unwrap();
        assert_eq!(config.api_base(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        let adapter = GoogleChatAdapter::new(config.clone(), test_secret("pairing")).unwrap();
        assert!(
            GoogleChatAdapter::new(
                adapter.config().clone().with_private_access(false),
                test_secret("pairing")
            )
            .is_err()
        );
    }

    #[test]
    fn debug_output_redacts_credentials() {
        let bearer = test_secret("bearer");
        let webhook = test_secret("webhook");
        let config = GoogleChatConfig::new_with_webhook_token(&bearer, &webhook).unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(
            rendered.contains(DEFAULT_GOOGLE_CHAT_API_BASE),
            "{rendered}"
        );

        let adapter = GoogleChatAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(
            GoogleChatConfig::new("bad\r\ncredential").is_err(),
            "header-invalid bearer accepted"
        );
        assert!(
            GoogleChatConfig::new(test_secret("bearer"))
                .unwrap()
                .with_webhook_token("bad\ncredential")
                .is_err()
        );
    }

    #[test]
    fn webhook_token_comparison_is_constant_time_and_fail_closed() {
        let adapter = default_adapter();
        assert!(adapter.verify_webhook_token(&test_secret("webhook")));
        assert!(adapter.verify_webhook_token(&format!("Bearer {}", test_secret("webhook"))));
        assert!(!adapter.verify_webhook_token(&test_secret("different")));
        assert!(!adapter.verify_webhook_token(""));
        assert!(!adapter.verify_webhook_token("Bearer "));
        assert!(!adapter.verify_webhook_authorization("test"));

        let no_token = GoogleChatAdapter::new(
            GoogleChatConfig::new(test_secret("bearer")).unwrap(),
            test_secret("pairing"),
        )
        .unwrap();
        assert!(!no_token.verify_webhook_token(&test_secret("webhook")));
    }

    #[test]
    fn inbound_parser_extracts_native_and_addon_messages() {
        let adapter = default_adapter();
        let sender_email = ["USER", "Example.org"].join("@");
        let native = serde_json::json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/AAAA", "type": "ROOM" },
            "message": {
                "name": "spaces/AAAA/messages/CCCC",
                "createTime": "2024-01-01T00:00:00Z",
                "argumentText": " hello ",
                "text": "ignored when argument text is present",
                "thread": { "name": "spaces/AAAA/threads/BBBB" },
                "sender": {
                    "name": "users/123",
                    "email": sender_email.as_str(),
                    "type": "HUMAN"
                }
            }
        });
        let addon = serde_json::json!({
            "chat": {
                "messagePayload": {
                    "space": { "name": "spaces/DDDD", "type": "DIRECT_MESSAGE" },
                    "message": {
                        "text": "addon hello",
                        "sender": { "name": "users/456", "type": "HUMAN" }
                    }
                }
            }
        });
        let bot = serde_json::json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/AAAA" },
            "message": {
                "text": "bot echo",
                "sender": { "name": "users/999", "type": "BOT" }
            }
        });
        let malformed_space = serde_json::json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/../escape" },
            "message": {
                "text": "bad",
                "sender": { "name": "users/1", "type": "HUMAN" }
            }
        });
        let malformed_thread = serde_json::json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/AAAA" },
            "message": {
                "text": "bad thread",
                "thread": { "name": "spaces/AAAA/threads/../BBBB" },
                "sender": { "name": "users/1", "type": "HUMAN" }
            }
        });
        for payload in [&bot, &malformed_space, &malformed_thread] {
            assert!(
                adapter.parse_webhook_events(payload).unwrap().is_empty(),
                "payload accepted: {payload}"
            );
        }
        assert!(
            adapter
                .parse_webhook_messages(&serde_json::json!({
                    "type": "ADDED_TO_SPACE"
                }))
                .unwrap()
                .is_empty()
        );

        let native_messages = adapter.parse_webhook_events(&native).unwrap();
        assert_eq!(native_messages.len(), 1);
        assert_eq!(native_messages[0].platform, GOOGLE_CHAT_PLATFORM);
        assert_eq!(native_messages[0].channel_id, "spaces/AAAA");
        assert_eq!(
            native_messages[0].sender_id,
            ["user", "example.org"].join("@")
        );
        assert_eq!(native_messages[0].text, "hello");
        assert_eq!(native_messages[0].timestamp.unix_timestamp(), 1_704_067_200);

        let addon_messages = adapter.parse_inbound_messages(&addon).unwrap();
        assert_eq!(addon_messages.len(), 1);
        assert_eq!(addon_messages[0].channel_id, "spaces/DDDD");
        assert_eq!(addon_messages[0].sender_id, "users/456");
        assert_eq!(addon_messages[0].text, "addon hello");
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let sender_id = ["user", "example.org"].join("@");
        let other_sender = ["other", "example.org"].join("@");
        let message = InboundMessage::new(
            GOOGLE_CHAT_PLATFORM,
            "spaces/AAAA",
            sender_id.as_str(),
            "hello",
        );
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized(&sender_id));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair(&sender_id, &code).unwrap();
        assert!(adapter.is_authorized(&sender_id));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair(&other_sender, &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_resources_and_media_without_network_io() {
        let (address, captured) = spawn_capture_mock(StatusCode::OK).await;
        let config = GoogleChatConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            test_secret("bearer"),
            true,
        )
        .unwrap();
        let adapter = GoogleChatAdapter::new(config, test_secret("pairing")).unwrap();

        for space in ["", "spaces/", "spaces/../x", "spaces/AAAA/extra"] {
            assert!(
                adapter.send_message(space, "hello", None).await.is_err(),
                "space accepted: {space:?}"
            );
        }
        assert!(
            adapter
                .send_message("spaces/AAAA", "hello", Some("spaces/BBBB/threads/CCCC"))
                .await
                .is_err()
        );
        assert!(
            adapter
                .send_message("spaces/AAAA", "hello", Some("spaces/AAAA/threads/../x"))
                .await
                .is_err()
        );

        let mut text_and_media =
            OutboundMessage::new(GOOGLE_CHAT_PLATFORM, "spaces/AAAA", "summary text");
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(GOOGLE_CHAT_PLATFORM, "spaces/AAAA", "");
        media_only.media.push("/tmp/secret-chart.png".to_owned());
        for message in [text_and_media, media_only] {
            let error = adapter.send(message).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("does not support outbound media attachments"),
                "{error}"
            );
        }
        assert!(captured.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn send_chunks_messages_and_attaches_thread_metadata() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new(
                GOOGLE_CHAT_PLATFORM,
                "spaces/AAAA",
                &text,
            ))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 3);
        let expected_authorization = format!("Bearer {}", test_secret("bearer"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/v1/spaces/AAAA/messages");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert!(call.body.get("thread").is_none());
        }
        assert_eq!(
            calls[0].body["text"].as_str().unwrap().chars().count(),
            GOOGLE_CHAT_MAX_MESSAGE_CHARS
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["text"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn threaded_send_uses_reply_fallback_query_and_body() {
        let (address, captured) = spawn_capture_mock(StatusCode::OK).await;
        let config = GoogleChatConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            test_secret("bearer"),
            true,
        )
        .unwrap();
        let adapter = GoogleChatAdapter::new(config, test_secret("pairing")).unwrap();

        adapter
            .send_message(
                "spaces/AAAA",
                "thread reply",
                Some("spaces/AAAA/threads/BBBB"),
            )
            .await
            .unwrap();

        let calls = captured.lock().unwrap().clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].path,
            "/v1/spaces/AAAA/messages".to_owned(),
            "{calls:?}"
        );
        let expected_authorization = format!("Bearer {}", test_secret("bearer"));
        assert_eq!(
            calls[0].authorization.as_deref(),
            Some(expected_authorization.as_str())
        );
        assert_eq!(
            calls[0].query.as_deref(),
            Some("messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD")
        );
        assert_eq!(calls[0].body["thread"]["name"], "spaces/AAAA/threads/BBBB");
        assert_eq!(calls[0].body["text"], "thread reply");
    }

    #[tokio::test]
    async fn send_surfaces_bounded_redacted_error_bodies() {
        let bearer = test_secret("bearer");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {bearer} with \"password\": \"unconfigured-value\" {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::FORBIDDEN, body).await;
        let config = GoogleChatConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            &bearer,
            true,
        )
        .unwrap();
        let adapter = GoogleChatAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_message("spaces/AAAA", "hello", None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("403"), "{rendered}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(
            !rendered.contains("unconfigured-value"),
            "password field leaked: {rendered}"
        );
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn messages_url_preserves_base_path_and_thread_option() {
        let url = build_messages_url(
            "https://chat.example.org/proxy/",
            "spaces/AAAA",
            Some("spaces/AAAA/threads/BBBB"),
        )
        .unwrap();
        assert_eq!(url.path(), "/proxy/v1/spaces/AAAA/messages");
        assert_eq!(
            url.query(),
            Some("messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD")
        );
        let plain = build_messages_url("https://chat.example.org", "spaces/AAAA", None).unwrap();
        assert_eq!(plain.query(), None);
    }
}
