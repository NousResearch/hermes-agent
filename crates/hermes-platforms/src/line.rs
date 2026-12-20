//! LINE Messaging API v2 adapter.
//!
//! [`LineAdapter`] verifies `X-Line-Signature` webhooks and delivers text with
//! the LINE push and reply endpoints:
//!
//! - the API base defaults to `https://api.line.me`, is validated with
//!   [`SsrfPolicy::validate_url`], resolved, and address-pinned once per batch;
//! - the channel access token and channel secret live in [`Zeroizing`] buffers,
//!   never appear in [`Debug`] output, and are scrubbed from bounded provider
//!   errors;
//! - `X-Line-Signature` is the Base64 encoding of an HMAC-SHA256 digest over
//!   the raw body, compared with [`Redactor::constant_time_eq`];
//! - user, group, and room ids are validated by prefix and character set, and
//!   inbound text events are admitted only through a [`PairingGate`];
//! - outbound text is split at LINE's 5000-character cap and sent in batches of
//!   at most five message objects per API call.

use std::fmt;

use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use serde_json::Value;
use sha2::Sha256;
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_url_for_debug, validate_identity_field,
    validate_outbound,
};

/// LINE HMAC-SHA256 hasher.
type HmacSha256 = Hmac<Sha256>;

/// Stable lowercase platform label.
pub const LINE_PLATFORM: &str = "line";

/// Default LINE Messaging API origin.
pub const DEFAULT_LINE_API_BASE: &str = "https://api.line.me";

/// LINE's maximum UTF-8 characters per text message object.
pub const LINE_MAX_MESSAGE_CHARS: usize = 5_000;

/// LINE's maximum message objects per push or reply call.
pub const LINE_MAX_MESSAGES_PER_CALL: usize = 5;

/// Maximum user, group, or room identifier length in bytes.
pub const LINE_MAX_TARGET_ID_BYTES: usize = 64;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum signature-header length accepted before Base64 decoding.
const MAX_SIGNATURE_CHARS: usize = 512;

/// Maximum reply-token length accepted, in characters.
const MAX_REPLY_TOKEN_CHARS: usize = 2_048;

/// Configuration for the LINE adapter.
///
/// Both credentials are required, held in [`Zeroizing`] buffers, and omitted
/// from [`Debug`] output. The API base is validated with
/// [`SsrfPolicy::validate_url`]; loopback HTTP requires the explicit
/// private-target test flag.
#[derive(Clone)]
pub struct LineConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// LINE channel access token.
    channel_access_token: Zeroizing<String>,
    /// LINE channel secret used for webhook HMAC verification.
    channel_secret: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl LineConfig {
    /// Construct a configuration with the default LINE API base.
    pub fn new(
        channel_access_token: impl AsRef<str>,
        channel_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_LINE_API_BASE,
            channel_access_token,
            channel_secret,
            false,
        )
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        channel_access_token: impl AsRef<str>,
        channel_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let channel_access_token = Zeroizing::new(validate_header_secret(
            "line channel access token",
            channel_access_token.as_ref(),
        )?);
        let channel_secret = Zeroizing::new(validate_channel_secret(channel_secret.as_ref())?);
        Ok(Self {
            api_base,
            channel_access_token,
            channel_secret,
            allow_private,
        })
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

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether both credentials are populated.
    pub fn has_credentials(&self) -> bool {
        !self.channel_access_token.is_empty() && !self.channel_secret.is_empty()
    }
}

impl fmt::Debug for LineConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LineConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("channel_access_token", &"[REDACTED]")
            .field("channel_secret", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the LINE API base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "line API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "line API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "line API base URL must not contain a query or fragment".to_owned(),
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
            "line API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe access token.
fn validate_header_secret(kind: &str, raw: &str) -> HermesResult<String> {
    validate_identity_field(kind, raw, MAX_SECRET_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    let valid_header = reqwest::header::HeaderValue::from_str(header.as_str()).is_ok();
    drop(header);
    if !valid_header {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only valid HTTP header characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Validate the HMAC channel secret.
fn validate_channel_secret(raw: &str) -> HermesResult<String> {
    validate_identity_field("line channel secret", raw, MAX_SECRET_CHARS)?;
    Ok(raw.trim().to_owned())
}

/// Validate a prefixed LINE identifier.
fn validate_prefixed_id<'a>(kind: &str, prefix: char, raw: &'a str) -> HermesResult<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.chars().count() < 2 {
        return Err(HermesError::Validation(format!(
            "{kind} must contain at least one character after '{prefix}'"
        )));
    }
    if trimmed.len() > LINE_MAX_TARGET_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {LINE_MAX_TARGET_ID_BYTES} bytes"
        )));
    }
    let mut characters = trimmed.chars();
    if characters.next() != Some(prefix) {
        return Err(HermesError::Validation(format!(
            "{kind} must begin with '{prefix}'"
        )));
    }
    if !characters.all(|character| character.is_ascii_alphanumeric()) {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only ASCII letters and digits after '{prefix}'"
        )));
    }
    Ok(trimmed)
}

/// Validate a LINE user id (`U...`).
pub fn validate_line_user_id(raw: &str) -> HermesResult<&str> {
    validate_prefixed_id("line user id", 'U', raw)
}

/// Validate a LINE group id (`C...`).
pub fn validate_line_group_id(raw: &str) -> HermesResult<&str> {
    validate_prefixed_id("line group id", 'C', raw)
}

/// Validate a LINE room id (`R...`).
pub fn validate_line_room_id(raw: &str) -> HermesResult<&str> {
    validate_prefixed_id("line room id", 'R', raw)
}

/// Validate any LINE push target by its required prefix.
pub fn validate_line_target(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    match trimmed.chars().next() {
        Some('U') => validate_line_user_id(trimmed),
        Some('C') => validate_line_group_id(trimmed),
        Some('R') => validate_line_room_id(trimmed),
        _ => Err(HermesError::Validation(
            "line target must begin with 'U', 'C', or 'R'".to_owned(),
        )),
    }
}

/// Validate a single-use reply token without echoing its value.
fn validate_reply_token(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().count() > MAX_REPLY_TOKEN_CHARS {
        return Err(HermesError::Validation(
            "line reply token must be non-empty and bounded".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "line reply token must not contain control characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// LINE Messaging API v2 adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct LineAdapter {
    /// Validated configuration.
    config: LineConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl LineAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: LineConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.channel_access_token = Zeroizing::new(validate_header_secret(
            "line channel access token",
            config.channel_access_token.as_str(),
        )?);
        config.channel_secret =
            Zeroizing::new(validate_channel_secret(config.channel_secret.as_str())?);
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &LineConfig {
        &self.config
    }

    /// Verify the Base64 `X-Line-Signature` header against the raw body.
    ///
    /// The expected digest is HMAC-SHA256 keyed by the channel secret. Invalid
    /// Base64, a nonmatching digest, and an empty or oversized header all
    /// return `false`; digest comparison is constant time.
    pub fn verify_webhook_signature(&self, body: &[u8], signature: &str) -> bool {
        let signature = signature.trim();
        if signature.is_empty() || signature.len() > MAX_SIGNATURE_CHARS {
            return false;
        }
        let Ok(provided) = base64::engine::general_purpose::STANDARD.decode(signature) else {
            return false;
        };
        let Ok(mut mac) =
            HmacSha256::new_from_slice(self.config.channel_secret.as_str().as_bytes())
        else {
            return false;
        };
        mac.update(body);
        let expected = mac.finalize().into_bytes();
        Redactor::constant_time_eq(expected.as_slice(), provided.as_slice())
    }

    /// Alias for [`LineAdapter::verify_webhook_signature`].
    pub fn verify_signature(&self, body: &[u8], signature: &str) -> bool {
        self.verify_webhook_signature(body, signature)
    }

    /// Alias for [`LineAdapter::verify_webhook_signature`].
    pub fn verify_webhook(&self, body: &[u8], signature: &str) -> bool {
        self.verify_webhook_signature(body, signature)
    }

    /// Parse LINE webhook `message`/text events.
    ///
    /// User, group, and room sources are validated by prefix and character
    /// set. Non-text messages, non-message events, malformed sources, and
    /// empty text bodies are skipped without panicking on untrusted JSON.
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        let Some(events) = payload.get("events").and_then(Value::as_array) else {
            return Ok(messages);
        };
        for event in events {
            if event.get("type").and_then(Value::as_str) != Some("message") {
                continue;
            }
            let Some(message) = event.get("message") else {
                continue;
            };
            if message.get("type").and_then(Value::as_str) != Some("text") {
                continue;
            }
            let Some(text) = message.get("text").and_then(Value::as_str) else {
                continue;
            };
            if text.trim().is_empty() {
                continue;
            }
            let Some(source) = event.get("source") else {
                continue;
            };
            let Some(source_type) = source.get("type").and_then(Value::as_str) else {
                continue;
            };
            let resolved = match source_type {
                "user" => source
                    .get("userId")
                    .and_then(Value::as_str)
                    .and_then(|raw| validate_line_user_id(raw).ok())
                    .map(|user| (user, user)),
                "group" => {
                    let group = source
                        .get("groupId")
                        .and_then(Value::as_str)
                        .and_then(|raw| validate_line_group_id(raw).ok());
                    let sender = source
                        .get("userId")
                        .and_then(Value::as_str)
                        .and_then(|raw| validate_line_user_id(raw).ok());
                    match (group, sender) {
                        (Some(group), Some(sender)) => Some((group, sender)),
                        _ => None,
                    }
                }
                "room" => {
                    let room = source
                        .get("roomId")
                        .and_then(Value::as_str)
                        .and_then(|raw| validate_line_room_id(raw).ok());
                    let sender = source
                        .get("userId")
                        .and_then(Value::as_str)
                        .and_then(|raw| validate_line_user_id(raw).ok());
                    match (room, sender) {
                        (Some(room), Some(sender)) => Some((room, sender)),
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((channel_id, sender_id)) = resolved else {
                continue;
            };
            messages.push(InboundMessage {
                platform: LINE_PLATFORM.to_owned(),
                channel_id: channel_id.to_owned(),
                sender_id: sender_id.to_owned(),
                text: text.to_owned(),
                timestamp: line_timestamp(event.get("timestamp")),
            });
        }
        Ok(messages)
    }

    /// Alias for [`LineAdapter::parse_webhook_events`].
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`LineAdapter::parse_webhook_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`LineAdapter::parse_webhook_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Authorize an inbound LINE message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(LINE_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{LINE_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(LINE_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(LINE_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(LINE_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(LINE_PLATFORM, sender_id, code)
    }

    /// Push text to a validated user, group, or room.
    ///
    /// Text is split at [`LINE_MAX_MESSAGE_CHARS`] and sent in API calls with
    /// at most [`LINE_MAX_MESSAGES_PER_CALL`] message objects. The destination
    /// is resolved, SSRF-validated, and address-pinned once per send.
    pub async fn send_push(&self, target: &str, text: &str) -> HermesResult<()> {
        let target = validate_line_target(target)?;
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        self.validate_credentials()?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "line outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, LINE_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "line outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_endpoint(&base, &["v2", "bot", "message", "push"])?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for batch in chunks.chunks(LINE_MAX_MESSAGES_PER_CALL) {
            let messages: Vec<Value> = batch
                .iter()
                .map(|chunk| serde_json::json!({ "type": "text", "text": chunk.as_str() }))
                .collect();
            let payload = serde_json::json!({
                "to": target,
                "messages": messages,
            });
            self.post_json(&client, url.as_str(), &payload, "line push")
                .await?;
        }
        Ok(())
    }

    /// Alias for [`LineAdapter::send_push`].
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        self.send_push(target, text).await
    }

    /// Alias for [`LineAdapter::send_push`].
    pub async fn send_text(&self, target: &str, text: &str) -> HermesResult<()> {
        self.send_push(target, text).await
    }

    /// Reply once with at most five text messages for a single-use token.
    ///
    /// Longer bodies are split at [`LINE_MAX_MESSAGE_CHARS`]; because a reply
    /// token permits one call, more than five chunks is rejected rather than
    /// silently dropping content.
    pub async fn send_reply(&self, reply_token: &str, text: &str) -> HermesResult<()> {
        let reply_token = validate_reply_token(reply_token)?;
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        self.validate_credentials()?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "line reply text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, LINE_MAX_MESSAGE_CHARS);
        if chunks.len() > LINE_MAX_MESSAGES_PER_CALL {
            return Err(HermesError::Validation(format!(
                "line reply text must fit in {LINE_MAX_MESSAGES_PER_CALL} messages"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_endpoint(&base, &["v2", "bot", "message", "reply"])?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let messages: Vec<Value> = chunks
            .iter()
            .map(|chunk| serde_json::json!({ "type": "text", "text": chunk.as_str() }))
            .collect();
        let payload = serde_json::json!({
            "replyToken": reply_token,
            "messages": messages,
        });
        self.post_json(&client, url.as_str(), &payload, "line reply")
            .await
    }

    /// Validate the stored credentials before network I/O.
    fn validate_credentials(&self) -> HermesResult<()> {
        validate_header_secret(
            "line channel access token",
            self.config.channel_access_token.as_str(),
        )?;
        validate_channel_secret(self.config.channel_secret.as_str())?;
        Ok(())
    }

    /// POST one JSON request and bound/redact any error preview.
    async fn post_json(
        &self,
        client: &reqwest::Client,
        url: &str,
        payload: &Value,
        operation: &str,
    ) -> HermesResult<()> {
        let response = client
            .post(url)
            .bearer_auth(self.config.channel_access_token.as_str())
            .json(payload)
            .send()
            .await
            .map_err(|error| line_transport_error(error, self))?;
        let status = response.status();
        if status.is_success() {
            return Ok(());
        }
        let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
        let preview = scrub_line_error(
            &body,
            self.config.channel_access_token.as_str(),
            self.config.channel_secret.as_str(),
        );
        Err(HermesError::Provider(format!(
            "{operation} returned HTTP {status}: {preview}"
        )))
    }
}

impl fmt::Debug for LineAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LineAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for LineAdapter {
    fn platform(&self) -> &str {
        LINE_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, LINE_PLATFORM)?;
        validate_line_target(&msg.channel_id)?;
        self.send_push(&msg.channel_id, &msg.text).await
    }
}

/// Build an endpoint below a validated LINE API base.
fn build_endpoint(api_base: &str, suffix: &[&str]) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "line API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "line API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(suffix.iter().copied());
    drop(segments);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn line_transport_error(error: reqwest::Error, adapter: &LineAdapter) -> HermesError {
    let raw = error.without_url().to_string();
    let detail = scrub_line_error(
        &raw,
        adapter.config.channel_access_token.as_str(),
        adapter.config.channel_secret.as_str(),
    );
    HermesError::Provider(format!("line request transport failure: {detail}"))
}

/// Redact both LINE credentials, generic secret shapes, and the preview bound.
fn scrub_line_error(raw: &str, token: &str, channel_secret: &str) -> String {
    let mut stripped = raw.to_owned();
    if !token.is_empty() {
        stripped = stripped.replace(token, "[REDACTED]");
    }
    if !channel_secret.is_empty() {
        stripped = stripped.replace(channel_secret, "[REDACTED]");
    }
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// Parse a LINE webhook timestamp expressed in milliseconds.
fn line_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let millis = raw.and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
    });
    millis
        .and_then(|millis| {
            let seconds = millis.checked_div(1_000)?;
            OffsetDateTime::from_unix_timestamp(seconds).ok()
        })
        .unwrap_or_else(OffsetDateTime::now_utc)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::net::SocketAddr;

    use axum::Router;
    use axum::http::{StatusCode, Uri};
    use axum::routing::post;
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
    fn default_adapter() -> LineAdapter {
        let config = LineConfig::new(test_secret("token"), test_secret("channel")).unwrap();
        LineAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter wired to a local mock.
    fn loopback_adapter(server: &MockServer) -> LineAdapter {
        let config = LineConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_secret("token"),
            test_secret("channel"),
            true,
        )
        .unwrap();
        LineAdapter::new(config, test_secret("pairing")).unwrap()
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

    #[test]
    fn line_targets_accept_and_reject_malformed_ids() {
        assert_eq!(validate_line_user_id("U123abc").unwrap(), "U123abc");
        assert_eq!(validate_line_group_id("C123abc").unwrap(), "C123abc");
        assert_eq!(validate_line_room_id("R123abc").unwrap(), "R123abc");
        assert_eq!(validate_line_target("  U123abc  ").unwrap(), "U123abc");
        for bad in [
            "",
            " ",
            "U",
            "u123",
            "U123/456",
            "U123_456",
            "U123 456",
            "U123?x=1",
            "U123#fragment",
            "U123\n456",
            "U123é",
            "C123é",
            "R../../x",
        ] {
            assert!(
                validate_line_target(bad).is_err(),
                "target accepted: {bad:?}"
            );
        }
        let oversized = format!("U{}", "A".repeat(LINE_MAX_TARGET_ID_BYTES));
        assert!(validate_line_user_id(&oversized).is_err());
        assert!(
            validate_line_user_id(&format!("U{}", "A".repeat(LINE_MAX_TARGET_ID_BYTES - 1)))
                .is_ok()
        );
        assert!(validate_line_group_id("U123").is_err());
        assert!(validate_line_room_id("C123").is_err());
        assert!(validate_line_user_id("C123").is_err());
        assert!(validate_reply_token("").is_err());
        assert!(validate_reply_token("bad\nreply").is_err());
        assert!(validate_reply_token("valid-reply-token").is_ok());
    }

    #[test]
    fn config_refuses_private_targets_and_control_characters() {
        let userinfo_url = format!(
            "https://{}",
            ["user:secret", "api.line.example.org"].join("@")
        );
        for bad in [
            "",
            "   ",
            "http://api.line.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://api.line.example.org",
            userinfo_url.as_str(),
            "https://api.line.example.org?token=1",
            "https://api.line.example.org#fragment",
        ] {
            assert!(
                LineConfig::new_with_private_access(
                    bad,
                    test_secret("token"),
                    test_secret("channel"),
                    false
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let error = LineConfig::new_with_private_access(
            "https://api.line.example.org/\u{1}path",
            test_secret("token"),
            test_secret("channel"),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("control characters"), "{error}");
        assert!(!error.contains("api.line.example.org"), "{error}");

        let config = LineConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_secret("token"),
            test_secret("channel"),
            true,
        )
        .unwrap();
        assert_eq!(config.api_base(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        assert!(config.has_credentials());
        let adapter = LineAdapter::new(config.clone(), test_secret("pairing")).unwrap();
        assert!(
            LineAdapter::new(
                adapter.config().clone().with_private_access(false),
                test_secret("pairing")
            )
            .is_err()
        );
    }

    #[test]
    fn debug_output_redacts_both_credentials() {
        let token = test_secret("token");
        let channel = test_secret("channel");
        let config = LineConfig::new(&token, &channel).unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&channel), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains(DEFAULT_LINE_API_BASE), "{rendered}");

        let adapter = LineAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&channel), "{rendered}");
        assert!(LineConfig::new("", "secret").is_err());
        assert!(LineConfig::new("bad\r\ntoken", "secret").is_err());
        assert!(LineConfig::new("token", "").is_err());
        assert!(LineConfig::new("token", "bad\nsecret").is_err());
    }

    #[test]
    fn webhook_signature_accepts_valid_and_rejects_tampered() {
        let adapter = default_adapter();
        let body = br#"{"events":[{"type":"message"}]}"#;
        let mut mac = HmacSha256::new_from_slice(test_secret("channel").as_bytes()).unwrap();
        mac.update(body);
        let signature =
            base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes());

        assert!(adapter.verify_webhook_signature(body, &signature));
        assert!(adapter.verify_signature(body, &format!("  {signature}  ")));
        assert!(!adapter.verify_webhook_signature(body, "not-base64"));
        assert!(!adapter.verify_webhook_signature(body, ""));
        assert!(!adapter.verify_webhook_signature(body, &signature.repeat(10)));
        assert!(!adapter.verify_webhook_signature(br#"{"events":[]}"#, &signature));
        let wrong = base64::engine::general_purpose::STANDARD.encode([0_u8; 32]);
        assert!(!adapter.verify_webhook_signature(body, &wrong));
    }

    #[test]
    fn inbound_parser_extracts_user_group_and_room_text() {
        let adapter = default_adapter();
        let payload = serde_json::json!({
            "events": [
                {
                    "type": "message",
                    "timestamp": 1_700_000_000_123_i64,
                    "source": { "type": "user", "userId": "U123" },
                    "message": { "id": "1", "type": "text", "text": "direct hello" }
                },
                {
                    "type": "message",
                    "source": { "type": "group", "groupId": "C456", "userId": "U123" },
                    "message": { "id": "2", "type": "text", "text": "group hello" }
                },
                {
                    "type": "message",
                    "source": { "type": "room", "roomId": "R789", "userId": "U999" },
                    "message": { "id": "3", "type": "text", "text": "room hello" }
                },
                {
                    "type": "message",
                    "source": { "type": "group", "groupId": "../bad", "userId": "U123" },
                    "message": { "type": "text", "text": "bad group" }
                },
                {
                    "type": "message",
                    "source": { "type": "user", "userId": "U123" },
                    "message": { "type": "image", "id": "4" }
                },
                {
                    "type": "message",
                    "source": { "type": "user", "userId": "U123" },
                    "message": { "type": "text", "text": "" }
                },
                {
                    "type": "follow",
                    "source": { "type": "user", "userId": "U123" }
                }
            ]
        });
        let messages = adapter.parse_webhook_events(&payload).unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].channel_id, "U123");
        assert_eq!(messages[0].sender_id, "U123");
        assert_eq!(messages[0].text, "direct hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
        assert_eq!(messages[1].channel_id, "C456");
        assert_eq!(messages[1].sender_id, "U123");
        assert_eq!(messages[2].channel_id, "R789");
        assert_eq!(messages[2].sender_id, "U999");
        assert!(
            adapter
                .parse_webhook_messages(&serde_json::json!({}))
                .unwrap()
                .is_empty()
        );
        assert!(
            adapter
                .parse_inbound_messages(&serde_json::json!({ "events": [] }))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(LINE_PLATFORM, "C456", "U123", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized("U123"));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("U123", &code).unwrap();
        assert!(adapter.is_authorized("U123"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("U999", &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        for target in ["", "  ", "X123", "U123/456", "C../bad", "R123\n456"] {
            assert!(
                adapter.send_push(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        assert!(
            adapter
                .send_reply("bad\nreply-token", "hello")
                .await
                .is_err()
        );

        let mut text_and_media = OutboundMessage::new(LINE_PLATFORM, "U123", "summary text");
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(LINE_PLATFORM, "U123", "");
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
        assert!(server.captured().is_empty());
    }

    #[tokio::test]
    async fn send_push_batches_five_messages_and_chunks_at_cap() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "a".repeat(LINE_MAX_MESSAGE_CHARS * 6);

        adapter
            .send(OutboundMessage::new(LINE_PLATFORM, "U123", &text))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected_authorization = format!("Bearer {}", test_secret("token"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/v2/bot/message/push");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert_eq!(call.body["to"], "U123");
        }
        let first_batch = calls[0].body["messages"].as_array().unwrap();
        let second_batch = calls[1].body["messages"].as_array().unwrap();
        assert_eq!(first_batch.len(), LINE_MAX_MESSAGES_PER_CALL);
        assert_eq!(second_batch.len(), 1);
        for message in first_batch.iter().chain(second_batch) {
            assert_eq!(message["type"], "text");
            assert_eq!(
                message["text"].as_str().unwrap().chars().count(),
                LINE_MAX_MESSAGE_CHARS
            );
        }
    }

    #[tokio::test]
    async fn reply_posts_messages_and_rejects_overflow() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "b".repeat(LINE_MAX_MESSAGE_CHARS + 10);

        adapter.send_reply("reply-token-1", &text).await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].path, "/v2/bot/message/reply");
        assert_eq!(calls[0].body["replyToken"], "reply-token-1");
        assert_eq!(calls[0].body["messages"].as_array().unwrap().len(), 2);

        let overflow = "c".repeat(LINE_MAX_MESSAGE_CHARS * 6);
        assert!(
            adapter
                .send_reply("reply-token-2", &overflow)
                .await
                .is_err()
        );
        assert_eq!(server.captured().len(), 1);
    }

    #[tokio::test]
    async fn send_surfaces_bounded_redacted_error_bodies() {
        let token = test_secret("token");
        let channel = test_secret("channel");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {token} and {channel} and {{ \"secret\": \"{channel}\" }} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = LineConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            &token,
            &channel,
            true,
        )
        .unwrap();
        let adapter = LineAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter.send_push("U123", "hello").await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&channel), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn endpoint_builder_preserves_base_path() {
        let url = build_endpoint(
            "https://api.line.example.org/proxy/",
            &["v2", "bot", "message", "push"],
        )
        .unwrap();
        assert_eq!(url.path(), "/proxy/v2/bot/message/push");
        assert_eq!(url.query(), None);
    }
}
