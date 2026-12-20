//! BlueBubbles Private/REST API adapter.
//!
//! [`BlueBubblesAdapter`] accepts `new-message` webhooks and sends plain text
//! through `/api/v1/message/text`:
//!
//! - the server base URL is validated with [`SsrfPolicy::validate_url`],
//!   resolved, and address-pinned; redirects are disabled by the pinned client;
//! - the server password is held in a [`Zeroizing`] buffer, sent only in the
//!   documented query parameter, and removed from [`Debug`] output and every
//!   bounded error preview, including its percent-encoded form;
//! - webhook credentials are compared with [`Redactor::constant_time_eq`], and
//!   a callback token derived from the password is used by default so the
//!   server password is never advertised in a callback URL;
//! - chat GUIDs are validated as exactly `service;kind;identifier` with
//!   ASCII-only identifiers, rejecting traversal and control characters;
//! - inbound `new-message` events are admitted only through a [`PairingGate`],
//!   while outbound text is chunked at 4000 characters with a deterministic
//!   `tempGuid` per chunk.

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use serde_json::Value;
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_url_for_debug, validate_identity_field,
    validate_outbound,
};

/// BlueBubbles webhook HMAC hasher.
type HmacSha256 = Hmac<Sha256>;

/// Stable lowercase platform label.
pub const BLUEBUBBLES_PLATFORM: &str = "bluebubbles";

/// Maximum UTF-8 characters per outbound iMessage text chunk.
pub const BLUEBUBBLES_MAX_MESSAGE_CHARS: usize = 4_000;

/// Maximum chat-GUID length in bytes.
pub const BLUEBUBBLES_MAX_CHAT_GUID_BYTES: usize = 256;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum sender identity length, in characters.
const MAX_SENDER_CHARS: usize = 320;

/// Maximum accepted chat service name length in bytes.
const MAX_SERVICE_BYTES: usize = 32;

/// Maximum accepted chat identifier length in bytes.
const MAX_IDENTIFIER_BYTES: usize = 160;

/// Label mixed into the derived callback credential.
const WEBHOOK_TOKEN_LABEL: &[u8] = b"bluebubbles-webhook";

/// Configuration for the BlueBubbles adapter.
///
/// The server password and callback credential are held in [`Zeroizing`]
/// buffers. [`Debug`] output redacts both and strips URL credentials/query
/// data from the displayed server origin.
#[derive(Clone)]
pub struct BlueBubblesConfig {
    /// Validated server base URL without a trailing slash.
    server_url: String,
    /// BlueBubbles server password.
    server_password: Zeroizing<String>,
    /// Constant-time webhook verification credential.
    webhook_secret: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl BlueBubblesConfig {
    /// Construct a configuration and derive a callback credential.
    pub fn new(
        server_url: impl Into<String>,
        server_password: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(server_url, server_password, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        server_url: impl Into<String>,
        server_password: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let server_url = normalize_server_url(&server_url.into(), allow_private)?;
        validate_identity_field(
            "bluebubbles server password",
            server_password.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        let server_password = Zeroizing::new(server_password.as_ref().to_owned());
        let webhook_secret = Zeroizing::new(derive_webhook_secret(server_password.as_str())?);
        Ok(Self {
            server_url,
            server_password,
            webhook_secret,
            allow_private,
        })
    }

    /// Replace the callback credential with an explicitly provisioned value.
    pub fn with_webhook_secret(mut self, secret: impl AsRef<str>) -> HermesResult<Self> {
        validate_identity_field(
            "bluebubbles webhook secret",
            secret.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        self.webhook_secret = Zeroizing::new(secret.as_ref().trim().to_owned());
        Ok(self)
    }

    /// Replace the server URL, preserving the current private-target policy.
    pub fn with_server_url(mut self, server_url: impl AsRef<str>) -> HermesResult<Self> {
        self.server_url = normalize_server_url(server_url.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every send re-validate the URL, so clearing
    /// the flag fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated server base URL.
    pub fn server_url(&self) -> &str {
        &self.server_url
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether a server password is configured.
    pub fn has_password(&self) -> bool {
        !self.server_password.is_empty()
    }

    /// Whether a callback credential is configured.
    pub fn has_webhook_secret(&self) -> bool {
        !self.webhook_secret.is_empty()
    }
}

impl fmt::Debug for BlueBubblesConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlueBubblesConfig")
            .field("server_url", &scrub_url_for_debug(&self.server_url))
            .field("server_password", &"[REDACTED]")
            .field("webhook_secret", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the BlueBubbles server base URL.
fn normalize_server_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "bluebubbles server URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "bluebubbles server URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "bluebubbles server URL must not contain a query or fragment".to_owned(),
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
            "bluebubbles server URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Derive the callback credential without advertising the server password.
fn derive_webhook_secret(server_password: &str) -> HermesResult<String> {
    let Ok(mut mac) = HmacSha256::new_from_slice(server_password.as_bytes()) else {
        return Err(HermesError::Validation(
            "bluebubbles server password cannot key the callback credential".to_owned(),
        ));
    };
    mac.update(WEBHOOK_TOKEN_LABEL);
    Ok(hex::encode(mac.finalize().into_bytes()))
}

/// Validate and return a canonical BlueBubbles chat GUID.
///
/// The accepted shape is `service;kind;identifier`, where `service` is a short
/// ASCII name, `kind` is exactly `-` or `+`, and `identifier` uses only ASCII
/// letters, digits, `+`, `@`, `.`, `_`, and `-`. Dots are allowed inside an
/// address but a traversal segment is rejected.
pub fn validate_bluebubbles_chat_guid(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > BLUEBUBBLES_MAX_CHAT_GUID_BYTES {
        return Err(HermesError::Validation(format!(
            "bluebubbles chat GUID must be at most {BLUEBUBBLES_MAX_CHAT_GUID_BYTES} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must not contain control characters".to_owned(),
        ));
    }
    let mut parts = trimmed.split(';');
    let service = parts.next();
    let kind = parts.next();
    let identifier = parts.next();
    if service.is_none() || kind.is_none() || identifier.is_none() || parts.next().is_some() {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must match 'service;kind;identifier'".to_owned(),
        ));
    }
    let Some(service) = service else {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must match 'service;kind;identifier'".to_owned(),
        ));
    };
    let Some(kind) = kind else {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must match 'service;kind;identifier'".to_owned(),
        ));
    };
    let Some(identifier) = identifier else {
        return Err(HermesError::Validation(
            "bluebubbles chat GUID must match 'service;kind;identifier'".to_owned(),
        ));
    };
    if service.is_empty()
        || service.len() > MAX_SERVICE_BYTES
        || !service
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(HermesError::Validation(
            "bluebubbles chat service must be ASCII letters, digits, '-', '_'".to_owned(),
        ));
    }
    if kind != "-" && kind != "+" {
        return Err(HermesError::Validation(
            "bluebubbles chat kind must be '-' or '+'".to_owned(),
        ));
    }
    if identifier.is_empty()
        || identifier.len() > MAX_IDENTIFIER_BYTES
        || identifier == "."
        || identifier == ".."
        || identifier.contains("..")
        || !identifier.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'@' | b'.' | b'_' | b'-')
        })
    {
        return Err(HermesError::Validation(
            "bluebubbles chat identifier contains unsupported characters".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Alias for [`validate_bluebubbles_chat_guid`].
pub fn validate_bluebubbles_chat_id(raw: &str) -> HermesResult<&str> {
    validate_bluebubbles_chat_guid(raw)
}

/// BlueBubbles REST adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct BlueBubblesAdapter {
    /// Validated configuration.
    config: BlueBubblesConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl BlueBubblesAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: BlueBubblesConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.server_url = normalize_server_url(&config.server_url, config.allow_private)?;
        validate_identity_field(
            "bluebubbles server password",
            config.server_password.as_str(),
            MAX_SECRET_CHARS,
        )?;
        validate_identity_field(
            "bluebubbles webhook secret",
            config.webhook_secret.as_str(),
            MAX_SECRET_CHARS,
        )?;
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &BlueBubblesConfig {
        &self.config
    }

    /// Verify a callback credential in constant time.
    pub fn verify_webhook_secret(&self, supplied: &str) -> bool {
        let supplied = supplied.trim();
        !supplied.is_empty()
            && !self.config.webhook_secret.as_str().is_empty()
            && Redactor::constant_time_eq(
                supplied.as_bytes(),
                self.config.webhook_secret.as_str().as_bytes(),
            )
    }

    /// Alias for [`BlueBubblesAdapter::verify_webhook_secret`].
    pub fn verify_webhook_token(&self, supplied: &str) -> bool {
        self.verify_webhook_secret(supplied)
    }

    /// Parse BlueBubbles `new-message` webhook payloads.
    ///
    /// The parser accepts flat records and records nested under `data`, reads
    /// newer `data.chats[0].guid` shapes, skips self-sent and non-message
    /// events, and ignores attachment-only messages because this adapter does
    /// not fetch sender-selected media.
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let record = payload
            .get("data")
            .filter(|value| value.is_object())
            .unwrap_or(payload);
        let event_type = payload
            .get("type")
            .or_else(|| payload.get("event"))
            .or_else(|| record.get("type"))
            .and_then(Value::as_str);
        if let Some(event_type) = event_type
            && !matches!(event_type, "new-message" | "message" | "updated-message")
        {
            return Ok(Vec::new());
        }
        if record
            .get("isFromMe")
            .or_else(|| record.get("fromMe"))
            .or_else(|| record.get("is_from_me"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            return Ok(Vec::new());
        }
        if record
            .get("associatedMessageType")
            .and_then(Value::as_i64)
            .is_some_and(|code| (2_000..=2_005).contains(&code) || (3_000..=3_005).contains(&code))
        {
            return Ok(Vec::new());
        }
        let Some(text) = ["text", "message", "body"]
            .iter()
            .find_map(|key| record.get(*key).and_then(Value::as_str))
        else {
            return Ok(Vec::new());
        };
        let text = text.trim();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let chat_guid = record
            .get("chatGuid")
            .or_else(|| record.get("chat_guid"))
            .or_else(|| payload.get("chatGuid"))
            .or_else(|| payload.get("chat_guid"))
            .or_else(|| {
                record
                    .get("chats")
                    .and_then(Value::as_array)
                    .and_then(|chats| chats.first())
                    .and_then(|chat| chat.get("guid").or_else(|| chat.get("chatGuid")))
            })
            .and_then(Value::as_str);
        let Some(chat_guid) = chat_guid.and_then(|raw| validate_bluebubbles_chat_guid(raw).ok())
        else {
            return Ok(Vec::new());
        };
        let sender = record
            .pointer("/handle/address")
            .and_then(Value::as_str)
            .or_else(|| record.get("sender").and_then(Value::as_str))
            .or_else(|| record.get("from").and_then(Value::as_str))
            .or_else(|| record.get("address").and_then(Value::as_str))
            .or_else(|| record.get("chatIdentifier").and_then(Value::as_str))
            .or_else(|| record.get("identifier").and_then(Value::as_str));
        let Some(sender) = sender.map(str::trim).filter(|value| !value.is_empty()) else {
            return Ok(Vec::new());
        };
        if validate_identity_field("bluebubbles sender", sender, MAX_SENDER_CHARS).is_err() {
            return Ok(Vec::new());
        }
        Ok(vec![InboundMessage {
            platform: BLUEBUBBLES_PLATFORM.to_owned(),
            channel_id: chat_guid.to_owned(),
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp: bluebubbles_timestamp(
                record.get("dateCreated").or_else(|| record.get("date")),
            ),
        }])
    }

    /// Alias for [`BlueBubblesAdapter::parse_webhook_events`].
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`BlueBubblesAdapter::parse_webhook_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`BlueBubblesAdapter::parse_webhook_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Authorize an inbound BlueBubbles message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(BLUEBUBBLES_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{BLUEBUBBLES_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(BLUEBUBBLES_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(BLUEBUBBLES_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(BLUEBUBBLES_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(BLUEBUBBLES_PLATFORM, sender_id, code)
    }

    /// Send text to a validated chat GUID.
    ///
    /// Long bodies are split at [`BLUEBUBBLES_MAX_MESSAGE_CHARS`] characters
    /// (at most 32 chunks). Each chunk carries a deterministic `tempGuid`, and
    /// the destination is resolved, SSRF-validated, and address-pinned once.
    pub async fn send_text(&self, chat_guid: &str, text: &str) -> HermesResult<()> {
        let chat_guid = validate_bluebubbles_chat_guid(chat_guid)?;
        let base = normalize_server_url(&self.config.server_url, self.config.allow_private)?;
        validate_identity_field(
            "bluebubbles server password",
            self.config.server_password.as_str(),
            MAX_SECRET_CHARS,
        )?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "bluebubbles outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, BLUEBUBBLES_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "bluebubbles outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_text_message_url(&base, self.config.server_password.as_str())?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for (index, chunk) in chunks.iter().enumerate() {
            let payload = serde_json::json!({
                "chatGuid": chat_guid,
                "tempGuid": deterministic_temp_guid(chat_guid, index, chunk),
                "message": chunk.as_str(),
            });
            let response = client
                .post(url.as_str())
                .json(&payload)
                .send()
                .await
                .map_err(|error| bluebubbles_transport_error(error, self))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_bluebubbles_error(&body, self.config.server_password.as_str());
                return Err(HermesError::Provider(format!(
                    "bluebubbles message POST returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`BlueBubblesAdapter::send_text`].
    pub async fn send_message(&self, chat_guid: &str, text: &str) -> HermesResult<()> {
        self.send_text(chat_guid, text).await
    }
}

impl fmt::Debug for BlueBubblesAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BlueBubblesAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for BlueBubblesAdapter {
    fn platform(&self) -> &str {
        BLUEBUBBLES_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, BLUEBUBBLES_PLATFORM)?;
        validate_bluebubbles_chat_guid(&msg.channel_id)?;
        self.send_text(&msg.channel_id, &msg.text).await
    }
}

/// Build `/api/v1/message/text` with the documented password query parameter.
fn build_text_message_url(server_url: &str, server_password: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(server_url) else {
        return Err(HermesError::Validation(
            "bluebubbles server URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "bluebubbles server URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["api", "v1", "message", "text"]);
    drop(segments);
    if !server_password.is_empty() {
        url.query_pairs_mut()
            .append_pair("password", server_password);
    }
    Ok(url)
}

/// Derive a stable per-chunk temporary GUID.
fn deterministic_temp_guid(chat_guid: &str, index: usize, chunk: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(chat_guid.as_bytes());
    hasher.update([0_u8]);
    hasher.update(index.to_be_bytes());
    hasher.update([0_u8]);
    hasher.update(chunk.as_bytes());
    let digest = hasher.finalize();
    format!("temp-{}", hex::encode(&digest[..16]))
}

/// Map a transport failure to a bounded, password-free provider error.
fn bluebubbles_transport_error(error: reqwest::Error, adapter: &BlueBubblesAdapter) -> HermesError {
    let raw = error.without_url().to_string();
    let detail = scrub_bluebubbles_error(&raw, adapter.config.server_password.as_str());
    HermesError::Provider(format!("bluebubbles request transport failure: {detail}"))
}

/// Redact the raw and both query-encoded forms of the password, generic secret
/// shapes, and the preview bound.
fn scrub_bluebubbles_error(raw: &str, server_password: &str) -> String {
    let mut stripped = raw.to_owned();
    if !server_password.is_empty() {
        stripped = stripped.replace(server_password, "[REDACTED]");
        let percent_encoded: String =
            url::form_urlencoded::byte_serialize(server_password.as_bytes()).collect();
        if !percent_encoded.is_empty() {
            stripped = stripped.replace(&percent_encoded, "[REDACTED]");
        }
        let mut serializer = url::form_urlencoded::Serializer::new(String::new());
        let _ = serializer.append_pair("password", server_password);
        let form_pair = serializer.finish();
        if let Some(form_encoded) = form_pair.strip_prefix("password=")
            && !form_encoded.is_empty()
        {
            stripped = stripped.replace(form_encoded, "[REDACTED]");
        }
        stripped = stripped.replace(&form_pair, "password=[REDACTED]");
    }
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// Parse a BlueBubbles millisecond timestamp or RFC 3339 string.
fn bluebubbles_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let Some(raw) = raw else {
        return OffsetDateTime::now_utc();
    };
    if let Some(text) = raw.as_str() {
        if let Ok(parsed) = OffsetDateTime::parse(text, &Rfc3339) {
            return parsed;
        }
        if let Ok(millis) = text.parse::<i64>()
            && let Ok(parsed) =
                OffsetDateTime::from_unix_timestamp(millis.checked_div(1_000).unwrap_or_default())
        {
            return parsed;
        }
    }
    raw.as_i64()
        .and_then(|millis| OffsetDateTime::from_unix_timestamp(millis.checked_div(1_000)?).ok())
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
    fn default_adapter() -> BlueBubblesAdapter {
        let config =
            BlueBubblesConfig::new("https://bluebubbles.example.org", test_secret("password"))
                .unwrap();
        BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter wired to a local mock.
    fn loopback_adapter(server: &MockServer) -> BlueBubblesAdapter {
        let config = BlueBubblesConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_secret("password"),
            true,
        )
        .unwrap();
        BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap()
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
    fn chat_guid_validation_accepts_and_rejects() {
        assert_eq!(
            validate_bluebubbles_chat_guid("iMessage;-;+15551234567").unwrap(),
            "iMessage;-;+15551234567"
        );
        assert_eq!(
            validate_bluebubbles_chat_guid("SMS;+;chat123456789").unwrap(),
            "SMS;+;chat123456789"
        );
        let email_chat_id = format!("iMessage;-;{}", ["person", "example.org"].join("@"));
        assert_eq!(
            validate_bluebubbles_chat_id(&email_chat_id).unwrap(),
            email_chat_id
        );
        for bad in [
            "",
            "iMessage",
            "iMessage;-",
            "iMessage;-;",
            "iMessage;-;+1555/1234",
            "iMessage;-;../escape",
            "iMessage;-;a..b",
            "iMessage;-;a b",
            "iMessage;-;a?b",
            "iMessage;-;a#b",
            "iMessage;-;a\nb",
            "iMessage;x;+15551234567",
            "iMessage;-;+15551234567;extra",
            "/;-;+15551234567",
            "iMessage;-;é",
        ] {
            assert!(
                validate_bluebubbles_chat_guid(bad).is_err(),
                "GUID accepted: {bad:?}"
            );
        }
        let oversized = format!("iMessage;-;{}", "a".repeat(MAX_IDENTIFIER_BYTES + 1));
        assert!(validate_bluebubbles_chat_guid(&oversized).is_err());
    }

    #[test]
    fn config_refuses_private_targets_and_control_characters() {
        let userinfo_url = format!(
            "https://{}",
            ["user:secret", "bluebubbles.example.org"].join("@")
        );
        for bad in [
            "",
            "   ",
            "http://bluebubbles.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://bluebubbles.example.org",
            userinfo_url.as_str(),
            "https://bluebubbles.example.org?password=1",
            "https://bluebubbles.example.org#fragment",
        ] {
            assert!(
                BlueBubblesConfig::new_with_private_access(bad, test_secret("password"), false)
                    .is_err(),
                "URL accepted: {bad}"
            );
        }
        let error = BlueBubblesConfig::new_with_private_access(
            "https://bluebubbles.example.org/\u{1}path",
            test_secret("password"),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("control characters"), "{error}");
        assert!(!error.contains("bluebubbles.example.org"), "{error}");

        let config = BlueBubblesConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_secret("password"),
            true,
        )
        .unwrap();
        assert_eq!(config.server_url(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        let adapter = BlueBubblesAdapter::new(config.clone(), test_secret("pairing")).unwrap();
        assert!(
            BlueBubblesAdapter::new(
                adapter.config().clone().with_private_access(false),
                test_secret("pairing")
            )
            .is_err()
        );
    }

    #[test]
    fn debug_output_and_derived_secret_redact_password() {
        let password = test_secret("password");
        let config = BlueBubblesConfig::new("https://bluebubbles.example.org", &password).unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(config.has_password());
        assert!(config.has_webhook_secret());

        let derived = derive_webhook_secret(&password).unwrap();
        assert_eq!(derived.len(), 64);
        assert!(!derived.contains(&password));
        let explicit = test_secret("webhook");
        let config = config.with_webhook_secret(&explicit).unwrap();
        let adapter = BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(!rendered.contains(&explicit), "{rendered}");
        assert!(BlueBubblesConfig::new("https://bluebubbles.example.org", "").is_err());
        assert!(
            BlueBubblesConfig::new("https://bluebubbles.example.org", "bad\npassword").is_err()
        );
    }

    #[test]
    fn webhook_secret_comparison_is_constant_time_and_fail_closed() {
        let secret = test_secret("webhook");
        let config =
            BlueBubblesConfig::new("https://bluebubbles.example.org", test_secret("password"))
                .unwrap()
                .with_webhook_secret(&secret)
                .unwrap();
        let adapter = BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap();
        assert!(adapter.verify_webhook_secret(&secret));
        assert!(adapter.verify_webhook_secret(&format!("  {secret}  ")));
        assert!(!adapter.verify_webhook_secret(&test_secret("different")));
        assert!(!adapter.verify_webhook_secret(""));
        assert!(!adapter.verify_webhook_secret(&secret[1..]));
    }

    #[test]
    fn inbound_parser_extracts_new_message_payload_shapes() {
        let adapter = default_adapter();
        let sender_email = ["person", "example.org"].join("@");
        let flat = serde_json::json!({
            "type": "new-message",
            "chatGuid": "iMessage;-;+15557654321",
            "text": "flat hello",
            "handle": { "address": "+15557654321" },
            "dateCreated": 1_700_000_000_123_i64
        });
        let nested = serde_json::json!({
            "type": "new-message",
            "data": {
                "guid": "message-1",
                "message": "nested hello",
                "handle": { "address": sender_email.as_str() },
                "chats": [{ "guid": "iMessage;+;chat987654321" }],
                "dateCreated": "2024-01-01T00:00:00Z"
            }
        });
        let self_sent = serde_json::json!({
            "type": "new-message",
            "chatGuid": "iMessage;-;+15557654321",
            "text": "self",
            "isFromMe": true,
            "handle": { "address": "+15557654321" }
        });
        let reaction = serde_json::json!({
            "type": "updated-message",
            "chatGuid": "iMessage;-;+15557654321",
            "text": "reaction"
        });
        let attachment_only = serde_json::json!({
            "type": "new-message",
            "data": {
                "chatGuid": "iMessage;-;+15557654321",
                "handle": { "address": "+15557654321" },
                "attachments": [{ "guid": "attachment-1" }]
            }
        });
        let malformed = serde_json::json!({
            "type": "new-message",
            "data": {
                "chatGuid": "iMessage;-;../escape",
                "text": "bad",
                "handle": { "address": "+15557654321" }
            }
        });
        let lifecycle = serde_json::json!({ "type": "typing-indicator", "data": {} });

        let flat_messages = adapter.parse_webhook_events(&flat).unwrap();
        assert_eq!(flat_messages.len(), 1);
        assert_eq!(flat_messages[0].platform, BLUEBUBBLES_PLATFORM);
        assert_eq!(flat_messages[0].channel_id, "iMessage;-;+15557654321");
        assert_eq!(flat_messages[0].sender_id, "+15557654321");
        assert_eq!(flat_messages[0].text, "flat hello");
        assert_eq!(flat_messages[0].timestamp.unix_timestamp(), 1_700_000_000);

        let nested_messages = adapter.parse_webhook_messages(&nested).unwrap();
        assert_eq!(nested_messages.len(), 1);
        assert_eq!(nested_messages[0].channel_id, "iMessage;+;chat987654321");
        assert_eq!(nested_messages[0].sender_id, sender_email);
        assert_eq!(nested_messages[0].text, "nested hello");
        assert_eq!(nested_messages[0].timestamp.unix_timestamp(), 1_704_067_200);

        for payload in [
            &self_sent,
            &reaction,
            &attachment_only,
            &malformed,
            &lifecycle,
        ] {
            assert!(
                adapter.parse_inbound_messages(payload).unwrap().is_empty(),
                "payload accepted: {payload}"
            );
        }
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(
            BLUEBUBBLES_PLATFORM,
            "iMessage;-;+15557654321",
            "+15557654321",
            "hello",
        );
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized("+15557654321"));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("+15557654321", &code).unwrap();
        assert!(adapter.is_authorized("+15557654321"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("+15557654322", &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_guids_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        for guid in [
            "",
            "iMessage",
            "iMessage;-;",
            "iMessage;-;../escape",
            "iMessage;-;a b",
            "iMessage;-;a\nb",
        ] {
            assert!(
                adapter.send_text(guid, "hello").await.is_err(),
                "GUID accepted: {guid:?}"
            );
        }

        let mut text_and_media = OutboundMessage::new(
            BLUEBUBBLES_PLATFORM,
            "iMessage;-;+15557654321",
            "summary text",
        );
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only =
            OutboundMessage::new(BLUEBUBBLES_PLATFORM, "iMessage;-;+15557654321", "");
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
    async fn send_chunks_text_with_deterministic_temp_guids() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "a".repeat(9_000);
        let guid = "iMessage;-;+15557654321";

        adapter
            .send(OutboundMessage::new(BLUEBUBBLES_PLATFORM, guid, &text))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 3);
        let mut temporary_guids = Vec::new();
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/api/v1/message/text");
            assert_eq!(call.authorization, None);
            assert_eq!(call.body["chatGuid"], guid);
            let temp = call.body["tempGuid"].as_str().unwrap();
            assert!(temp.starts_with("temp-"), "{temp}");
            temporary_guids.push(temp.to_owned());
        }
        assert_ne!(temporary_guids[0], temporary_guids[1]);
        assert_eq!(
            calls[0].body["message"].as_str().unwrap().chars().count(),
            BLUEBUBBLES_MAX_MESSAGE_CHARS
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["message"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);

        adapter.send_text(guid, "same body").await.unwrap();
        adapter.send_text(guid, "same body").await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 5);
        assert_eq!(calls[3].body["tempGuid"], calls[4].body["tempGuid"]);
        let expected_temp = deterministic_temp_guid(guid, 0, "same body");
        assert_eq!(
            calls[3].body["tempGuid"].as_str(),
            Some(expected_temp.as_str())
        );
    }

    #[tokio::test]
    async fn send_surfaces_bounded_redacted_error_bodies() {
        let password = format!("{} p@ss&value", test_secret("password"));
        let encoded: String = url::form_urlencoded::byte_serialize(password.as_bytes()).collect();
        assert_ne!(password, encoded);
        let form_encoded = encoded.replace("%20", "+");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {password}, {encoded}, {form_encoded}, and password={encoded} password={form_encoded} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = BlueBubblesConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            &password,
            true,
        )
        .unwrap();
        let adapter = BlueBubblesAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_text("iMessage;-;+15557654321", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(!rendered.contains(&encoded), "{rendered}");
        assert!(!rendered.contains(&form_encoded), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn message_url_contains_only_the_documented_query_credential() {
        let password = format!("{} p@ss&value", test_secret("password"));
        let url =
            build_text_message_url("https://bluebubbles.example.org/proxy/", &password).unwrap();
        assert_eq!(url.path(), "/proxy/api/v1/message/text");
        assert_eq!(
            url.query_pairs()
                .find(|(key, _)| key == "password")
                .map(|(_, value)| value.into_owned()),
            Some(password)
        );
        assert_eq!(
            url.query_pairs()
                .filter(|(key, _)| key == "password")
                .count(),
            1
        );
    }

    #[test]
    fn error_scrubbing_removes_raw_and_encoded_password() {
        let password = format!("{} p@ss&value", test_secret("password"));
        let encoded: String = url::form_urlencoded::byte_serialize(password.as_bytes()).collect();
        assert_ne!(password, encoded);
        let form_encoded = encoded.replace("%20", "+");
        let raw = format!(
            "request failed: password={encoded} password={form_encoded} raw={password} {}",
            "x".repeat(2_000)
        );
        let preview = scrub_bluebubbles_error(&raw, &password);
        assert!(!preview.contains(&password), "{preview}");
        assert!(!preview.contains(&encoded), "{preview}");
        assert!(!preview.contains(&form_encoded), "{preview}");
        assert!(preview.chars().count() <= crate::MAX_ERROR_BODY_CHARS);
    }
}
