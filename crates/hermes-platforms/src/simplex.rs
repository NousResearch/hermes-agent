//! SimpleX Chat bridge adapter.
//!
//! [`SimpleXAdapter`] parses daemon JSON events and delivers text through an
//! HTTP bridge:
//!
//! - the bridge URL is validated with [`SsrfPolicy::validate_url`], resolved,
//!   and address-pinned before each batch; HTTPS is required except for
//!   loopback HTTP under the explicit private-target test flag;
//! - an optional bridge token and the required webhook secret are held in
//!   [`Zeroizing`] buffers, omitted from [`Debug`] output, and scrubbed from
//!   bounded provider error previews;
//! - targets are exactly `@contact` or `#group` with a bounded, separator-free
//!   ASCII suffix, and message bodies reject CR/NUL/controls plus CLI-shaped
//!   `/command` lines, so a target or body cannot smuggle a daemon command;
//! - webhook secrets are compared with [`Redactor::constant_time_eq`], inbound
//!   `newChatItem`/`rcvMsgContent` events are parsed without attachment
//!   fetches, and senders are admitted only through a [`PairingGate`];
//! - outbound text is split at 8000 characters (at most 32 chunks) and POST as
//!   JSON to the bridge send endpoint.

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use serde_json::Value;
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_url_for_debug, validate_outbound,
};

/// Stable lowercase platform label.
pub const SIMPLEX_PLATFORM: &str = "simplex";

/// Maximum UTF-8 characters in one bridge text chunk.
pub const SIMPLEX_MAX_MESSAGE_CHARS: usize = 8_000;

/// Maximum contact or group identifier length in bytes.
pub const SIMPLEX_MAX_TARGET_BYTES: usize = 128;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum bridge-token or webhook-secret length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Configuration for the SimpleX bridge adapter.
///
/// The optional bridge token and required webhook secret are held in
/// [`Zeroizing`] buffers and omitted from [`Debug`] output. The bridge URL is
/// validated with [`SsrfPolicy::validate_url`]; loopback HTTP requires the
/// explicit private-target test flag.
#[derive(Clone)]
pub struct SimpleXConfig {
    /// Validated bridge base URL without a trailing slash.
    bridge_url: String,
    /// Optional bearer token for the bridge.
    bridge_token: Option<Zeroizing<String>>,
    /// Shared secret presented by inbound webhooks.
    webhook_secret: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl SimpleXConfig {
    /// Construct a configuration without a bridge bearer token.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid bridge URL or
    /// webhook secret.
    pub fn new(
        bridge_url: impl Into<String>,
        webhook_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(bridge_url, webhook_secret, false)
    }

    /// Construct a configuration with a bridge bearer token.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid bridge URL,
    /// token, or webhook secret.
    pub fn new_with_bridge_token(
        bridge_url: impl Into<String>,
        bridge_token: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new(bridge_url, webhook_secret)?.with_bridge_token(bridge_token)
    }

    /// Construct a token-authenticated configuration with an explicit
    /// private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid bridge URL,
    /// token, or webhook secret.
    pub fn new_with_bridge_token_and_private_access(
        bridge_url: impl Into<String>,
        bridge_token: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(bridge_url, webhook_secret, allow_private)?
            .with_bridge_token(bridge_token)
    }

    /// Construct a configuration with an explicit private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid bridge URL or
    /// webhook secret.
    pub fn new_with_private_access(
        bridge_url: impl Into<String>,
        webhook_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let bridge_url = normalize_bridge_url(&bridge_url.into(), allow_private)?;
        let webhook_secret = Zeroizing::new(validate_webhook_secret(webhook_secret.as_ref())?);
        Ok(Self {
            bridge_url,
            bridge_token: None,
            webhook_secret,
            allow_private,
        })
    }

    /// Attach or replace the optional bridge bearer token.
    ///
    /// # Errors
    /// Returns a validation error for an empty, oversized, or header-invalid
    /// token.
    pub fn with_bridge_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        self.bridge_token = Some(Zeroizing::new(validate_bridge_token(token.as_ref())?));
        Ok(self)
    }

    /// Replace the bridge URL, preserving the current private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid URL.
    pub fn with_bridge_url(mut self, bridge_url: impl AsRef<str>) -> HermesResult<Self> {
        self.bridge_url = normalize_bridge_url(bridge_url.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every send re-validate the stored URL, so
    /// clearing this flag fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated bridge base URL.
    pub fn bridge_url(&self) -> &str {
        &self.bridge_url
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether a bridge bearer token is configured.
    pub fn has_bridge_token(&self) -> bool {
        self.bridge_token.is_some()
    }

    /// Whether the webhook secret is populated.
    pub fn has_webhook_secret(&self) -> bool {
        !self.webhook_secret.is_empty()
    }
}

impl fmt::Debug for SimpleXConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SimpleXConfig")
            .field("bridge_url", &scrub_url_for_debug(&self.bridge_url))
            .field("bridge_token", &"[REDACTED]")
            .field("webhook_secret", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the bridge base URL.
fn normalize_bridge_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SimpleX bridge URL must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "SimpleX bridge URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "SimpleX bridge URL must not contain a query or fragment".to_owned(),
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
            "SimpleX bridge URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a bounded, printable-ASCII bridge token.
fn validate_bridge_token(raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SimpleX bridge token must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "SimpleX bridge token must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_SECRET_CHARS {
        return Err(HermesError::Validation(format!(
            "SimpleX bridge token must be at most {MAX_SECRET_CHARS} characters"
        )));
    }
    if !trimmed.is_ascii() || trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SimpleX bridge token must contain only printable ASCII characters".to_owned(),
        ));
    }
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    if HeaderValue::from_str(header.as_str()).is_err() {
        return Err(HermesError::Validation(
            "SimpleX bridge token cannot form a valid authorization header".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a printable-ASCII webhook secret.
fn validate_webhook_secret(raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SimpleX webhook secret must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "SimpleX webhook secret must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_SECRET_CHARS
        || !trimmed.is_ascii()
        || trimmed.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(format!(
            "SimpleX webhook secret must be 1 to {MAX_SECRET_CHARS} printable ASCII characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Validate a SimpleX `@contact` or `#group` target.
///
/// # Errors
/// Returns a validation error unless the value begins with `@` or `#`, fits
/// [`SIMPLEX_MAX_TARGET_BYTES`], and contains only ASCII letters, digits,
/// `_`, `-`, `.`, `+`, or `=` after the sigil. Slashes, whitespace, quotes,
/// separators, controls, and line breaks are rejected.
pub fn validate_simplex_target(raw: &str) -> HermesResult<&str> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SimpleX target must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.len() < 2 || trimmed.len() > SIMPLEX_MAX_TARGET_BYTES {
        return Err(HermesError::Validation(format!(
            "SimpleX target must be 2 to {SIMPLEX_MAX_TARGET_BYTES} bytes"
        )));
    }
    let Some(sigil) = trimmed.as_bytes().first() else {
        return Err(HermesError::Validation(
            "SimpleX target must not be empty".to_owned(),
        ));
    };
    if !matches!(*sigil, b'@' | b'#') {
        return Err(HermesError::Validation(
            "SimpleX target must begin with '@' or '#'".to_owned(),
        ));
    }
    if !trimmed[1..].bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'+' | b'=')
    }) {
        return Err(HermesError::Validation(
            "SimpleX target contains a disallowed command, separator, or control character"
                .to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate outbound text against controls and CLI command prefixes.
fn validate_simplex_text(text: &str) -> HermesResult<()> {
    if text.len() > MAX_OUTBOUND_BYTES {
        return Err(HermesError::Validation(format!(
            "SimpleX outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
        )));
    }
    if text
        .chars()
        .any(|character| character.is_control() && character != '\n')
    {
        return Err(HermesError::Validation(
            "SimpleX message text must not contain CR, NUL, or control characters".to_owned(),
        ));
    }
    if text.split('\n').any(|line| {
        let line = line.trim_start();
        line.starts_with('/') || line.starts_with('\\')
    }) {
        return Err(HermesError::Validation(
            "SimpleX message text must not contain CLI command lines".to_owned(),
        ));
    }
    Ok(())
}

/// SimpleX bridge adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct SimpleXAdapter {
    /// Validated configuration.
    config: SimpleXConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl SimpleXAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    ///
    /// # Errors
    /// Returns a validation or security refusal when a stored field no longer
    /// passes validation or the pairing secret is unusable.
    pub fn new(mut config: SimpleXConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.bridge_url = normalize_bridge_url(&config.bridge_url, config.allow_private)?;
        config.webhook_secret =
            Zeroizing::new(validate_webhook_secret(config.webhook_secret.as_str())?);
        if let Some(token) = config.bridge_token.as_deref() {
            config.bridge_token = Some(Zeroizing::new(validate_bridge_token(token)?));
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &SimpleXConfig {
        &self.config
    }

    /// Compare a presented webhook secret in constant time.
    pub fn verify_webhook_secret(&self, provided: &str) -> bool {
        let expected = self.config.webhook_secret.as_str().as_bytes();
        let provided = provided.trim().as_bytes();
        !expected.is_empty() && Redactor::constant_time_eq(expected, provided)
    }

    /// Parse a daemon event containing `newChatItem` or `newChatItems`.
    ///
    /// Events may be wrapped in `{"corrId": ..., "resp": {...}}` or supplied at
    /// the top level. Direct messages map to `@contact`; groups map to
    /// `#group` with the group member as sender. Sent echoes, non-text content,
    /// and attachment-bearing items are skipped.
    ///
    /// # Errors
    /// Returns a validation error only when a declared `chatItems` member is
    /// not an array.
    pub fn parse_webhook_event(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let response = payload
            .get("resp")
            .filter(|value| value.is_object())
            .unwrap_or(payload);
        let event_type = response
            .get("type")
            .or_else(|| payload.get("type"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let mut messages = Vec::new();
        if event_type == "newChatItems" {
            let Some(items) = response.get("chatItems") else {
                return Ok(messages);
            };
            let Some(items) = items.as_array() else {
                return Err(HermesError::Validation(
                    "SimpleX chatItems member must be an array".to_owned(),
                ));
            };
            for item in items {
                Self::parse_one_chat_item(item, &mut messages);
            }
        } else if event_type == "newChatItem" || response.get("chatItem").is_some() {
            Self::parse_one_chat_item(response, &mut messages);
        }
        Ok(messages)
    }

    /// Alias for [`SimpleXAdapter::parse_webhook_event`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_event(payload)
    }

    /// Alias for [`SimpleXAdapter::parse_webhook_event`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_webhook_payload(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_event(payload)
    }

    /// Authorize an inbound SimpleX message through the pairing gate.
    ///
    /// # Errors
    /// Returns a validation refusal for a foreign platform label or a security
    /// refusal when the sender has not completed pairing.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(SIMPLEX_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{SIMPLEX_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(SIMPLEX_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(SIMPLEX_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    ///
    /// # Errors
    /// Returns an error when the gate's outstanding-code bound is reached.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    ///
    /// # Errors
    /// Returns a pairing error for an invalid, expired, or locked-out code.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(SIMPLEX_PLATFORM, sender_id, code)
    }

    /// Send text to a validated `@contact` or `#group` target.
    ///
    /// Long bodies are split at [`SIMPLEX_MAX_MESSAGE_CHARS`] characters (at
    /// most 32 chunks). The bridge URL is resolved, SSRF-validated, and
    /// address-pinned once for the batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed targets, command-shaped or
    /// oversized text, a security refusal for an unvetted destination, and
    /// provider errors for transport failures or non-2xx responses.
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        let target = validate_simplex_target(target)?;
        let base = normalize_bridge_url(&self.config.bridge_url, self.config.allow_private)?;
        validate_webhook_secret(self.config.webhook_secret.as_str())?;
        if let Some(token) = self.config.bridge_token.as_deref() {
            validate_bridge_token(token)?;
        }
        validate_simplex_text(text)?;
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, SIMPLEX_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "SimpleX outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_send_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let token = self.config.bridge_token.as_deref().map(String::as_str);
        let authorization = bridge_authorization(token)?;
        for chunk in &chunks {
            let payload = serde_json::json!({
                "target": target,
                "text": chunk,
            });
            let mut request = client.post(url.as_str()).json(&payload);
            if let Some(header) = authorization.as_ref() {
                request = request.header(AUTHORIZATION, header.clone());
            }
            let response = request
                .send()
                .await
                .map_err(|error| transport_error(error, &self.config))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_simplex_error(&body, &self.config);
                return Err(HermesError::Provider(format!(
                    "SimpleX bridge send returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }
}

impl fmt::Debug for SimpleXAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SimpleXAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for SimpleXAdapter {
    fn platform(&self) -> &str {
        SIMPLEX_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, SIMPLEX_PLATFORM)?;
        validate_simplex_target(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

impl SimpleXAdapter {
    /// Parse one `newChatItem` candidate into zero or one inbound message.
    fn parse_one_chat_item(payload: &Value, messages: &mut Vec<InboundMessage>) {
        let Some(chat_item) = payload.get("chatItem").filter(|value| value.is_object()) else {
            return;
        };
        let Some(chat_info) = chat_item.get("chatInfo") else {
            return;
        };
        let direction = chat_item
            .get("chatDir")
            .and_then(|value| value.get("type"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        if matches!(direction, "directSnd" | "groupSnd") {
            return;
        }
        let Some(content) = chat_item.get("content") else {
            return;
        };
        if content.get("type").and_then(Value::as_str) != Some("rcvMsgContent") {
            return;
        }
        if content.get("file").is_some() || chat_item.get("file").is_some() {
            return;
        }
        let Some(msg_content) = content.get("msgContent") else {
            return;
        };
        let Some(text) = msg_content.get("text").and_then(Value::as_str) else {
            return;
        };
        if text.trim().is_empty() {
            return;
        }
        let chat_type = chat_info
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let (channel_id, sender_id) = match chat_type {
            "direct" => {
                let Some(contact) = chat_info.get("contact") else {
                    return;
                };
                let Some(contact_id) = json_id(contact.get("contactId")) else {
                    return;
                };
                (format!("@{contact_id}"), contact_id)
            }
            "group" => {
                let Some(group) = chat_info.get("groupInfo") else {
                    return;
                };
                let Some(group_id) = json_id(group.get("groupId")) else {
                    return;
                };
                let Some(member_id) = chat_item
                    .get("chatDir")
                    .and_then(|value| value.get("groupMember"))
                    .and_then(|value| value.get("memberId"))
                    .and_then(json_id_value)
                else {
                    return;
                };
                (format!("#{group_id}"), member_id)
            }
            _ => return,
        };
        if validate_simplex_target(&channel_id).is_err()
            || validate_simplex_target(&format!("@{sender_id}")).is_err()
        {
            return;
        }
        messages.push(InboundMessage {
            platform: SIMPLEX_PLATFORM.to_owned(),
            channel_id,
            sender_id,
            text: text.to_owned(),
            timestamp: OffsetDateTime::now_utc(),
        });
    }
}

/// Build the bridge send endpoint below a validated base URL.
fn build_send_url(bridge_url: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(bridge_url) else {
        return Err(HermesError::Validation(
            "SimpleX bridge URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "SimpleX bridge URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["send"]);
    drop(segments);
    Ok(url)
}

/// Build an optional sensitive bridge authorization header.
fn bridge_authorization(token: Option<&str>) -> HermesResult<Option<HeaderValue>> {
    let Some(token) = token.filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    let value = Zeroizing::new(format!("Bearer {token}"));
    let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
        HermesError::Validation(
            "SimpleX bridge token cannot form a valid authorization header".to_owned(),
        )
    })?;
    header.set_sensitive(true);
    Ok(Some(header))
}

/// Extract a non-empty identifier from a JSON string or number.
fn json_id(value: Option<&Value>) -> Option<String> {
    value.and_then(json_id_value)
}

/// Extract a non-empty identifier from a JSON value.
fn json_id_value(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        Value::Number(number) => number.as_i64().map(|value| value.to_string()),
        _ => None,
    }
}

/// Map a transport failure to a bounded, credential-free provider error.
fn transport_error(error: reqwest::Error, config: &SimpleXConfig) -> HermesError {
    let detail = scrub_simplex_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("SimpleX request transport failure: {detail}"))
}

/// Scrub the bridge token and webhook secret before bounding a preview.
fn scrub_simplex_error(raw: &str, config: &SimpleXConfig) -> String {
    let mut stripped = raw.to_owned();
    let token = config.bridge_token.as_deref().map_or("", String::as_str);
    for secret in [token, config.webhook_secret.as_str()] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
        }
    }
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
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

    /// Build a synthetic credential without embedding a production-shaped key.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Build a direct target without embedding a command-shaped literal.
    fn test_contact(local: &str) -> String {
        ["", local].join("@")
    }

    /// Build a group target.
    fn test_group(local: &str) -> String {
        ["#", local].join("")
    }

    /// Build an adapter with public defaults.
    fn default_adapter() -> SimpleXAdapter {
        let config = SimpleXConfig::new("https://bridge.example.org", test_secret("webhook"))
            .unwrap()
            .with_bridge_token(test_secret("token"))
            .unwrap();
        SimpleXAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Build a loopback adapter.
    fn loopback_adapter(server: &MockServer) -> SimpleXAdapter {
        let config = SimpleXConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_secret("webhook"),
            true,
        )
        .unwrap()
        .with_bridge_token(test_secret("token"))
        .unwrap();
        SimpleXAdapter::new(config, test_secret("pairing")).unwrap()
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

    /// Build a direct chat event.
    fn direct_event(contact_id: &str, text: &str) -> Value {
        serde_json::json!({
            "type": "newChatItem",
            "chatItem": {
                "chatInfo": {
                    "type": "direct",
                    "contact": { "contactId": contact_id }
                },
                "chatDir": { "type": "directRcv" },
                "content": {
                    "type": "rcvMsgContent",
                    "msgContent": { "text": text }
                }
            }
        })
    }

    /// Build a group chat event.
    fn group_event(group_id: &str, member_id: &str, text: &str) -> Value {
        serde_json::json!({
            "resp": {
                "type": "newChatItem",
                "chatItem": {
                    "chatInfo": {
                        "type": "group",
                        "groupInfo": { "groupId": group_id }
                    },
                    "chatDir": {
                        "type": "groupRcv",
                        "groupMember": { "memberId": member_id }
                    },
                    "content": {
                        "type": "rcvMsgContent",
                        "msgContent": { "text": text }
                    }
                }
            }
        })
    }

    #[test]
    fn target_validation_blocks_commands_separators_and_controls() {
        assert_eq!(
            validate_simplex_target(&test_contact("alice")).unwrap(),
            "@alice"
        );
        assert_eq!(validate_simplex_target(&test_group("42")).unwrap(), "#42");
        for bad in [
            "",
            "@",
            "#",
            "alice",
            "@/delete",
            "@/connect",
            "#../../group",
            "@bad target",
            "@bad\ntarget",
            "@bad\0target",
            "@bad:target",
            "@bad;target",
            "@bad\"target",
            "@bad\\target",
            "@alice\n",
        ] {
            assert!(
                validate_simplex_target(bad).is_err(),
                "target accepted: {bad:?}"
            );
        }
        let oversized = format!("@a{}", "b".repeat(SIMPLEX_MAX_TARGET_BYTES));
        assert!(validate_simplex_target(&oversized).is_err());
        for bad in [
            "normal\rtext",
            "normal\0text",
            "/delete",
            "line one\n /connect",
            "line one\n/delete",
        ] {
            assert!(
                validate_simplex_text(bad).is_err(),
                "text accepted: {bad:?}"
            );
        }
        assert!(validate_simplex_text("normal\ntext").is_ok());
    }

    #[test]
    fn config_refuses_private_targets_and_redacts_debug() {
        let userinfo = ["https://user:secret", "bridge.example.org"].join("@");
        for bad in [
            "",
            "http://bridge.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            userinfo.as_str(),
            "https://bridge.example.org?token=1",
        ] {
            assert!(
                SimpleXConfig::new_with_private_access(bad, test_secret("webhook"), false).is_err(),
                "URL accepted: {bad}"
            );
        }
        let webhook = test_secret("webhook");
        let token = test_secret("token");
        let config = SimpleXConfig::new("https://bridge.example.org", &webhook)
            .unwrap()
            .with_bridge_token(&token)
            .unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(config.has_bridge_token());
        assert!(config.has_webhook_secret());
        assert!(SimpleXConfig::new("https://bridge.example.org", "bad\nsecret").is_err());
        assert!(
            SimpleXConfig::new("https://bridge.example.org", &webhook)
                .unwrap()
                .with_bridge_token("bad token\n")
                .is_err()
        );
        let loopback =
            SimpleXConfig::new_with_private_access("http://127.0.0.1:8080/", &webhook, true)
                .unwrap();
        assert_eq!(loopback.bridge_url(), "http://127.0.0.1:8080");
        assert!(loopback.allows_private_targets());
        assert!(
            SimpleXAdapter::new(loopback.with_private_access(false), test_secret("pairing"))
                .is_err()
        );
    }

    #[test]
    fn webhook_secret_and_event_parser_handle_direct_group_echo_and_files() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        assert!(adapter.verify_webhook_secret(&format!("  {secret} ")));
        assert!(!adapter.verify_webhook_secret(&format!("{secret}x")));
        assert!(!adapter.verify_webhook_secret(""));

        let direct = adapter
            .parse_webhook_event(&direct_event("7", "direct text"))
            .unwrap();
        assert_eq!(direct.len(), 1);
        assert_eq!(direct[0].platform, SIMPLEX_PLATFORM);
        assert_eq!(direct[0].channel_id, "@7");
        assert_eq!(direct[0].sender_id, "7");
        assert_eq!(direct[0].text, "direct text");

        let group = adapter
            .parse_webhook_event(&group_event("42", "9", "group text"))
            .unwrap();
        assert_eq!(group.len(), 1);
        assert_eq!(group[0].channel_id, "#42");
        assert_eq!(group[0].sender_id, "9");
        assert_eq!(group[0].text, "group text");

        let batch = adapter
            .parse_inbound_events(&serde_json::json!({
                "type": "newChatItems",
                "chatItems": [
                    direct_event("8", "one"),
                    direct_event("9", "two")
                ]
            }))
            .unwrap();
        assert_eq!(batch.len(), 2);
        assert!(
            adapter
                .parse_inbound_events(&serde_json::json!({
                    "type": "newChatItems",
                    "chatItems": "bad"
                }))
                .is_err()
        );

        let sent = serde_json::json!({
            "type": "newChatItem",
            "chatItem": {
                "chatInfo": {
                    "type": "direct",
                    "contact": { "contactId": "7" }
                },
                "chatDir": { "type": "directSnd" },
                "content": {
                    "type": "rcvMsgContent",
                    "msgContent": { "text": "echo" }
                }
            }
        });
        assert!(adapter.parse_webhook_event(&sent).unwrap().is_empty());
        let media = serde_json::json!({
            "type": "newChatItem",
            "chatItem": {
                "chatInfo": {
                    "type": "direct",
                    "contact": { "contactId": "7" }
                },
                "chatDir": { "type": "directRcv" },
                "content": {
                    "type": "rcvMsgContent",
                    "file": { "fileId": 1 },
                    "msgContent": { "text": "attachment" }
                }
            }
        });
        assert!(adapter.parse_webhook_event(&media).unwrap().is_empty());
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(SIMPLEX_PLATFORM, "@7", "7", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized("7"));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("7", &code).unwrap();
        assert!(adapter.is_authorized("7"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("8", &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_chunks_text_with_optional_bearer_auth() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let target = test_contact("alice");
        let text = "a".repeat(SIMPLEX_MAX_MESSAGE_CHARS + 1);

        adapter
            .send(OutboundMessage::new(SIMPLEX_PLATFORM, &target, &text))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected_authorization = format!("Bearer {}", test_secret("token"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/send");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert_eq!(call.body["target"], target);
        }
    }

    #[tokio::test]
    async fn send_rejects_commands_overflow_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let target = test_contact("alice");

        for bad_target in ["@/delete", "#../../group", "@bad target", "@bad\ntarget"] {
            assert!(
                adapter.send_message(bad_target, "hello").await.is_err(),
                "target accepted: {bad_target:?}"
            );
        }
        for bad_text in ["/delete", "line one\n /connect", "bad\rtext", "bad\0text"] {
            assert!(
                adapter.send_message(&target, bad_text).await.is_err(),
                "text accepted: {bad_text:?}"
            );
        }
        let overflow = "a".repeat(SIMPLEX_MAX_MESSAGE_CHARS * (MAX_OUTBOUND_CHUNKS + 1));
        assert!(adapter.send_message(&target, &overflow).await.is_err());

        let mut text_and_media = OutboundMessage::new(SIMPLEX_PLATFORM, &target, "summary text");
        text_and_media
            .media
            .push("https://example.org/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(SIMPLEX_PLATFORM, &target, "");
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
    async fn provider_errors_are_bounded_and_redacted() {
        let token = test_secret("token");
        let webhook = test_secret("webhook");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {token} and {webhook}, plus {{ \"token\": \"{token}\" }} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = SimpleXConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            &webhook,
            true,
        )
        .unwrap()
        .with_bridge_token(&token)
        .unwrap();
        let adapter = SimpleXAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_message(&test_contact("alice"), "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn endpoint_builder_preserves_a_proxy_path() {
        let url = build_send_url("https://bridge.example.org/proxy/").unwrap();
        assert_eq!(url.path(), "/proxy/send");
        assert_eq!(url.query(), None);
    }
}
