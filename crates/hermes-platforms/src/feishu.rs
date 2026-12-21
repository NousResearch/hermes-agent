//! Feishu / Lark Open Platform adapter.
//!
//! [`FeishuAdapter`] verifies Lark event callbacks and delivers text through the
//! IM v1 message API:
//!
//! - `X-Lark-Signature` is the lowercase SHA-256 digest of timestamp, nonce,
//!   encrypt key, and raw body, compared with [`Redactor::constant_time_eq`];
//! - a verification-token check and a bounded timestamp window protect
//!   `url_verification` challenges and event callbacks from replay;
//! - `receive_id_type` is restricted to the four documented values, and every
//!   recipient identifier has a strict bounded grammar;
//! - the API base is SSRF-validated, resolved, and address-pinned with
//!   redirects disabled; the app secret and tenant token are [`Zeroizing`];
//! - inbound senders are admitted only through a [`PairingGate`].

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use serde_json::Value;
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_APPLICATION_BODY_BYTES, MAX_ERROR_BODY_BYTES, PairingAuth, application_error_code,
    pinned_http_client, read_error_body_bounded, resolve_and_validate, sanitize_url_error,
    scrub_error_preview, scrub_url_for_debug, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const FEISHU_PLATFORM: &str = "feishu";

/// Default Feishu Open Platform origin.
pub const DEFAULT_FEISHU_API_BASE: &str = "https://open.feishu.cn";

/// Default Lark Open Platform origin.
pub const DEFAULT_LARK_API_BASE: &str = "https://open.larksuite.com";

/// Maximum UTF-8 characters per outbound text chunk.
pub const FEISHU_MAX_MESSAGE_CHARS: usize = 4_000;

/// Maximum accepted callback clock skew, in seconds.
pub const FEISHU_MAX_CLOCK_SKEW_SECS: i64 = 3_600;

/// Maximum receive identifier length, in bytes.
pub const FEISHU_MAX_RECEIVE_ID_BYTES: usize = 256;

/// Maximum nonce length, in bytes.
const MAX_NONCE_BYTES: usize = 256;

/// Maximum signature-header length, in characters.
const MAX_SIGNATURE_CHARS: usize = 512;

/// Maximum app/verification credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum challenge length, in bytes.
const MAX_CHALLENGE_BYTES: usize = 4_096;

/// Supported `receive_id_type` values.
const RECEIVE_ID_TYPES: [&str; 4] = ["open_id", "user_id", "union_id", "chat_id"];

/// Configuration for the Feishu / Lark adapter.
///
/// The app secret, verification token, encrypt key, and optional tenant token
/// are held in [`Zeroizing`] buffers and never rendered by [`Debug`].
#[derive(Clone)]
pub struct FeishuConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Application id.
    app_id: String,
    /// Application secret.
    app_secret: Zeroizing<String>,
    /// Event callback verification token.
    verification_token: Zeroizing<String>,
    /// Event callback encryption key used by the signature formula.
    encrypt_key: Zeroizing<String>,
    /// Optional pre-acquired tenant access token.
    tenant_access_token: Option<Zeroizing<String>>,
    /// Recipient identifier type used by outbound messages.
    receive_id_type: String,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl FeishuConfig {
    /// Construct a configuration with the default Feishu API origin.
    pub fn new(
        app_id: impl AsRef<str>,
        app_secret: impl AsRef<str>,
        verification_token: impl AsRef<str>,
        encrypt_key: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_FEISHU_API_BASE,
            app_id,
            app_secret,
            verification_token,
            encrypt_key,
            false,
        )
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        app_id: impl AsRef<str>,
        app_secret: impl AsRef<str>,
        verification_token: impl AsRef<str>,
        encrypt_key: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let app_id = validate_app_id(app_id.as_ref())?;
        let app_secret = Zeroizing::new(validate_header_secret(
            "feishu app secret",
            app_secret.as_ref(),
        )?);
        let verification_token = Zeroizing::new(validate_callback_secret(
            "feishu verification token",
            verification_token.as_ref(),
        )?);
        let encrypt_key = Zeroizing::new(validate_callback_secret(
            "feishu encrypt key",
            encrypt_key.as_ref(),
        )?);
        Ok(Self {
            api_base,
            app_id,
            app_secret,
            verification_token,
            encrypt_key,
            tenant_access_token: None,
            receive_id_type: "chat_id".to_owned(),
            allow_private,
        })
    }

    /// Replace the API base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Set the outbound recipient identifier type.
    pub fn with_receive_id_type(mut self, receive_id_type: impl AsRef<str>) -> HermesResult<Self> {
        let validated = validate_receive_id_type(receive_id_type.as_ref())?.to_owned();
        self.receive_id_type = validated;
        Ok(self)
    }

    /// Attach a pre-acquired tenant access token.
    pub fn with_tenant_access_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        let token = validate_header_secret("feishu tenant access token", token.as_ref())?;
        self.tenant_access_token = Some(Zeroizing::new(token));
        Ok(self)
    }

    /// Validated API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Application id.
    pub fn app_id(&self) -> &str {
        &self.app_id
    }

    /// Configured outbound recipient identifier type.
    pub fn receive_id_type(&self) -> &str {
        &self.receive_id_type
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether a tenant token was supplied directly.
    pub fn has_tenant_access_token(&self) -> bool {
        self.tenant_access_token.is_some()
    }
}

impl fmt::Debug for FeishuConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FeishuConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("app_id", &self.app_id)
            .field("app_secret", &"[REDACTED]")
            .field("verification_token", &"[REDACTED]")
            .field("encrypt_key", &"[REDACTED]")
            .field("tenant_access_token", &"[REDACTED]")
            .field("receive_id_type", &self.receive_id_type)
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate a Feishu or Lark API base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "feishu API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "feishu API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "feishu API base URL must not contain a query or fragment".to_owned(),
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
            "feishu API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe credential.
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

/// Validate a callback token or encrypt key.
fn validate_callback_secret(kind: &str, raw: &str) -> HermesResult<String> {
    validate_identity_field(kind, raw, MAX_SECRET_CHARS)?;
    Ok(raw.trim().to_owned())
}

/// Validate a bounded application identifier.
fn validate_app_id(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > FEISHU_MAX_RECEIVE_ID_BYTES {
        return Err(HermesError::Validation(
            "feishu app id must be non-empty and bounded".to_owned(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "feishu app id must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate one of the four documented `receive_id_type` values.
pub fn validate_receive_id_type(raw: &str) -> HermesResult<&str> {
    if raw.trim() != raw || !RECEIVE_ID_TYPES.contains(&raw) {
        return Err(HermesError::Validation(
            "feishu receive_id_type must be open_id, user_id, union_id, or chat_id".to_owned(),
        ));
    }
    Ok(raw)
}

/// Validate a Feishu recipient identifier for a declared `receive_id_type`.
pub fn validate_feishu_receive_id<'a>(
    receive_id_type: &str,
    raw: &'a str,
) -> HermesResult<&'a str> {
    let receive_id_type = validate_receive_id_type(receive_id_type)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > FEISHU_MAX_RECEIVE_ID_BYTES {
        return Err(HermesError::Validation(
            "feishu receive id must be non-empty and bounded".to_owned(),
        ));
    }
    let valid = trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'));
    if !valid {
        return Err(HermesError::Validation(
            "feishu receive id must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
    }
    let required_prefix = match receive_id_type {
        "open_id" => Some("ou_"),
        "union_id" => Some("on_"),
        "chat_id" => Some("oc_"),
        _ => None,
    };
    if let Some(prefix) = required_prefix
        && (!trimmed.starts_with(prefix) || trimmed.len() == prefix.len())
    {
        return Err(HermesError::Validation(format!(
            "feishu {receive_id_type} must begin with '{prefix}'"
        )));
    }
    Ok(trimmed)
}

/// Parse a callback timestamp expressed in seconds or milliseconds.
fn parse_timestamp_secs(raw: &str) -> Option<i64> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 20
        || !trimmed.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let value = trimmed.parse::<i64>().ok()?;
    if trimmed.len() >= 13 {
        value.checked_div(1_000)
    } else {
        Some(value)
    }
}

/// Whether a timestamp is inside the bounded replay window around `now`.
fn timestamp_is_fresh(raw: &str, now: OffsetDateTime) -> bool {
    let Some(seconds) = parse_timestamp_secs(raw) else {
        return false;
    };
    let difference = (seconds - now.unix_timestamp()).unsigned_abs();
    difference <= u64::try_from(FEISHU_MAX_CLOCK_SKEW_SECS).unwrap_or(u64::MAX)
}

/// Compute the lowercase hex Lark callback signature.
fn callback_signature(encrypt_key: &str, timestamp: &str, nonce: &str, body: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(timestamp.as_bytes());
    digest.update(nonce.as_bytes());
    digest.update(encrypt_key.as_bytes());
    digest.update(body);
    hex::encode(digest.finalize())
}

/// Feishu / Lark adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct FeishuAdapter {
    /// Validated configuration.
    config: FeishuConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl FeishuAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: FeishuConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.app_id = validate_app_id(&config.app_id)?;
        config.app_secret = Zeroizing::new(validate_header_secret(
            "feishu app secret",
            config.app_secret.as_str(),
        )?);
        config.verification_token = Zeroizing::new(validate_callback_secret(
            "feishu verification token",
            config.verification_token.as_str(),
        )?);
        config.encrypt_key = Zeroizing::new(validate_callback_secret(
            "feishu encrypt key",
            config.encrypt_key.as_str(),
        )?);
        let validated = validate_receive_id_type(&config.receive_id_type)?.to_owned();
        config.receive_id_type = validated;
        if let Some(token) = config.tenant_access_token.as_ref() {
            let validated = validate_header_secret("feishu tenant access token", token.as_str())?;
            config.tenant_access_token = Some(Zeroizing::new(validated));
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &FeishuConfig {
        &self.config
    }

    /// Verify a Lark callback signature against the raw request body at an
    /// explicit clock value.
    ///
    /// The signature header is the lowercase hex SHA-256 digest of
    /// `timestamp + nonce + encrypt_key + body`. An empty or oversized nonce,
    /// an absent signature, and a stale timestamp all return `false`.
    pub fn verify_webhook_signature_at(
        &self,
        timestamp: &str,
        nonce: &str,
        body: &[u8],
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        let signature = signature.trim();
        let nonce = nonce.trim();
        if signature.is_empty()
            || signature.len() > MAX_SIGNATURE_CHARS
            || nonce.is_empty()
            || nonce.len() > MAX_NONCE_BYTES
            || nonce.chars().any(char::is_control)
            || !timestamp_is_fresh(timestamp, now)
        {
            return false;
        }
        let expected = callback_signature(
            self.config.encrypt_key.as_str(),
            timestamp.trim(),
            nonce,
            body,
        );
        Redactor::constant_time_eq(expected.as_bytes(), signature.as_bytes())
    }

    /// Verify a Lark callback signature using the current clock.
    pub fn verify_webhook_signature(
        &self,
        timestamp: &str,
        nonce: &str,
        body: &[u8],
        signature: &str,
    ) -> bool {
        self.verify_webhook_signature_at(
            timestamp,
            nonce,
            body,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Alias for [`FeishuAdapter::verify_webhook_signature`].
    pub fn verify_signature(
        &self,
        timestamp: &str,
        nonce: &str,
        body: &[u8],
        signature: &str,
    ) -> bool {
        self.verify_webhook_signature(timestamp, nonce, body, signature)
    }

    /// Verify a callback or challenge verification token in constant time.
    pub fn verify_verification_token(&self, supplied: &str) -> bool {
        let supplied = supplied.trim();
        !supplied.is_empty()
            && !self.config.verification_token.is_empty()
            && Redactor::constant_time_eq(
                supplied.as_bytes(),
                self.config.verification_token.as_str().as_bytes(),
            )
    }

    /// Alias for [`FeishuAdapter::verify_verification_token`].
    pub fn verify_webhook_token(&self, supplied: &str) -> bool {
        self.verify_verification_token(supplied)
    }

    /// Handle a `url_verification` callback and return its challenge.
    ///
    /// Other event types return `None`. A `url_verification` event with a
    /// missing, mismatched, or malformed token fails closed.
    pub fn handle_url_verification(&self, payload: &Value) -> HermesResult<Option<String>> {
        if payload.get("type").and_then(Value::as_str) != Some("url_verification") {
            return Ok(None);
        }
        let token = payload
            .get("token")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Security("feishu url verification token is missing".to_owned())
            })?;
        if !self.verify_verification_token(token) {
            return Err(HermesError::Security(
                "feishu url verification token mismatch".to_owned(),
            ));
        }
        let challenge = payload
            .get("challenge")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty() && value.len() <= MAX_CHALLENGE_BYTES)
            .filter(|value| !value.chars().any(char::is_control))
            .ok_or_else(|| {
                HermesError::Validation("feishu url verification challenge is invalid".to_owned())
            })?;
        Ok(Some(challenge.to_owned()))
    }

    /// Alias for [`FeishuAdapter::handle_url_verification`].
    pub fn url_verification_challenge(&self, payload: &Value) -> HermesResult<Option<String>> {
        self.handle_url_verification(payload)
    }

    /// Parse Feishu v2 `im.message.receive_v1` text callbacks.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        if payload.get("type").and_then(Value::as_str) == Some("url_verification") {
            return Ok(messages);
        }
        if payload
            .pointer("/header/event_type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind != "im.message.receive_v1")
        {
            return Ok(messages);
        }
        Self::parse_one_event(payload, &mut messages);
        Ok(messages)
    }

    /// Alias for [`FeishuAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one event object, skipping malformed payloads.
    fn parse_one_event(payload: &Value, messages: &mut Vec<InboundMessage>) {
        let event = payload.get("event").unwrap_or(payload);
        let Some(message) = event.get("message") else {
            return;
        };
        if message.get("message_type").and_then(Value::as_str) != Some("text") {
            return;
        }
        let text = message
            .get("content")
            .and_then(Value::as_str)
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            .and_then(|value| {
                value
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .map(str::to_owned)
            });
        let Some(text) = text else {
            return;
        };
        let chat_id = message
            .get("chat_id")
            .and_then(Value::as_str)
            .and_then(|raw| validate_feishu_receive_id("chat_id", raw).ok());
        let sender = event
            .pointer("/sender/sender_id/open_id")
            .or_else(|| event.pointer("/sender/sender_id/user_id"))
            .or_else(|| event.pointer("/sender/sender_id/union_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| {
                !value.is_empty()
                    && value.len() <= FEISHU_MAX_RECEIVE_ID_BYTES
                    && !value.chars().any(char::is_control)
            });
        let (Some(chat_id), Some(sender_id)) = (chat_id, sender) else {
            return;
        };
        messages.push(InboundMessage {
            platform: FEISHU_PLATFORM.to_owned(),
            channel_id: chat_id.to_owned(),
            sender_id: sender_id.to_owned(),
            text,
            timestamp: feishu_timestamp(
                payload
                    .pointer("/header/create_time")
                    .or_else(|| event.get("create_time")),
            ),
        });
    }

    /// Alias for [`FeishuAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`FeishuAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Authorize an inbound Feishu message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(FEISHU_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{FEISHU_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(FEISHU_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(FEISHU_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(FEISHU_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(FEISHU_PLATFORM, sender_id, code)
    }

    /// Send text to a validated recipient using the configured id type.
    pub async fn send_message(&self, receive_id: &str, text: &str) -> HermesResult<()> {
        let receive_id = validate_feishu_receive_id(&self.config.receive_id_type, receive_id)?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "feishu outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, FEISHU_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "feishu outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        let tenant_token = match self.config.tenant_access_token.as_ref() {
            Some(token) => Zeroizing::new(token.as_str().to_owned()),
            None => self.fetch_tenant_access_token(&base).await?,
        };
        let endpoint = build_message_url(&base, &self.config.receive_id_type)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = bearer_header(tenant_token.as_str())?;
        for chunk in &chunks {
            let content = serde_json::json!({ "text": chunk.as_str() }).to_string();
            let payload = serde_json::json!({
                "receive_id": receive_id,
                "msg_type": "text",
                "content": content,
            });
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, authorization.clone())
                .json(&payload)
                .send()
                .await
                .map_err(|error| feishu_transport_error(error, &self.config))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_feishu_error(&body, &self.config);
                return Err(HermesError::Provider(format!(
                    "feishu message send returned HTTP {status}: {preview}"
                )));
            }
            let body = read_error_body_bounded(response, MAX_APPLICATION_BODY_BYTES).await;
            if let Some(code) = application_error_code(&body, "code") {
                return Err(HermesError::Provider(format!(
                    "feishu message send returned application code {code}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`FeishuAdapter::send_message`].
    pub async fn send_text(&self, receive_id: &str, text: &str) -> HermesResult<()> {
        self.send_message(receive_id, text).await
    }

    /// Exchange the app credentials for a tenant access token.
    async fn fetch_tenant_access_token(&self, base: &str) -> HermesResult<Zeroizing<String>> {
        let endpoint = build_tenant_token_url(base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let payload = serde_json::json!({
            "app_id": self.config.app_id,
            "app_secret": self.config.app_secret.as_str(),
        });
        let response = client
            .post(url.as_str())
            .json(&payload)
            .send()
            .await
            .map_err(|error| feishu_transport_error(error, &self.config))?;
        let status = response.status();
        let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
        if !status.is_success() {
            let preview = scrub_feishu_error(&body, &self.config);
            return Err(HermesError::Provider(format!(
                "feishu tenant token returned HTTP {status}: {preview}"
            )));
        }
        let parsed = serde_json::from_str::<Value>(&body).map_err(|_| {
            HermesError::Provider("feishu tenant token response was not valid JSON".to_owned())
        })?;
        if parsed
            .get("code")
            .and_then(Value::as_i64)
            .is_some_and(|code| code != 0)
        {
            return Err(HermesError::Provider(
                "feishu tenant token request was rejected".to_owned(),
            ));
        }
        let token = parsed
            .get("tenant_access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Provider("feishu tenant token response omitted the token".to_owned())
            })?;
        let token = validate_header_secret("feishu tenant access token", token)?;
        Ok(Zeroizing::new(token))
    }
}

impl fmt::Debug for FeishuAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FeishuAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for FeishuAdapter {
    fn platform(&self) -> &str {
        FEISHU_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, FEISHU_PLATFORM)?;
        validate_feishu_receive_id(&self.config.receive_id_type, &msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Build the tenant-token endpoint below a validated base.
fn build_tenant_token_url(api_base: &str) -> HermesResult<Url> {
    build_path_url(
        api_base,
        &["open-apis", "auth", "v3", "tenant_access_token", "internal"],
    )
}

/// Build the IM message endpoint below a validated base.
fn build_message_url(api_base: &str, receive_id_type: &str) -> HermesResult<Url> {
    let receive_id_type = validate_receive_id_type(receive_id_type)?;
    let mut url = build_path_url(api_base, &["open-apis", "im", "v1", "messages"])?;
    url.query_pairs_mut()
        .append_pair("receive_id_type", receive_id_type);
    Ok(url)
}

/// Append a fixed path below a validated base URL.
fn build_path_url(api_base: &str, path: &[&str]) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "feishu API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "feishu API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(path);
    drop(segments);
    Ok(url)
}

/// Build a sensitive bearer authorization header.
fn bearer_header(token: &str) -> HermesResult<HeaderValue> {
    let value = Zeroizing::new(format!("Bearer {token}"));
    let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
        HermesError::Validation("feishu tenant token is not valid header text".to_owned())
    })?;
    header.set_sensitive(true);
    Ok(header)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn feishu_transport_error(error: reqwest::Error, config: &FeishuConfig) -> HermesError {
    let detail = scrub_feishu_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("feishu transport failure: {detail}"))
}

/// Scrub app secrets and tokens from a bounded error preview.
fn scrub_feishu_error(raw: &str, config: &FeishuConfig) -> String {
    let mut stripped = raw.to_owned();
    for secret in [
        config.app_secret.as_str(),
        config.verification_token.as_str(),
        config.encrypt_key.as_str(),
    ] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
        }
    }
    if let Some(token) = config.tenant_access_token.as_ref()
        && !token.is_empty()
    {
        stripped = stripped.replace(token.as_str(), "[REDACTED]");
    }
    scrub_error_preview(&stripped, "")
}

/// Parse a Feishu millisecond timestamp, falling back to the current clock.
fn feishu_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let millis = raw.and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
    });
    millis
        .and_then(|value| {
            let seconds = if value >= 1_000_000_000_000 {
                value.checked_div(1_000)?
            } else {
                value
            };
            OffsetDateTime::from_unix_timestamp(seconds).ok()
        })
        .unwrap_or_else(OffsetDateTime::now_utc)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use axum::http::StatusCode;

    use super::*;
    use crate::testutil::MockServer;

    /// Build a synthetic credential without resembling a production key.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> FeishuAdapter {
        let config = FeishuConfig::new(
            "cli_test_app",
            test_secret("app-secret"),
            test_secret("verification"),
            test_secret("encrypt"),
        )
        .unwrap();
        FeishuAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter with a pre-acquired tenant token.
    fn loopback_adapter(server: &MockServer) -> FeishuAdapter {
        let config = FeishuConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "cli_test_app",
            test_secret("app-secret"),
            test_secret("verification"),
            test_secret("encrypt"),
            true,
        )
        .unwrap()
        .with_tenant_access_token(test_secret("tenant"))
        .unwrap();
        FeishuAdapter::new(config, test_secret("pairing")).unwrap()
    }

    #[test]
    fn receive_id_types_and_values_fail_closed() {
        for valid in RECEIVE_ID_TYPES {
            assert_eq!(validate_receive_id_type(valid).unwrap(), valid);
        }
        for bad in ["", "email", "open_id ", "OPEN_ID", "chat-id", "open_id\n"] {
            assert!(
                validate_receive_id_type(bad).is_err(),
                "receive type accepted: {bad:?}"
            );
        }
        assert_eq!(
            validate_feishu_receive_id("open_id", " ou_abc123 ").unwrap(),
            "ou_abc123"
        );
        assert_eq!(
            validate_feishu_receive_id("chat_id", "oc_chat_1").unwrap(),
            "oc_chat_1"
        );
        assert_eq!(
            validate_feishu_receive_id("user_id", "user_1").unwrap(),
            "user_1"
        );
        for (kind, bad) in [
            ("open_id", ""),
            ("open_id", "chat_1"),
            ("open_id", "ou_"),
            ("open_id", "ou_a/b"),
            ("open_id", "ou_a?x=1"),
            ("chat_id", "oc_a\nb"),
            ("user_id", "../user"),
            ("user_id", "user 1"),
        ] {
            assert!(
                validate_feishu_receive_id(kind, bad).is_err(),
                "{kind} accepted: {bad:?}"
            );
        }
        let oversized = "ou_".to_owned() + &"a".repeat(FEISHU_MAX_RECEIVE_ID_BYTES);
        assert!(validate_feishu_receive_id("open_id", &oversized).is_err());
    }

    #[test]
    fn config_refuses_private_urls_and_control_characters() {
        for bad in [
            "http://open.feishu.cn",
            "https://10.1.2.3",
            "https://127.0.0.1",
            "https://169.254.169.254",
            "ftp://open.feishu.cn",
            "https://open.feishu.cn?x=1",
            "https://open.feishu.cn#frag",
        ] {
            assert!(
                FeishuConfig::new_with_private_access(
                    bad,
                    "cli_test_app",
                    test_secret("app-secret"),
                    test_secret("verification"),
                    test_secret("encrypt"),
                    false,
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let error = FeishuConfig::new_with_private_access(
            "https://open.feishu.cn/\u{1}",
            "cli_test_app",
            test_secret("app-secret"),
            test_secret("verification"),
            test_secret("encrypt"),
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("control characters"), "{error}");
        let config = FeishuConfig::new_with_private_access(
            format!("https://{}", ["open.feishu.cn", ""].concat()),
            "cli_test_app",
            test_secret("app-secret"),
            test_secret("verification"),
            test_secret("encrypt"),
            false,
        )
        .unwrap();
        assert_eq!(config.api_base(), DEFAULT_FEISHU_API_BASE);
        assert_eq!(config.receive_id_type(), "chat_id");
        assert_eq!(
            config
                .clone()
                .with_receive_id_type("open_id")
                .unwrap()
                .receive_id_type(),
            "open_id"
        );
        assert!(config.with_receive_id_type("email").is_err());
    }

    #[test]
    fn debug_output_redacts_every_secret() {
        let app_secret = test_secret("app-secret");
        let verification = test_secret("verification");
        let encrypt = test_secret("encrypt");
        let tenant = test_secret("tenant");
        let config = FeishuConfig::new("cli_test_app", &app_secret, &verification, &encrypt)
            .unwrap()
            .with_tenant_access_token(&tenant)
            .unwrap();
        let rendered = format!("{config:?}");
        for secret in [&app_secret, &verification, &encrypt, &tenant] {
            assert!(!rendered.contains(secret), "secret leaked: {rendered}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let adapter = FeishuAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        for secret in [&app_secret, &verification, &encrypt, &tenant] {
            assert!(!rendered.contains(secret), "secret leaked: {rendered}");
        }
        assert!(
            FeishuConfig::new(
                "bad app",
                test_secret("app-secret"),
                test_secret("verification"),
                test_secret("encrypt"),
            )
            .is_err()
        );
        assert!(
            FeishuConfig::new(
                "cli_test_app",
                "bad\r\nsecret",
                test_secret("verification"),
                test_secret("encrypt"),
            )
            .is_err()
        );
    }

    #[test]
    fn signatures_and_tokens_accept_valid_and_reject_tampering() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "nonce-1";
        let body = br#"{"type":"event_callback"}"#;
        let signature =
            callback_signature(test_secret("encrypt").as_str(), &timestamp, nonce, body);
        assert!(adapter.verify_webhook_signature_at(&timestamp, nonce, body, &signature, now));
        assert!(adapter.verify_webhook_signature_at(
            &timestamp,
            nonce,
            body,
            &format!("  {signature} "),
            now
        ));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, body, "not-hex", now));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, body, "", now));
        assert!(!adapter.verify_webhook_signature_at(
            &timestamp,
            nonce,
            br#"{"type":"tampered"}"#,
            &signature,
            now
        ));
        assert!(!adapter.verify_webhook_signature_at("", nonce, body, &signature, now));
        assert!(!adapter.verify_webhook_signature_at(
            &timestamp,
            "bad\nnonce",
            body,
            &signature,
            now
        ));
        let stale = (now.unix_timestamp() - FEISHU_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature =
            callback_signature(test_secret("encrypt").as_str(), &stale, nonce, body);
        assert!(!adapter.verify_webhook_signature_at(&stale, nonce, body, &stale_signature, now));

        let verification = test_secret("verification");
        assert!(adapter.verify_verification_token(&format!(" {verification} ")));
        assert!(adapter.verify_webhook_token(&verification));
        assert!(!adapter.verify_verification_token(""));
        assert!(!adapter.verify_verification_token(&format!("{verification}x")));
    }

    #[test]
    fn url_verification_returns_challenge_and_fails_closed() {
        let adapter = default_adapter();
        let challenge = "abcdef123456";
        let payload = serde_json::json!({
            "type": "url_verification",
            "token": test_secret("verification"),
            "challenge": challenge,
        });
        assert_eq!(
            adapter.handle_url_verification(&payload).unwrap(),
            Some(challenge.to_owned())
        );
        assert_eq!(
            adapter.url_verification_challenge(&payload).unwrap(),
            Some(challenge.to_owned())
        );
        assert_eq!(
            adapter
                .handle_url_verification(&serde_json::json!({ "type": "event_callback" }))
                .unwrap(),
            None
        );
        let wrong = serde_json::json!({
            "type": "url_verification",
            "token": test_secret("wrong"),
            "challenge": challenge,
        });
        assert!(matches!(
            adapter.handle_url_verification(&wrong),
            Err(HermesError::Security(_))
        ));
        let missing = serde_json::json!({
            "type": "url_verification",
            "challenge": challenge,
        });
        assert!(adapter.handle_url_verification(&missing).is_err());
        let empty = serde_json::json!({
            "type": "url_verification",
            "token": test_secret("verification"),
            "challenge": "   ",
        });
        assert!(adapter.handle_url_verification(&empty).is_err());
    }

    #[test]
    fn inbound_parser_handles_v2_text_and_skips_malformed_events() {
        let adapter = default_adapter();
        let payload = serde_json::json!({
            "schema": "2.0",
            "header": {
                "event_type": "im.message.receive_v1",
                "create_time": "1700000000000"
            },
            "event": {
                "sender": { "sender_id": { "open_id": "ou_sender_1" } },
                "message": {
                    "message_type": "text",
                    "chat_id": "oc_chat_1",
                    "content": "{\"text\":\"hello\"}"
                }
            }
        });
        let messages = adapter.parse_webhook_events(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, FEISHU_PLATFORM);
        assert_eq!(messages[0].channel_id, "oc_chat_1");
        assert_eq!(messages[0].sender_id, "ou_sender_1");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);

        let malformed = [
            serde_json::json!({ "type": "url_verification" }),
            serde_json::json!({
                "header": { "event_type": "im.chat.updated_v1" },
                "event": {}
            }),
            serde_json::json!({
                "event": {
                    "sender": { "sender_id": { "open_id": "ou_sender_1" } },
                    "message": {
                        "message_type": "image",
                        "chat_id": "oc_chat_1",
                        "content": "{}"
                    }
                }
            }),
            serde_json::json!({
                "event": {
                    "sender": { "sender_id": { "open_id": "ou_sender_1" } },
                    "message": {
                        "message_type": "text",
                        "chat_id": "../bad",
                        "content": "{\"text\":\"bad\"}"
                    }
                }
            }),
        ];
        for event in malformed {
            assert_eq!(
                adapter.parse_inbound_messages(&event).unwrap().len(),
                0,
                "malformed event parsed: {event}"
            );
        }
    }

    #[test]
    fn pairing_gate_rejects_then_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(FEISHU_PLATFORM, "oc_chat_1", "ou_sender_1", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("ou_sender_1", &code).unwrap();
        assert!(adapter.is_authorized("ou_sender_1"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("ou_sender_2", &code).is_err());
        let foreign = InboundMessage::new("other", "oc_chat_1", "ou_sender_1", "hello");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        for target in ["", "chat_1", "oc_", "oc_chat/1", "oc_chat?x=1"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut message = OutboundMessage::new(FEISHU_PLATFORM, "oc_chat_1", "hello");
        message
            .media
            .push("https://example.com/chart.png".to_owned());
        let error = adapter.send(message).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(server.captured().len(), 0);
    }

    #[tokio::test]
    async fn send_chunks_utf8_text_with_tenant_bearer_auth() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = format!(
            "{}{}",
            "a".repeat(FEISHU_MAX_MESSAGE_CHARS - 1),
            "é".repeat(2)
        );
        adapter.send_message("oc_chat_1", &text).await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected = format!("Bearer {}", test_secret("tenant"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/open-apis/im/v1/messages");
            assert_eq!(call.authorization.as_deref(), Some(expected.as_str()));
            assert_eq!(call.body["receive_id"], "oc_chat_1");
            assert_eq!(call.body["msg_type"], "text");
        }
        let joined: String = calls
            .iter()
            .map(|call| {
                let content = call.body["content"].as_str().unwrap();
                let content = serde_json::from_str::<Value>(content).unwrap();
                content["text"].as_str().unwrap().to_owned()
            })
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_fails_closed_on_nonzero_code_and_accepts_zero() {
        let server = MockServer::spawn_with_body(
            StatusCode::OK,
            r#"{"code":99991400,"msg":"invalid request"}"#,
        )
        .await;
        let adapter = loopback_adapter(&server);
        let error = adapter
            .send_message("oc_chat_1", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert!(error.to_string().contains("99991400"), "{error}");
        assert_eq!(server.captured().len(), 1);

        let server = MockServer::spawn_with_body(StatusCode::OK, r#"{"code":0,"msg":"ok"}"#).await;
        let adapter = loopback_adapter(&server);
        adapter.send_message("oc_chat_1", "hello").await.unwrap();
        assert_eq!(server.captured().len(), 1);
    }

    #[test]
    fn endpoint_builders_preserve_paths_and_allowlist_id_types() {
        let token = build_tenant_token_url("https://example.org/gateway/").unwrap();
        assert_eq!(
            token.path(),
            "/gateway/open-apis/auth/v3/tenant_access_token/internal"
        );
        let message = build_message_url("https://example.org/gateway/", "open_id").unwrap();
        assert_eq!(message.path(), "/gateway/open-apis/im/v1/messages");
        let pairs: std::collections::HashMap<_, _> = message.query_pairs().into_owned().collect();
        assert_eq!(
            pairs.get("receive_id_type").map(String::as_str),
            Some("open_id")
        );
        assert!(build_message_url("https://example.org", "email").is_err());
    }
}
