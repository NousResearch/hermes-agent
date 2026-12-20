//! Signal messenger adapter backed by the signal-cli REST API.
//!
//! [`SignalAdapter`] parses signal-cli envelopes and sends text through the
//! REST bridge's `POST /v2/send` route:
//!
//! - the bridge base URL is validated with [`SsrfPolicy::validate_url`]
//!   (HTTPS by default; loopback HTTP only with the explicit private-target
//!   test flag), then resolved and address-pinned for every send batch;
//! - the registered account, direct recipients, and group targets are
//!   validated strictly, so malformed numbers, traversal-shaped group ids,
//!   and control characters never reach a request body;
//! - an optional bearer or basic credential is held in [`Zeroizing`] buffers
//!   and never appears in [`Debug`] output or bounded error previews;
//! - long bodies are chunked at 8000 characters, bounded to 32 chunks, and
//!   accepted senders are admitted only through a [`PairingGate`].

use std::fmt;

use async_trait::async_trait;
use base64::Engine as _;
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
    resolve_and_validate, sanitize_url_error, scrub_error_preview, scrub_url_for_debug,
    validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const SIGNAL_PLATFORM: &str = "signal";

/// Maximum UTF-8 characters per outbound Signal text chunk.
pub const SIGNAL_MAX_MESSAGE_CHARS: usize = 8_000;

/// Maximum Signal group identifier length in bytes.
pub const SIGNAL_MAX_GROUP_ID_BYTES: usize = 256;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum accepted sender-identity length, in characters.
const MAX_SENDER_CHARS: usize = 256;

/// Optional authentication for a signal-cli REST bridge.
#[derive(Clone)]
enum SignalAuth {
    /// No authentication header.
    None,
    /// `Authorization: Bearer <token>`.
    Bearer(Zeroizing<String>),
    /// `Authorization: Basic <base64(username:password)>`.
    Basic {
        /// Basic-auth username.
        username: String,
        /// Basic-auth password held in a zeroizing buffer.
        password: Zeroizing<String>,
    },
}

impl SignalAuth {
    /// Validate that the configured credential can form a safe header.
    fn validate(&self) -> HermesResult<()> {
        match self {
            Self::None => Ok(()),
            Self::Bearer(token) => {
                validate_header_secret("signal bearer token", token.as_str())?;
                Ok(())
            }
            Self::Basic { username, password } => {
                validate_basic_username(username)?;
                validate_identity_field(
                    "signal basic-auth password",
                    password.as_str(),
                    MAX_SECRET_CHARS,
                )
            }
        }
    }

    /// Build the sensitive authorization header, when one is configured.
    fn header_value(&self) -> HermesResult<Option<HeaderValue>> {
        match self {
            Self::None => Ok(None),
            Self::Bearer(token) => {
                let value = Zeroizing::new(format!("Bearer {}", token.as_str()));
                let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
                    HermesError::Validation(
                        "signal bearer token is not valid HTTP header text".to_owned(),
                    )
                })?;
                header.set_sensitive(true);
                Ok(Some(header))
            }
            Self::Basic { username, password } => {
                let joined = Zeroizing::new(format!("{username}:{}", password.as_str()));
                let encoded = Zeroizing::new(
                    base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
                );
                let value = Zeroizing::new(format!("Basic {}", encoded.as_str()));
                let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
                    HermesError::Validation(
                        "signal basic-auth credential is not valid HTTP header text".to_owned(),
                    )
                })?;
                header.set_sensitive(true);
                Ok(Some(header))
            }
        }
    }

    /// Replace every configured secret with the standard redaction marker.
    fn scrub(&self, raw: &str) -> String {
        let mut scrubbed = raw.to_owned();
        match self {
            Self::None => {}
            Self::Bearer(token) => {
                if !token.is_empty() {
                    scrubbed = scrubbed.replace(token.as_str(), "[REDACTED]");
                }
            }
            Self::Basic { username, password } => {
                if !password.is_empty() {
                    scrubbed = scrubbed.replace(password.as_str(), "[REDACTED]");
                }
                if !username.is_empty() && !password.is_empty() {
                    let joined = Zeroizing::new(format!("{username}:{}", password.as_str()));
                    let encoded = Zeroizing::new(
                        base64::engine::general_purpose::STANDARD
                            .encode(joined.as_str().as_bytes()),
                    );
                    scrubbed = scrubbed.replace(encoded.as_str(), "[REDACTED]");
                }
            }
        }
        scrubbed
    }
}

impl fmt::Debug for SignalAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self {
            Self::None => "none",
            Self::Bearer(_) => "bearer",
            Self::Basic { .. } => "basic",
        };
        formatter
            .debug_struct("SignalAuth")
            .field("kind", &kind)
            .finish_non_exhaustive()
    }
}

/// Configuration for the Signal REST adapter.
///
/// The account is a validated E.164 number. An optional bearer token or
/// basic-auth pair is stored in [`Zeroizing`] buffers, and [`Debug`] output
/// always redacts credentials and URL userinfo/query data.
#[derive(Clone)]
pub struct SignalConfig {
    /// Validated bridge base URL without a trailing slash.
    api_base: String,
    /// Registered E.164 account number.
    account: String,
    /// Optional bridge authentication.
    auth: SignalAuth,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl SignalConfig {
    /// Construct a configuration without bridge authentication.
    pub fn new(api_base: impl Into<String>, account: impl AsRef<str>) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let account = validate_signal_account(account.as_ref())?.to_owned();
        Ok(Self {
            api_base,
            account,
            auth: SignalAuth::None,
            allow_private,
        })
    }

    /// Construct a configuration with a bearer credential.
    pub fn new_with_bearer_token(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, allow_private)?.with_bearer_token(token)
    }

    /// Construct a configuration with basic-auth credentials.
    pub fn new_with_basic_auth(
        api_base: impl Into<String>,
        account: impl AsRef<str>,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, account, allow_private)?
            .with_basic_auth(username, password)
    }

    /// Attach or replace the bridge bearer token.
    pub fn with_bearer_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        let token = validate_header_secret("signal bearer token", token.as_ref())?;
        self.auth = SignalAuth::Bearer(Zeroizing::new(token.to_owned()));
        Ok(self)
    }

    /// Alias for [`SignalConfig::with_bearer_token`].
    pub fn with_auth_token(self, token: impl AsRef<str>) -> HermesResult<Self> {
        self.with_bearer_token(token)
    }

    /// Attach or replace bridge basic-auth credentials.
    pub fn with_basic_auth(
        mut self,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
    ) -> HermesResult<Self> {
        let username = validate_basic_username_owned(username.as_ref())?;
        validate_identity_field(
            "signal basic-auth password",
            password.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        self.auth = SignalAuth::Basic {
            username,
            password: Zeroizing::new(password.as_ref().to_owned()),
        };
        Ok(self)
    }

    /// Replace the API base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// The adapter re-validates the stored URL before every construction and
    /// send, so turning this back off fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated bridge base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Validated E.164 account number.
    pub fn account(&self) -> &str {
        &self.account
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether any bridge credential is configured.
    pub fn has_auth(&self) -> bool {
        !matches!(self.auth, SignalAuth::None)
    }
}

impl fmt::Debug for SignalConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignalConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("account", &self.account)
            .field("auth", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the signal-cli REST base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "signal API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "signal API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "signal API base URL must not contain a query or fragment".to_owned(),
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
            "signal API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe credential.
fn validate_header_secret<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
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
    Ok(trimmed)
}

/// Validate a basic-auth username.
fn validate_basic_username(raw: &str) -> HermesResult<()> {
    validate_identity_field("signal basic-auth username", raw, MAX_SECRET_CHARS)?;
    let trimmed = raw.trim();
    if trimmed.contains(':') {
        return Err(HermesError::Validation(
            "signal basic-auth username must not contain ':'".to_owned(),
        ));
    }
    if !trimmed.is_ascii() {
        return Err(HermesError::Validation(
            "signal basic-auth username must be ASCII".to_owned(),
        ));
    }
    Ok(())
}

/// Validate and return an owned basic-auth username.
fn validate_basic_username_owned(raw: &str) -> HermesResult<String> {
    validate_basic_username(raw)?;
    Ok(raw.trim().to_owned())
}

/// Validate a strict E.164 account number.
///
/// The value must begin with `+`, contain 7 through 15 digits, and start with
/// a non-zero country-code digit. The returned slice is trimmed.
pub fn validate_signal_account(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "signal account must not be empty".to_owned(),
        ));
    }
    let Some(digits) = trimmed.strip_prefix('+') else {
        return Err(HermesError::Validation(
            "signal account must be an E.164 number beginning with '+'".to_owned(),
        ));
    };
    if !(7..=15).contains(&digits.len()) || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(HermesError::Validation(
            "signal account must contain 7 to 15 digits after '+'".to_owned(),
        ));
    }
    if digits.starts_with('0') {
        return Err(HermesError::Validation(
            "signal account country code must not begin with '0'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate a Signal group identifier.
///
/// Group identifiers may be signal-cli base64 values with an optional
/// `group.` or `group:` prefix. They are bounded in size and restricted to
/// ASCII base64 characters, `-`, and `_`; whitespace, control characters,
/// dots, and traversal sequences are rejected.
pub fn validate_signal_group_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    let group = trimmed
        .strip_prefix("group.")
        .or_else(|| trimmed.strip_prefix("group:"))
        .unwrap_or(trimmed);
    if group.is_empty() {
        return Err(HermesError::Validation(
            "signal group id must not be empty".to_owned(),
        ));
    }
    if group.len() > SIGNAL_MAX_GROUP_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "signal group id must be at most {SIGNAL_MAX_GROUP_ID_BYTES} bytes"
        )));
    }
    if !group.bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=' | b'-' | b'_')
    }) {
        return Err(HermesError::Validation(
            "signal group id must contain only ASCII base64 characters, '-', '_'".to_owned(),
        ));
    }
    Ok(group)
}

/// Validate a Signal service identifier (UUID or explicit service-id form).
pub fn validate_signal_service_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().count() > MAX_SENDER_CHARS {
        return Err(HermesError::Validation(
            "signal service id must be non-empty and bounded".to_owned(),
        ));
    }
    if trimmed
        .strip_prefix("PNI:")
        .or_else(|| trimmed.strip_prefix("u:"))
        .is_some_and(|value| {
            !value.is_empty()
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        })
    {
        return Ok(trimmed);
    }
    let uuid_like = trimmed.len() == 36
        && trimmed
            .bytes()
            .enumerate()
            .all(|(index, byte)| match index {
                8 | 13 | 18 | 23 => byte == b'-',
                _ => byte.is_ascii_hexdigit(),
            });
    if uuid_like {
        Ok(trimmed)
    } else {
        Err(HermesError::Validation(
            "signal service id must be a UUID, PNI:<id>, or u:<id>".to_owned(),
        ))
    }
}

/// Normalize a direct E.164 recipient or a `group.<id>` target.
///
/// Direct recipients are returned exactly as trimmed E.164 values. Group
/// targets must use a `group.<id>` or `group:<id>` prefix and are normalized
/// to `group.<id>`.
pub fn validate_signal_recipient(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.starts_with("group.") || trimmed.starts_with("group:") {
        let group = validate_signal_group_id(trimmed)?;
        return Ok(format!("group.{group}"));
    }
    Ok(validate_signal_account(trimmed)?.to_owned())
}

/// Validate and normalize an inbound channel id for outbound routing.
///
/// A `group:<id>` or `group.<id>` channel becomes `group.<id>`; a direct
/// channel must be an E.164 number.
pub fn validate_signal_channel_id(raw: &str) -> HermesResult<String> {
    validate_signal_recipient(raw)
}

/// Signal REST adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct SignalAdapter {
    /// Validated configuration.
    config: SignalConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl SignalAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: SignalConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        let account = config.account.clone();
        validate_signal_account(&account)?.clone_into(&mut config.account);
        config.auth.validate()?;
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &SignalConfig {
        &self.config
    }

    /// Parse signal-cli REST envelopes into inbound text messages.
    ///
    /// The payload may be one envelope object, an array of envelopes, or an
    /// object with an `envelopes` array. Sync messages, self echoes, malformed
    /// senders or groups, empty bodies, and envelopes without a data message
    /// are skipped. Attachment-only envelopes are skipped rather than fetching
    /// sender-chosen content.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        if let Some(items) = payload.as_array() {
            for item in items {
                self.parse_one_event(item, &mut messages);
            }
        } else if let Some(items) = payload.get("envelopes").and_then(Value::as_array) {
            for item in items {
                self.parse_one_event(item, &mut messages);
            }
        } else {
            self.parse_one_event(payload, &mut messages);
        }
        Ok(messages)
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`SignalAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one envelope into zero or one inbound message.
    fn parse_one_event(&self, candidate: &Value, messages: &mut Vec<InboundMessage>) {
        let envelope = candidate
            .get("envelope")
            .filter(|value| value.is_object())
            .unwrap_or(candidate);
        // Sync traffic can contain our own outbound echo; never feed it back
        // into the inbound path.
        if envelope.get("syncMessage").is_some() {
            return;
        }
        let sender = envelope
            .get("sourceNumber")
            .and_then(Value::as_str)
            .and_then(|raw| validate_signal_account(raw).ok())
            .or_else(|| {
                envelope
                    .get("source")
                    .and_then(Value::as_str)
                    .and_then(|raw| validate_signal_account(raw).ok())
            })
            .or_else(|| {
                envelope
                    .get("sourceUuid")
                    .and_then(Value::as_str)
                    .and_then(|raw| validate_signal_service_id(raw).ok())
            })
            .or_else(|| {
                envelope
                    .get("source")
                    .and_then(Value::as_str)
                    .and_then(|raw| validate_signal_service_id(raw).ok())
            });
        let Some(sender) = sender else {
            return;
        };
        if sender == self.config.account.as_str() {
            return;
        }
        let data_message = envelope
            .get("dataMessage")
            .or_else(|| envelope.pointer("/editMessage/dataMessage"));
        let Some(data_message) = data_message else {
            return;
        };
        let Some(text) = data_message.get("message").and_then(Value::as_str) else {
            return;
        };
        if text.trim().is_empty() {
            return;
        }
        let channel_id = if let Some(group_info) = data_message.get("groupInfo") {
            let Some(group_id) = group_info.get("groupId").and_then(Value::as_str) else {
                return;
            };
            let Ok(group_id) = validate_signal_group_id(group_id) else {
                return;
            };
            format!("group:{group_id}")
        } else {
            sender.to_owned()
        };
        let timestamp = signal_timestamp(
            envelope
                .get("timestamp")
                .or_else(|| data_message.get("timestamp")),
        );
        messages.push(InboundMessage {
            platform: SIGNAL_PLATFORM.to_owned(),
            channel_id,
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp,
        });
    }

    /// Authorize an inbound Signal message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(SIGNAL_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{SIGNAL_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(SIGNAL_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(SIGNAL_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(SIGNAL_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(SIGNAL_PLATFORM, sender_id, code)
    }

    /// Send text to an E.164 recipient or group target.
    ///
    /// Long bodies are split at [`SIGNAL_MAX_MESSAGE_CHARS`] characters (at
    /// most 32 chunks). The destination is resolved, SSRF-validated, and
    /// address-pinned once for the entire batch.
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        let target = validate_signal_recipient(target)?;
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        self.config.auth.validate()?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "signal outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, SIGNAL_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "signal outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_send_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = self.config.auth.header_value()?;
        for chunk in &chunks {
            let payload = serde_json::json!({
                "message": chunk.as_str(),
                "number": self.config.account.as_str(),
                "recipients": [target.as_str()],
            });
            let mut request = client.post(url.as_str()).json(&payload);
            if let Some(header) = authorization.as_ref() {
                request = request.header(AUTHORIZATION, header.clone());
            }
            let response = request
                .send()
                .await
                .map_err(|error| signal_transport_error(error, &self.config.auth))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_signal_error(&body, &self.config.auth);
                return Err(HermesError::Provider(format!(
                    "signal send returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`SignalAdapter::send_message`].
    pub async fn send_text(&self, target: &str, text: &str) -> HermesResult<()> {
        self.send_message(target, text).await
    }

    /// Send text to a bare Signal group identifier.
    pub async fn send_group_message(&self, group_id: &str, text: &str) -> HermesResult<()> {
        let group_id = validate_signal_group_id(group_id)?;
        let target = format!("group.{group_id}");
        self.send_message(&target, text).await
    }
}

impl fmt::Debug for SignalAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignalAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for SignalAdapter {
    fn platform(&self) -> &str {
        SIGNAL_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, SIGNAL_PLATFORM)?;
        validate_signal_channel_id(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Build the `/v2/send` endpoint below a validated bridge base URL.
fn build_send_url(api_base: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "signal API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "signal API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["v2", "send"]);
    drop(segments);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn signal_transport_error(error: reqwest::Error, auth: &SignalAuth) -> HermesError {
    let raw = error.without_url().to_string();
    let detail = auth.scrub(&raw);
    let detail = scrub_error_preview(&detail, "");
    HermesError::Provider(format!("signal send transport failure: {detail}"))
}

/// Scrub every configured credential, generic secret shape, and length cap
/// from an upstream response preview.
fn scrub_signal_error(raw: &str, auth: &SignalAuth) -> String {
    let stripped = auth.scrub(raw);
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// Parse a signal-cli timestamp expressed in milliseconds.
fn signal_timestamp(raw: Option<&Value>) -> OffsetDateTime {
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
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode, Uri};
    use axum::routing::post;
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;
    use crate::testutil::MockServer;

    /// Build a synthetic credential without embedding a literal that resembles
    /// a production key.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> SignalAdapter {
        let config = SignalConfig::new("https://signal.example.org", "+15551234567").unwrap();
        SignalAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter with a bearer credential.
    fn loopback_adapter(server: &MockServer) -> SignalAdapter {
        let config = SignalConfig::new_with_bearer_token(
            format!("http://127.0.0.1:{}", server.address.port()),
            "+15551234567",
            test_secret("bearer"),
            true,
        )
        .unwrap();
        SignalAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Spawn a loopback server with a fixed response body.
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

    /// One captured request from the local mock.
    #[derive(Debug, Clone)]
    struct CapturedPost {
        #[allow(dead_code)]
        authorization: Option<String>,
        #[allow(dead_code)]
        body: Value,
    }

    /// Spawn a mock that records POST bodies and answers with `status`.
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
            post(move |headers: HeaderMap, bytes: Bytes| {
                let log = captured_for_handler.clone();
                async move {
                    log.lock()
                        .expect("mock log is available")
                        .push(CapturedPost {
                            authorization: headers
                                .get("authorization")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            body: serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                        });
                    (status, "{}")
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (address, captured)
    }

    #[test]
    fn account_group_and_recipient_validation_fail_closed() {
        assert_eq!(
            validate_signal_account(" +15551234567 ").unwrap(),
            "+15551234567"
        );
        for bad in [
            "",
            " + ",
            "15551234567",
            "+0123456",
            "+123456",
            "+1234567890123456",
            "+1555 1234567",
            "+1555\n1234567",
            "+1555abc4567",
        ] {
            assert!(
                validate_signal_account(bad).is_err(),
                "account accepted: {bad:?}"
            );
        }

        assert_eq!(
            validate_signal_group_id("group.AAAA+/==").unwrap(),
            "AAAA+/=="
        );
        let oversized_group = "A".repeat(SIGNAL_MAX_GROUP_ID_BYTES + 1);
        for bad in [
            "",
            "group.",
            "group:..",
            "group.AAAA/../x",
            "group.AAAA BBB",
            "group.AAAA\nBBBB",
            "group.é",
            oversized_group.as_str(),
        ] {
            assert!(
                validate_signal_group_id(bad).is_err(),
                "group id accepted: {bad:?}"
            );
        }

        assert_eq!(
            validate_signal_recipient("+15551234567").unwrap(),
            "+15551234567"
        );
        assert_eq!(
            validate_signal_recipient("group:AAAA+/==").unwrap(),
            "group.AAAA+/=="
        );
        assert_eq!(
            validate_signal_channel_id("group.AAAA").unwrap(),
            "group.AAAA"
        );
        assert!(validate_signal_recipient("group./../x").is_err());
        assert!(validate_signal_service_id("PNI:1234-abcd").is_ok());
        assert!(validate_signal_service_id("123e4567-e89b-12d3-a456-426614174000").is_ok());
        assert!(validate_signal_service_id("not a service id").is_err());
    }

    #[test]
    fn config_refuses_private_targets_and_control_characters() {
        let userinfo_url = format!(
            "https://{}",
            ["user:secret", "signal.example.org"].join("@")
        );
        for bad in [
            "",
            "   ",
            "http://signal.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://signal.example.org",
            userinfo_url.as_str(),
            "https://signal.example.org?token=1",
            "https://signal.example.org#fragment",
        ] {
            assert!(
                SignalConfig::new(bad, "+15551234567").is_err(),
                "URL accepted: {bad}"
            );
        }
        let error = SignalConfig::new("https://signal.example.org/\u{1}path", "+15551234567")
            .unwrap_err()
            .to_string();
        assert!(error.contains("control characters"), "{error}");
        assert!(!error.contains("signal.example.org"), "{error}");

        let config =
            SignalConfig::new_with_private_access("http://127.0.0.1:8080/", "+15551234567", true)
                .unwrap();
        assert_eq!(config.api_base(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        let adapter = SignalAdapter::new(config.clone(), test_secret("pairing")).unwrap();
        assert!(
            SignalAdapter::new(
                adapter.config().clone().with_private_access(false),
                test_secret("pairing")
            )
            .is_err()
        );
    }

    #[test]
    fn credentials_are_validated_and_redacted_in_debug() {
        let bearer = test_secret("bearer");
        let password = test_secret("password");
        let config = SignalConfig::new("https://signal.example.org", "+15551234567")
            .unwrap()
            .with_basic_auth("bridge-user", &password)
            .unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        let config = config.with_bearer_token(&bearer).unwrap();
        assert!(config.has_auth());
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        let adapter = SignalAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");

        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")
                .unwrap()
                .with_bearer_token("bad\r\ntoken")
                .is_err()
        );
        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")
                .unwrap()
                .with_bearer_token("tok-é")
                .is_err()
        );
        assert!(
            SignalConfig::new("https://signal.example.org", "+15551234567")
                .unwrap()
                .with_basic_auth("bad:user", &password)
                .is_err()
        );
    }

    #[test]
    fn inbound_parser_handles_direct_group_sync_and_malformed_envelopes() {
        let adapter = default_adapter();
        let direct = serde_json::json!({
            "envelope": {
                "sourceNumber": "+15557654321",
                "sourceUuid": "123e4567-e89b-12d3-a456-426614174000",
                "timestamp": 1_700_000_000_123_i64,
                "dataMessage": {
                    "message": "hello",
                    "timestamp": 1_700_000_000_123_i64
                }
            }
        });
        let group = serde_json::json!({
            "sourceNumber": "+15557654321",
            "timestamp": 1_700_000_001_000_i64,
            "dataMessage": {
                "message": "group hello",
                "groupInfo": { "groupId": "AAAA+/==", "groupName": "Example" }
            }
        });
        let sync = serde_json::json!({
            "sourceNumber": "+15557654321",
            "syncMessage": { "sentMessage": { "message": "echo" } }
        });
        let attachment_only = serde_json::json!({
            "sourceNumber": "+15557654321",
            "dataMessage": { "attachments": [{ "id": "AAAA" }] }
        });
        let malformed_group = serde_json::json!({
            "sourceNumber": "+15557654321",
            "dataMessage": {
                "message": "bad group",
                "groupInfo": { "groupId": "../bad" }
            }
        });
        let messages = adapter
            .parse_inbound_events(&serde_json::json!([
                direct,
                group,
                sync,
                attachment_only,
                malformed_group
            ]))
            .unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].platform, SIGNAL_PLATFORM);
        assert_eq!(messages[0].sender_id, "+15557654321");
        assert_eq!(messages[0].channel_id, "+15557654321");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
        assert_eq!(messages[1].channel_id, "group:AAAA+/==");
        assert_eq!(messages[1].text, "group hello");

        assert!(
            adapter
                .parse_webhook_messages(
                    &serde_json::json!({ "envelope": { "source": "+15557654321" } })
                )
                .unwrap()
                .is_empty()
        );
        assert!(
            adapter
                .parse_inbound_messages(&serde_json::json!({ "envelopes": [] }))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(SIGNAL_PLATFORM, "group:AAAA", "+15557654321", "hello");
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
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let (address, captured) = spawn_capture_mock(StatusCode::OK).await;
        let config = SignalConfig::new_with_bearer_token(
            format!("http://127.0.0.1:{}", address.port()),
            "+15551234567",
            test_secret("bearer"),
            true,
        )
        .unwrap();
        let adapter = SignalAdapter::new(config, test_secret("pairing")).unwrap();

        for target in ["", "  ", "15551234567", "group..", "group/x"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut text_and_media =
            OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", "summary text");
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", "");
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
    async fn send_posts_chunked_payloads_with_bearer_auth() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new(SIGNAL_PLATFORM, "+15557654321", &text))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected_authorization = format!("Bearer {}", test_secret("bearer"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/v2/send");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert_eq!(call.body["number"], "+15551234567");
            assert_eq!(call.body["recipients"][0], "+15557654321");
        }
        assert_eq!(
            calls[0].body["message"].as_str().unwrap().chars().count(),
            SIGNAL_MAX_MESSAGE_CHARS
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["message"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_posts_group_targets_and_basic_auth() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let password = test_secret("password");
        let config = SignalConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "+15551234567",
            true,
        )
        .unwrap()
        .with_basic_auth("bridge-user", &password)
        .unwrap();
        let adapter = SignalAdapter::new(config, test_secret("pairing")).unwrap();

        adapter
            .send_message("group:AAAA+/==", "group body")
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].body["recipients"][0], "group.AAAA+/==");
        let authorization = calls[0].authorization.as_deref().unwrap();
        assert!(authorization.starts_with("Basic "), "{authorization}");
        assert!(!authorization.contains(&password), "{authorization}");
    }

    #[tokio::test]
    async fn send_surfaces_bounded_redacted_error_bodies() {
        let password = test_secret("password");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {password} and password={password} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::BAD_GATEWAY, body).await;
        let config = SignalConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            "+15551234567",
            true,
        )
        .unwrap()
        .with_basic_auth("bridge-user", &password)
        .unwrap();
        let adapter = SignalAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_message("+15557654321", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("502"), "{rendered}");
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn error_scrubbing_redacts_all_configured_credentials() {
        let bearer = test_secret("bearer");
        let password = test_secret("password");
        let auth = SignalAuth::Basic {
            username: "bridge-user".to_owned(),
            password: Zeroizing::new(password.clone()),
        };
        let raw = format!("failure for {password} {}", "x".repeat(2_000));
        let preview = scrub_signal_error(&raw, &auth);
        assert!(!preview.contains(&password), "{preview}");
        assert!(!preview.contains(&bearer), "{preview}");
        assert!(preview.chars().count() <= crate::MAX_ERROR_BODY_CHARS);
        let auth = SignalAuth::Bearer(Zeroizing::new(bearer.clone()));
        let raw = format!("failure for {bearer} {}", "x".repeat(2_000));
        let preview = scrub_signal_error(&raw, &auth);
        assert!(!preview.contains(&bearer), "{preview}");
        assert!(preview.contains("[REDACTED]"), "{preview}");
    }

    #[test]
    fn send_url_preserves_base_path() {
        let url = build_send_url("https://example.org/bridge/").unwrap();
        assert_eq!(url.path(), "/bridge/v2/send");
        assert_eq!(url.scheme(), "https");
    }
}
