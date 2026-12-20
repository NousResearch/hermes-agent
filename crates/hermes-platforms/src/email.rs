//! HTTP email gateway and webhook-ingress adapter.
//!
//! [`EmailAdapter`] receives JSON webhook payloads and delivers plain-text
//! mail through an HTTP gateway:
//!
//! - the API base defaults to an HTTPS placeholder, is validated with
//!   [`SsrfPolicy::validate_url`], and is resolved and address-pinned before
//!   each batch; loopback HTTP requires the explicit private-target test flag;
//! - the bearer/API key and webhook secret are held in [`Zeroizing`] buffers,
//!   never appear in [`Debug`] output, and are scrubbed from bounded provider
//!   error previews;
//! - addresses accept one bare RFC 5322 addr-spec or one `display <addr>`
//!   mailbox, while rejecting controls, Unicode bidi/format characters,
//!   multiple angle addresses, address lists, header folding, and malformed
//!   local/domain parts;
//! - `subject`, `message_id`, and `in_reply_to` values pass the same
//!   CRLF/control/bidi header checks before they can reach a request body;
//! - webhook secrets are compared with [`Redactor::constant_time_eq`], inbound
//!   senders pass through a [`PairingGate`], and attachment-bearing events are
//!   skipped rather than fetched;
//! - long bodies are split at 50,000 characters (at most 32 chunks) and POST
//!   as JSON with optional subject and threading headers.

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
pub const EMAIL_PLATFORM: &str = "email";

/// Default HTTPS email-gateway origin.
pub const DEFAULT_EMAIL_API_BASE: &str = "https://email-gateway.example.invalid";

/// Maximum UTF-8 characters in one email body chunk.
pub const EMAIL_MAX_MESSAGE_CHARS: usize = 50_000;

/// Maximum accepted email address length, in bytes.
pub const EMAIL_MAX_ADDRESS_BYTES: usize = 254;

/// Maximum accepted subject length, in characters.
pub const EMAIL_MAX_SUBJECT_CHARS: usize = 512;

/// Maximum accepted threading-header length, in characters.
pub const EMAIL_MAX_MESSAGE_ID_CHARS: usize = 998;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential or webhook-secret length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Local-part limit from RFC 5321.
const MAX_LOCAL_PART_BYTES: usize = 64;

/// Domain-name limit from RFC 5321.
const MAX_DOMAIN_BYTES: usize = 253;

/// Maximum label length from RFC 1035.
const MAX_DOMAIN_LABEL_BYTES: usize = 63;

/// Configuration for the HTTP email adapter.
///
/// The API key and webhook secret are held in [`Zeroizing`] buffers and omitted
/// from [`Debug`] output. The API base is validated with
/// [`SsrfPolicy::validate_url`]; loopback HTTP requires the explicit
/// private-target test flag.
#[derive(Clone)]
pub struct EmailConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Validated bare sender address.
    from_address: String,
    /// Bearer/API key sent to the HTTP gateway.
    api_key: Zeroizing<String>,
    /// Shared secret presented by inbound webhooks.
    webhook_secret: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl EmailConfig {
    /// Construct a configuration with the default HTTPS gateway origin.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid sender,
    /// API key, or webhook secret.
    pub fn new(
        from_address: impl AsRef<str>,
        api_key: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_EMAIL_API_BASE,
            from_address,
            api_key,
            webhook_secret,
            false,
        )
    }

    /// Construct a configuration with an explicit API base and private-target
    /// policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid API base,
    /// sender, API key, or webhook secret.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        from_address: impl AsRef<str>,
        api_key: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let from_address = validate_email_address(from_address.as_ref())?.to_owned();
        let api_key = Zeroizing::new(validate_header_secret("email API key", api_key.as_ref())?);
        let webhook_secret = Zeroizing::new(validate_header_secret(
            "email webhook secret",
            webhook_secret.as_ref(),
        )?);
        Ok(Self {
            api_base,
            from_address,
            api_key,
            webhook_secret,
            allow_private,
        })
    }

    /// Replace the API base URL, preserving the current private-target policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid URL.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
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

    /// Validated API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Validated bare sender address.
    pub fn from_address(&self) -> &str {
        &self.from_address
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether both credentials are populated.
    pub fn has_credentials(&self) -> bool {
        !self.api_key.is_empty() && !self.webhook_secret.is_empty()
    }
}

impl fmt::Debug for EmailConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmailConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("from_address", &self.from_address)
            .field("api_key", &"[REDACTED]")
            .field("webhook_secret", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// One validated inbound webhook email.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailInbound {
    /// Lowercased bare sender address.
    pub from: String,
    /// Optional validated recipient address.
    pub to: Option<String>,
    /// Optional validated subject header.
    pub subject: Option<String>,
    /// Plain-text body.
    pub text: String,
    /// Optional validated message-id header.
    pub message_id: Option<String>,
    /// Optional validated reply-threading header.
    pub in_reply_to: Option<String>,
}

/// Normalize and SSRF-validate the HTTP gateway base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "email API base URL must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "email API base URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "email API base URL must not contain a query or fragment".to_owned(),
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
            "email API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a bounded, printable-ASCII header secret.
fn validate_header_secret(kind: &str, raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.chars().count() > MAX_SECRET_CHARS {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {MAX_SECRET_CHARS} characters"
        )));
    }
    if !trimmed.is_ascii() || trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only printable ASCII characters"
        )));
    }
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    if HeaderValue::from_str(header.as_str()).is_err() {
        return Err(HermesError::Validation(format!(
            "{kind} cannot form a valid authorization header"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Reject controls and Unicode format/bidirectional characters.
fn contains_forbidden_header_character(value: &str) -> bool {
    value.chars().any(|character| {
        character.is_control()
            || matches!(
                character,
                '\u{00AD}'
                    | '\u{061C}'
                    | '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'..='\u{2064}'
                    | '\u{2066}'..='\u{206F}'
                    | '\u{FEFF}'
                    | '\u{FFF9}'..='\u{FFFB}'
                    | '\u{E0001}'
                    | '\u{E0020}'..='\u{E007F}'
            )
    })
}

/// Validate a bounded, single-line header value.
fn validate_header_value<'a>(kind: &str, raw: &'a str, max_chars: usize) -> HermesResult<&'a str> {
    if contains_forbidden_header_character(raw) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain controls, line breaks, or bidi/format characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.chars().count() > max_chars {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {max_chars} characters"
        )));
    }
    Ok(trimmed)
}

/// Validate a bare RFC 5322 addr-spec.
///
/// # Errors
/// Returns a static validation error for non-ASCII, overlong, quoted, grouped,
/// list-shaped, multi-angle, or malformed local-part/domain input.
pub fn validate_email_address(raw: &str) -> HermesResult<&str> {
    if contains_forbidden_header_character(raw) {
        return Err(HermesError::Validation(
            "email address must not contain controls or bidi/format characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    validate_addr_spec(trimmed)
}

/// Validate one bare addr-spec.
fn validate_addr_spec(raw: &str) -> HermesResult<&str> {
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "email address must not be empty".to_owned(),
        ));
    }
    if raw.len() > EMAIL_MAX_ADDRESS_BYTES {
        return Err(HermesError::Validation(format!(
            "email address must be at most {EMAIL_MAX_ADDRESS_BYTES} bytes"
        )));
    }
    if !raw.is_ascii() || contains_forbidden_header_character(raw) {
        return Err(HermesError::Validation(
            "email address must be ASCII without controls or bidi/format characters".to_owned(),
        ));
    }
    if raw
        .chars()
        .any(|character| matches!(character, '<' | '>' | ',' | ';' | ':' | '"'))
        || raw.chars().any(char::is_whitespace)
    {
        return Err(HermesError::Validation(
            "email address must be one bare addr-spec without separators".to_owned(),
        ));
    }
    let Some((local, domain)) = raw.split_once('@') else {
        return Err(HermesError::Validation(
            "email address must contain exactly one '@'".to_owned(),
        ));
    };
    if local.is_empty() || domain.is_empty() || domain.contains('@') {
        return Err(HermesError::Validation(
            "email address must contain exactly one non-empty local part and domain".to_owned(),
        ));
    }
    if local.len() > MAX_LOCAL_PART_BYTES
        || local.starts_with('.')
        || local.ends_with('.')
        || local.contains("..")
    {
        return Err(HermesError::Validation(
            "email local part is malformed or overlong".to_owned(),
        ));
    }
    if !local.chars().all(|character| {
        character.is_ascii_alphanumeric() || "!#$%&'*+-/=?^_`{|}~.".contains(character)
    }) {
        return Err(HermesError::Validation(
            "email local part contains an unsupported character".to_owned(),
        ));
    }
    if domain.len() > MAX_DOMAIN_BYTES || domain.starts_with('.') || domain.ends_with('.') {
        return Err(HermesError::Validation(
            "email domain is malformed or overlong".to_owned(),
        ));
    }
    if domain.split('.').count() < 2 {
        return Err(HermesError::Validation(
            "email domain must contain at least two labels".to_owned(),
        ));
    }
    for label in domain.split('.') {
        if label.is_empty()
            || label.len() > MAX_DOMAIN_LABEL_BYTES
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        {
            return Err(HermesError::Validation(
                "email domain contains a malformed label".to_owned(),
            ));
        }
    }
    Ok(raw)
}

/// Parse exactly one mailbox, optionally with a display name.
fn parse_mailbox(raw: &str) -> HermesResult<&str> {
    if contains_forbidden_header_character(raw) {
        return Err(HermesError::Validation(
            "email mailbox contains controls or bidi/format characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "email mailbox must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > EMAIL_MAX_ADDRESS_BYTES.saturating_mul(4) {
        return Err(HermesError::Validation(
            "email mailbox is overlong".to_owned(),
        ));
    }
    let open_count = trimmed.bytes().filter(|byte| *byte == b'<').count();
    let close_count = trimmed.bytes().filter(|byte| *byte == b'>').count();
    if open_count == 0 && close_count == 0 {
        return validate_addr_spec(trimmed);
    }
    if open_count != 1 || close_count != 1 {
        return Err(HermesError::Validation(
            "email mailbox must contain exactly one angle address".to_owned(),
        ));
    }
    let Some(open) = trimmed.find('<') else {
        return Err(HermesError::Validation(
            "email mailbox has no opening angle bracket".to_owned(),
        ));
    };
    let Some(close) = trimmed.rfind('>') else {
        return Err(HermesError::Validation(
            "email mailbox has no closing angle bracket".to_owned(),
        ));
    };
    if close != trimmed.len().saturating_sub(1) || open >= close {
        return Err(HermesError::Validation(
            "email mailbox must end with one angle address".to_owned(),
        ));
    }
    let display = trimmed[..open].trim();
    let address = &trimmed[open + 1..close];
    if display.is_empty()
        || display
            .chars()
            .any(|character| matches!(character, '<' | '>' | '@' | ',' | ';' | ':'))
        || contains_forbidden_header_character(display)
    {
        return Err(HermesError::Validation(
            "email display name must be non-empty and free of address separators".to_owned(),
        ));
    }
    validate_addr_spec(address)
}

/// Validate an RFC 5322 message-id or reply header.
fn validate_message_id_header<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    let trimmed = validate_header_value(kind, raw, EMAIL_MAX_MESSAGE_ID_CHARS)?;
    let open_count = trimmed.bytes().filter(|byte| *byte == b'<').count();
    let close_count = trimmed.bytes().filter(|byte| *byte == b'>').count();
    if open_count == 0 && close_count == 0 {
        if trimmed.chars().any(char::is_whitespace) {
            return Err(HermesError::Validation(format!(
                "{kind} must not contain whitespace"
            )));
        }
        return Ok(trimmed);
    }
    if open_count != 1 || close_count != 1 {
        return Err(HermesError::Validation(format!(
            "{kind} must contain at most one angle message id"
        )));
    }
    let Some(open) = trimmed.find('<') else {
        return Err(HermesError::Validation(format!(
            "{kind} has no opening angle bracket"
        )));
    };
    let Some(close) = trimmed.rfind('>') else {
        return Err(HermesError::Validation(format!(
            "{kind} has no closing angle bracket"
        )));
    };
    if open != 0 || close != trimmed.len().saturating_sub(1) || open >= close {
        return Err(HermesError::Validation(format!(
            "{kind} must be exactly one bracketed message id"
        )));
    }
    let inner = &trimmed[open + 1..close];
    if inner.is_empty() || inner.chars().any(char::is_whitespace) || inner.matches('@').count() != 1
    {
        return Err(HermesError::Validation(format!(
            "{kind} bracketed value is malformed"
        )));
    }
    Ok(trimmed)
}

/// HTTP email gateway adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct EmailAdapter {
    /// Validated configuration.
    config: EmailConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl EmailAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    ///
    /// # Errors
    /// Returns a validation or security refusal when a stored field no longer
    /// passes validation or the pairing secret is unusable.
    pub fn new(mut config: EmailConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        let normalized_from = validate_email_address(&config.from_address)?.to_owned();
        config.from_address = normalized_from;
        config.api_key = Zeroizing::new(validate_header_secret(
            "email API key",
            config.api_key.as_str(),
        )?);
        config.webhook_secret = Zeroizing::new(validate_header_secret(
            "email webhook secret",
            config.webhook_secret.as_str(),
        )?);
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &EmailConfig {
        &self.config
    }

    /// Compare a presented webhook secret in constant time.
    pub fn verify_webhook_secret(&self, provided: &str) -> bool {
        let expected = self.config.webhook_secret.as_str().as_bytes();
        let provided = provided.trim().as_bytes();
        !expected.is_empty() && Redactor::constant_time_eq(expected, provided)
    }

    /// Alias for [`EmailAdapter::verify_webhook_secret`].
    pub fn verify_webhook_token(&self, provided: &str) -> bool {
        self.verify_webhook_secret(provided)
    }

    /// Parse an inbound JSON webhook payload.
    ///
    /// The payload may be one object, an array of objects, or an object with a
    /// `messages` array. Attachment-bearing entries, malformed addresses, and
    /// empty bodies are skipped. Header values are validated before use.
    ///
    /// # Errors
    /// Returns a validation error only when a declared `messages` member is not
    /// an array.
    pub fn parse_webhook_payload(&self, payload: &Value) -> HermesResult<Vec<EmailInbound>> {
        let mut parsed = Vec::new();
        if let Some(items) = payload.get("messages") {
            let Some(items) = items.as_array() else {
                return Err(HermesError::Validation(
                    "email webhook 'messages' member must be an array".to_owned(),
                ));
            };
            for item in items {
                self.parse_one_payload(item, &mut parsed);
            }
        } else if let Some(items) = payload.as_array() {
            for item in items {
                self.parse_one_payload(item, &mut parsed);
            }
        } else {
            self.parse_one_payload(payload, &mut parsed);
        }
        Ok(parsed)
    }

    /// Alias for [`EmailAdapter::parse_inbound_messages`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_messages(payload)
    }

    /// Alias for [`EmailAdapter::parse_inbound_messages`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_messages(payload)
    }

    /// Parse an inbound JSON payload into generic inbound messages.
    ///
    /// `channel_id` and `sender_id` are both the lowercased sender address.
    ///
    /// # Errors
    /// Returns the same validation errors as
    /// [`EmailAdapter::parse_webhook_payload`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        Ok(self
            .parse_webhook_payload(payload)?
            .into_iter()
            .map(|email| InboundMessage {
                platform: EMAIL_PLATFORM.to_owned(),
                channel_id: email.from.clone(),
                sender_id: email.from,
                text: email.text,
                timestamp: OffsetDateTime::now_utc(),
            })
            .collect())
    }

    /// Authorize an inbound email through the pairing gate.
    ///
    /// # Errors
    /// Returns a validation refusal for a foreign platform label or a security
    /// refusal when the sender has not completed pairing.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(EMAIL_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{EMAIL_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(EMAIL_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(EMAIL_PLATFORM, sender_id)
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
        self.auth.pair(EMAIL_PLATFORM, sender_id, code)
    }

    /// Send plain text to one validated recipient.
    ///
    /// Long bodies are split at [`EMAIL_MAX_MESSAGE_CHARS`] characters (at most
    /// 32 chunks). Every chunk carries the optional subject and `in_reply_to`
    /// threading value. The destination is resolved, SSRF-validated, and
    /// address-pinned once for the batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed recipients or headers and
    /// oversized text, a security refusal for an unvetted destination, and
    /// provider errors for transport failures or non-2xx responses.
    pub async fn send_email(
        &self,
        to: &str,
        text: &str,
        subject: Option<&str>,
        in_reply_to: Option<&str>,
    ) -> HermesResult<()> {
        let target = validate_email_address(to)?.to_owned();
        let subject = subject
            .map(|value| validate_header_value("email subject", value, EMAIL_MAX_SUBJECT_CHARS))
            .transpose()?;
        let in_reply_to = in_reply_to
            .map(|value| validate_message_id_header("email in_reply_to", value))
            .transpose()?;
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        validate_email_address(&self.config.from_address)?;
        validate_header_secret("email API key", self.config.api_key.as_str())?;
        validate_header_secret("email webhook secret", self.config.webhook_secret.as_str())?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "email outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, EMAIL_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "email outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_send_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = bearer_authorization(self.config.api_key.as_str())?;
        for chunk in &chunks {
            let mut payload = serde_json::Map::new();
            payload.insert(
                "from".to_owned(),
                Value::String(self.config.from_address.clone()),
            );
            payload.insert("to".to_owned(), Value::String(target.clone()));
            payload.insert("text".to_owned(), Value::String(chunk.clone()));
            if let Some(subject) = subject {
                payload.insert("subject".to_owned(), Value::String(subject.to_owned()));
            }
            if let Some(in_reply_to) = in_reply_to {
                payload.insert(
                    "in_reply_to".to_owned(),
                    Value::String(in_reply_to.to_owned()),
                );
            }
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, authorization.clone())
                .json(&Value::Object(payload))
                .send()
                .await
                .map_err(|error| transport_error(error, &self.config))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_email_error(&body, &self.config);
                return Err(HermesError::Provider(format!(
                    "email gateway send returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`EmailAdapter::send_email`] without optional headers.
    ///
    /// # Errors
    /// Returns the same errors as the aliased method.
    pub async fn send_message(&self, to: &str, text: &str) -> HermesResult<()> {
        self.send_email(to, text, None, None).await
    }

    /// Parse one webhook object into zero or one validated entry.
    fn parse_one_payload(&self, payload: &Value, parsed: &mut Vec<EmailInbound>) {
        if !payload.is_object() || has_attachments(payload) {
            return;
        }
        let Some(from_raw) = payload.get("from").and_then(Value::as_str) else {
            return;
        };
        let Ok(from) = parse_mailbox(from_raw) else {
            return;
        };
        let from = from.to_ascii_lowercase();
        if from.eq_ignore_ascii_case(self.config.from_address.as_str()) {
            return;
        }
        let Some(text) = payload.get("text").and_then(Value::as_str) else {
            return;
        };
        if text.trim().is_empty() {
            return;
        }
        let to = payload
            .get("to")
            .and_then(Value::as_str)
            .and_then(|raw| parse_mailbox(raw).ok())
            .map(str::to_ascii_lowercase);
        let subject = payload
            .get("subject")
            .and_then(Value::as_str)
            .filter(|raw| !raw.trim().is_empty())
            .and_then(|raw| {
                validate_header_value("email subject", raw, EMAIL_MAX_SUBJECT_CHARS)
                    .ok()
                    .map(str::to_owned)
            });
        let message_id = payload
            .get("message_id")
            .or_else(|| payload.get("messageId"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_message_id_header("email message_id", raw).ok())
            .map(str::to_owned);
        let in_reply_to = payload
            .get("in_reply_to")
            .or_else(|| payload.get("inReplyTo"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_message_id_header("email in_reply_to", raw).ok())
            .map(str::to_owned);
        parsed.push(EmailInbound {
            from,
            to,
            subject,
            text: text.to_owned(),
            message_id,
            in_reply_to,
        });
    }
}

impl fmt::Debug for EmailAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EmailAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for EmailAdapter {
    fn platform(&self) -> &str {
        EMAIL_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, EMAIL_PLATFORM)?;
        validate_email_address(&msg.channel_id)?;
        self.send_email(&msg.channel_id, &msg.text, None, None)
            .await
    }
}

/// Build the gateway send endpoint below a validated API base.
fn build_send_url(api_base: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "email API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "email API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(["v1", "messages"]);
    drop(segments);
    Ok(url)
}

/// Build a sensitive bearer authorization header.
fn bearer_authorization(api_key: &str) -> HermesResult<HeaderValue> {
    let value = Zeroizing::new(format!("Bearer {api_key}"));
    let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
        HermesError::Validation("email API key cannot form a valid authorization header".to_owned())
    })?;
    header.set_sensitive(true);
    Ok(header)
}

/// Return whether a payload carries attachments.
fn has_attachments(payload: &Value) -> bool {
    payload.get("attachments").is_some_and(|value| match value {
        Value::Array(items) => !items.is_empty(),
        Value::Null => false,
        _ => true,
    }) || payload
        .get("attachment")
        .is_some_and(|value| !value.is_null())
}

/// Map a transport failure to a bounded, credential-free provider error.
fn transport_error(error: reqwest::Error, config: &EmailConfig) -> HermesError {
    let detail = scrub_email_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("email request transport failure: {detail}"))
}

/// Scrub the API key and webhook secret before bounding a preview.
fn scrub_email_error(raw: &str, config: &EmailConfig) -> String {
    let mut stripped = raw.to_owned();
    for secret in [config.api_key.as_str(), config.webhook_secret.as_str()] {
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

    /// Build a test address without embedding a literal mailbox.
    fn test_address(local: &str) -> String {
        [local, "example.org"].join("@")
    }

    /// Build an angle-bracketed message id at runtime.
    fn test_message_id(local: &str) -> String {
        let address = test_address(local);
        let mut message_id = String::from("<");
        message_id.push_str(&address);
        message_id.push('>');
        message_id
    }

    /// Build an adapter with public defaults.
    fn default_adapter() -> EmailAdapter {
        let config = EmailConfig::new(
            test_address("sender"),
            test_secret("key"),
            test_secret("webhook"),
        )
        .unwrap();
        EmailAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Build a loopback adapter.
    fn loopback_adapter(server: &MockServer) -> EmailAdapter {
        let config = EmailConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_address("sender"),
            test_secret("key"),
            test_secret("webhook"),
            true,
        )
        .unwrap();
        EmailAdapter::new(config, test_secret("pairing")).unwrap()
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
    fn address_and_header_validation_reject_injection_and_multiple_mailboxes() {
        let address = test_address("user");
        let other = test_address("other");
        assert_eq!(
            validate_email_address(&format!("  {address}  ")).unwrap(),
            address
        );
        assert_eq!(
            parse_mailbox(&format!("User Name <{address}>")).unwrap(),
            address
        );
        for bad in [
            String::new(),
            "plain".to_owned(),
            ["", "example.org"].join("@"),
            ["user", ""].join("@"),
            ["user", "example.org", "example.org"].join("@"),
            format!("{address},{other}"),
            format!("A <{address}> <{other}>"),
            format!("{address}\r\nBcc: {other}"),
            format!("\u{202E}{address}"),
            ["user name", "example.org"].join("@"),
            ["user", "-bad.example.org"].join("@"),
            ["user", "example..org"].join("@"),
            ["user", "localhost"].join("@"),
            format!("{address}\n"),
        ] {
            assert!(
                validate_email_address(&bad).is_err(),
                "address accepted: {bad:?}"
            );
        }
        assert!(validate_header_value("subject", "hello", EMAIL_MAX_SUBJECT_CHARS).is_ok());
        for bad in [
            "line\nbreak",
            "return\rvalue",
            "trailing\n",
            "hidden\u{200B}value",
            "bidi\u{202E}value",
        ] {
            assert!(
                validate_header_value("subject", bad, EMAIL_MAX_SUBJECT_CHARS).is_err(),
                "header accepted: {bad:?}"
            );
        }
        let message_id = test_message_id("message");
        let paired = format!("{}{}", test_message_id("one"), test_message_id("two"));
        assert!(validate_message_id_header("message id", &message_id).is_ok());
        assert!(validate_message_id_header("message id", &paired).is_err());
        assert!(
            validate_message_id_header("message id", &format!("{message_id}\nBcc: x")).is_err()
        );
    }

    #[test]
    fn config_refuses_private_targets_and_redacts_debug() {
        let userinfo = ["https://user:secret", "gateway.example.org"].join("@");
        for bad in [
            "",
            "http://gateway.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            userinfo.as_str(),
            "https://gateway.example.org?token=1",
        ] {
            assert!(
                EmailConfig::new_with_private_access(
                    bad,
                    test_address("sender"),
                    test_secret("key"),
                    test_secret("webhook"),
                    false
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let key = test_secret("key");
        let webhook = test_secret("webhook");
        let config = EmailConfig::new(test_address("sender"), &key, &webhook).unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&key), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains(DEFAULT_EMAIL_API_BASE), "{rendered}");
        assert!(config.has_credentials());
        assert!(!config.allows_private_targets());
        assert!(EmailConfig::new(test_address("bad\rname"), &key, &webhook).is_err());
        assert!(EmailConfig::new(test_address("sender"), "", &webhook).is_err());
        assert!(EmailConfig::new(test_address("sender"), &key, "bad\nsecret").is_err());
        let loopback = EmailConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_address("sender"),
            &key,
            &webhook,
            true,
        )
        .unwrap();
        assert_eq!(loopback.api_base(), "http://127.0.0.1:8080");
        assert!(loopback.allows_private_targets());
        assert!(
            EmailAdapter::new(loopback.with_private_access(false), test_secret("pairing")).is_err()
        );
    }

    #[test]
    fn webhook_secret_and_inbound_payloads_are_validated() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        assert!(adapter.verify_webhook_secret(&format!("  {secret} ")));
        assert!(!adapter.verify_webhook_secret(&format!("{secret}x")));
        assert!(!adapter.verify_webhook_token(""));
        let from = test_address("sender-other");
        let to = test_address("sender");
        let message_id = test_message_id("message");
        let reply_id = test_message_id("prior");
        let payload = serde_json::json!({
            "from": format!("Name <{from}>"),
            "to": to,
            "subject": "Weekly summary",
            "text": "body text",
            "message_id": message_id.clone(),
            "in_reply_to": reply_id.clone()
        });
        let parsed = adapter.parse_webhook_payload(&payload).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].from, from);
        assert_eq!(parsed[0].subject.as_deref(), Some("Weekly summary"));
        assert_eq!(parsed[0].message_id.as_deref(), Some(message_id.as_str()));
        assert_eq!(parsed[0].in_reply_to.as_deref(), Some(reply_id.as_str()));
        assert!(
            adapter
                .parse_webhook_payload(&serde_json::json!({ "messages": "bad" }))
                .is_err()
        );
        assert!(
            adapter
                .parse_webhook_payload(&serde_json::json!({
                    "from": from.clone(),
                    "text": "attachment",
                    "attachments": [{ "name": "invoice.pdf" }]
                }))
                .unwrap()
                .is_empty()
        );
        let inbound = adapter.parse_inbound_messages(&payload).unwrap();
        assert_eq!(inbound.len(), 1);
        assert_eq!(inbound[0].sender_id, from);
        assert_eq!(inbound[0].channel_id, from);
        assert_eq!(inbound[0].text, "body text");
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let sender = test_address("sender-other");
        let message = InboundMessage::new(EMAIL_PLATFORM, sender.clone(), sender.clone(), "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized(&sender));
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair(&sender, &code).unwrap();
        assert!(adapter.is_authorized(&sender));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair(&test_address("third"), &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_chunks_json_and_carries_subject_and_threading() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let target = test_address("recipient");
        let reply_id = test_message_id("prior");
        let text = "a".repeat(EMAIL_MAX_MESSAGE_CHARS + 1);

        adapter
            .send_email(&target, &text, Some("Summary"), Some(&reply_id))
            .await
            .unwrap();

        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected_authorization = format!("Bearer {}", test_secret("key"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/v1/messages");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert_eq!(call.body["from"], test_address("sender"));
            assert_eq!(call.body["to"], target);
            assert_eq!(call.body["subject"], "Summary");
            assert_eq!(call.body["in_reply_to"], reply_id);
        }
    }

    #[tokio::test]
    async fn send_rejects_headers_overflow_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let target = test_address("recipient");
        assert!(
            adapter
                .send_email(&target, "hello", Some("line\r\nbreak"), None)
                .await
                .is_err()
        );
        let paired = format!("{}{}", test_message_id("one"), test_message_id("two"));
        assert!(
            adapter
                .send_email(&target, "hello", None, Some(&paired))
                .await
                .is_err()
        );
        let overflow = "b".repeat(EMAIL_MAX_MESSAGE_CHARS * (MAX_OUTBOUND_CHUNKS + 1));
        assert!(
            adapter
                .send_email(&target, &overflow, None, None)
                .await
                .is_err()
        );

        let mut text_and_media = OutboundMessage::new(EMAIL_PLATFORM, &target, "summary text");
        text_and_media
            .media
            .push("https://example.org/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(EMAIL_PLATFORM, &target, "");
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
        let key = test_secret("key");
        let webhook = test_secret("webhook");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {key} and {webhook}, plus {{ \"api_key\": \"{key}\" }} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = EmailConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            test_address("sender"),
            key.clone(),
            webhook.clone(),
            true,
        )
        .unwrap();
        let adapter = EmailAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_email(&test_address("recipient"), "hello", None, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(!rendered.contains(&key), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn endpoint_builder_preserves_a_proxy_path() {
        let url = build_send_url("https://gateway.example.org/proxy/").unwrap();
        assert_eq!(url.path(), "/proxy/v1/messages");
        assert_eq!(url.query(), None);
    }
}
