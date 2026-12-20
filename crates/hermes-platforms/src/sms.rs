//! Twilio SMS adapter.
//!
//! [`SmsAdapter`] verifies Twilio webhooks and sends text through the
//! Messages REST resource:
//!
//! - the API base defaults to `https://api.twilio.com`, is validated with
//!   [`SsrfPolicy::validate_url`], and is resolved and address-pinned before
//!   any send;
//! - the account SID must match `AC` plus exactly 32 hexadecimal characters,
//!   and every phone number must be a strict E.164 value, so neither can
//!   smuggle path traversal, separators, or controls into a request;
//! - the auth token is held in a [`Zeroizing`] buffer, never appears in
//!   [`Debug`] output, and is scrubbed from bounded provider error previews;
//! - `X-Twilio-Signature` is verified as a Base64 HMAC-SHA1 digest over the
//!   webhook URL followed by sorted form field names and values, using the
//!   RFC 3174 helper below because the crate does not depend on a SHA-1 crate;
//! - inbound form and JSON payloads are parsed without media fetches, and
//!   accepted senders pass through a [`PairingGate`];
//! - outbound text is split at 1600 characters (at most 32 chunks) and each
//!   chunk is POST as form-urlencoded `From`, `To`, and `Body` fields.

use std::collections::BTreeMap;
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
    resolve_and_validate, sanitize_url_error, scrub_url_for_debug, validate_outbound,
};

/// Stable lowercase platform label.
pub const SMS_PLATFORM: &str = "sms";

/// Default Twilio API origin.
pub const DEFAULT_SMS_API_BASE: &str = "https://api.twilio.com";

/// Maximum UTF-8 characters in one SMS request body.
pub const SMS_MAX_MESSAGE_CHARS: usize = 1_600;

/// Exact Twilio Account SID length, including the `AC` prefix.
pub const SMS_ACCOUNT_SID_CHARS: usize = 34;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum accepted webhook payload size, in bytes.
const MAX_WEBHOOK_BYTES: usize = 64 * 1024;

/// Maximum accepted signature length, in characters.
const MAX_SIGNATURE_CHARS: usize = 512;

/// Configuration for the Twilio SMS adapter.
///
/// The auth token is held in a [`Zeroizing`] buffer and omitted from
/// [`Debug`] output. The API base is validated with
/// [`SsrfPolicy::validate_url`]; loopback HTTP requires the explicit
/// private-target test flag. A public webhook URL is required before a
/// signature can be verified.
#[derive(Clone)]
pub struct SmsConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Strict Twilio account SID.
    account_sid: String,
    /// Twilio auth token used for HTTP Basic auth and webhook HMAC.
    auth_token: Zeroizing<String>,
    /// Strict E.164 sender number.
    from_number: String,
    /// Public webhook URL covered by `X-Twilio-Signature`.
    webhook_url: Option<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl SmsConfig {
    /// Construct a configuration with the default Twilio API origin.
    ///
    /// # Errors
    /// Returns a validation or security refusal for a malformed account SID,
    /// auth token, or sender number.
    pub fn new(
        account_sid: impl AsRef<str>,
        auth_token: impl AsRef<str>,
        from_number: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_SMS_API_BASE,
            account_sid,
            auth_token,
            from_number,
            false,
        )
    }

    /// Construct a configuration with an explicit API base and private-target
    /// policy.
    ///
    /// # Errors
    /// Returns a validation or security refusal for an invalid API base,
    /// account SID, auth token, or sender number.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        account_sid: impl AsRef<str>,
        auth_token: impl AsRef<str>,
        from_number: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let account_sid = validate_account_sid(account_sid.as_ref())?.to_owned();
        let auth_token = Zeroizing::new(validate_auth_token(auth_token.as_ref())?);
        let from_number = validate_e164(from_number.as_ref())?.to_owned();
        Ok(Self {
            api_base,
            account_sid,
            auth_token,
            from_number,
            webhook_url: None,
            allow_private,
        })
    }

    /// Attach the public webhook URL used for signature verification.
    ///
    /// # Errors
    /// Returns a validation error for an empty, control-bearing, userinfo,
    /// fragment-bearing, or non-HTTP(S) URL.
    pub fn with_webhook_url(mut self, webhook_url: impl AsRef<str>) -> HermesResult<Self> {
        self.webhook_url = Some(validate_webhook_url(webhook_url.as_ref())?);
        Ok(self)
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

    /// Validated Twilio account SID.
    pub fn account_sid(&self) -> &str {
        &self.account_sid
    }

    /// Validated E.164 sender number.
    pub fn from_number(&self) -> &str {
        &self.from_number
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether a public webhook URL is configured.
    pub fn has_webhook_url(&self) -> bool {
        self.webhook_url.is_some()
    }
}

impl fmt::Debug for SmsConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let api_base = scrub_url_for_debug(&self.api_base);
        let webhook_url = self
            .webhook_url
            .as_deref()
            .map_or_else(|| "[not configured]".to_owned(), scrub_url_for_debug);
        formatter
            .debug_struct("SmsConfig")
            .field("api_base", &api_base)
            .field("account_sid", &self.account_sid)
            .field("auth_token", &"[REDACTED]")
            .field("from_number", &self.from_number)
            .field("webhook_url", &webhook_url)
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Twilio API base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SMS API base URL must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "SMS API base URL must not be empty".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "SMS API base URL must not contain a query or fragment".to_owned(),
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
            "SMS API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a public webhook URL without treating it as a fetch destination.
fn validate_webhook_url(raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SMS webhook URL must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "SMS webhook URL must not be empty".to_owned(),
        ));
    }
    let url = Url::parse(trimmed).map_err(|_| {
        HermesError::Validation("SMS webhook URL is not a valid absolute URL".to_owned())
    })?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(HermesError::Validation(
            "SMS webhook URL must use HTTP or HTTPS".to_owned(),
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Validation(
            "SMS webhook URL must not embed userinfo".to_owned(),
        ));
    }
    if url.host_str().is_none() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "SMS webhook URL must have a host and no fragment".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate and return a strict Twilio account SID.
///
/// # Errors
/// Returns a static validation error unless the value is exactly `AC`
/// followed by 32 ASCII hexadecimal digits. The rejected value is never
/// echoed.
pub fn validate_account_sid(raw: &str) -> HermesResult<&str> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SMS account SID must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.len() != SMS_ACCOUNT_SID_CHARS {
        return Err(HermesError::Validation(format!(
            "SMS account SID must be exactly {SMS_ACCOUNT_SID_CHARS} characters"
        )));
    }
    let Some(digits) = trimmed.strip_prefix("AC") else {
        return Err(HermesError::Validation(
            "SMS account SID must begin with 'AC'".to_owned(),
        ));
    };
    if !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HermesError::Validation(
            "SMS account SID must contain only hexadecimal characters after 'AC'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate and return a strict E.164 phone number.
///
/// # Errors
/// Returns a static validation error unless the value begins with `+`,
/// contains 7 through 15 digits, and has a non-zero country-code digit.
pub fn validate_e164(raw: &str) -> HermesResult<&str> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SMS phone number must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    let Some(digits) = trimmed.strip_prefix('+') else {
        return Err(HermesError::Validation(
            "SMS phone number must begin with '+'".to_owned(),
        ));
    };
    if !(7..=15).contains(&digits.len()) || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(HermesError::Validation(
            "SMS phone number must contain 7 to 15 digits after '+'".to_owned(),
        ));
    }
    if digits.starts_with('0') {
        return Err(HermesError::Validation(
            "SMS phone-number country code must not begin with '0'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate a bounded, ASCII, header-safe auth token.
fn validate_auth_token(raw: &str) -> HermesResult<String> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SMS auth token must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "SMS auth token must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_SECRET_CHARS {
        return Err(HermesError::Validation(format!(
            "SMS auth token must be at most {MAX_SECRET_CHARS} characters"
        )));
    }
    if !trimmed.is_ascii() || trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "SMS auth token must contain only printable ASCII characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Twilio SMS adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct SmsAdapter {
    /// Validated configuration.
    config: SmsConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl SmsAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    ///
    /// # Errors
    /// Returns a validation or security refusal when any stored field no
    /// longer passes validation or the pairing secret is unusable.
    pub fn new(mut config: SmsConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        let normalized_sid = validate_account_sid(&config.account_sid)?.to_owned();
        config.account_sid = normalized_sid;
        config.auth_token = Zeroizing::new(validate_auth_token(config.auth_token.as_str())?);
        let normalized_from = validate_e164(&config.from_number)?.to_owned();
        config.from_number = normalized_from;
        if let Some(webhook_url) = config.webhook_url.as_deref() {
            config.webhook_url = Some(validate_webhook_url(webhook_url)?);
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &SmsConfig {
        &self.config
    }

    /// Verify a Twilio signature against an explicit URL and parameter set.
    ///
    /// The canonical string is the URL followed by every form field name and
    /// value in lexicographic key order. The digest is compared in constant
    /// time. The URL's default-port variant is also accepted because Twilio
    /// signs either form depending on the ingress proxy.
    pub fn verify_twilio_signature(
        &self,
        url: &str,
        params: &BTreeMap<String, String>,
        signature: &str,
    ) -> bool {
        self.verify_signature_for_url(url, params, signature)
            || Self::twilio_port_variant(url)
                .is_some_and(|variant| self.verify_signature_for_url(&variant, params, signature))
    }

    /// Verify the configured webhook URL against an explicit parameter set.
    pub fn verify_webhook_signature(
        &self,
        params: &BTreeMap<String, String>,
        signature: &str,
    ) -> bool {
        let Some(url) = self.config.webhook_url.as_deref() else {
            return false;
        };
        self.verify_twilio_signature(url, params, signature)
    }

    /// Alias for [`SmsAdapter::verify_webhook_signature`].
    pub fn verify_signature(&self, params: &BTreeMap<String, String>, signature: &str) -> bool {
        self.verify_webhook_signature(params, signature)
    }

    /// Verify a form-encoded webhook body's signature.
    pub fn verify_webhook_form(&self, body: &[u8], signature: &str) -> bool {
        let Ok(params) = parse_form_params(body) else {
            return false;
        };
        self.verify_webhook_signature(&params, signature)
    }

    /// Verify and parse a form-encoded webhook body.
    ///
    /// # Errors
    /// Returns a security refusal for a missing configured URL or invalid
    /// signature, and a validation error for malformed form input.
    pub fn parse_verified_webhook_form(
        &self,
        body: &[u8],
        signature: &str,
    ) -> HermesResult<Vec<InboundMessage>> {
        if !self.verify_webhook_form(body, signature) {
            return Err(HermesError::Security(
                "SMS webhook signature verification failed".to_owned(),
            ));
        }
        self.parse_inbound_form(body)
    }

    /// Parse a Twilio form-encoded inbound webhook body.
    ///
    /// Attachment-bearing events are skipped rather than fetching media from a
    /// sender-chosen URL. Malformed identifiers and empty bodies are ignored.
    ///
    /// # Errors
    /// Returns a validation error for an oversized or malformed form body.
    pub fn parse_inbound_form(&self, body: &[u8]) -> HermesResult<Vec<InboundMessage>> {
        let params = parse_form_params(body)?;
        Ok(self.parse_form_map(&params).into_iter().collect())
    }

    /// Parse a Twilio JSON inbound webhook payload.
    ///
    /// # Errors
    /// Returns a validation error only for a payload shape that cannot be
    /// inspected safely; malformed individual fields are skipped.
    pub fn parse_inbound_json(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        if payload.as_array().is_some() || payload.get("messages").is_some() {
            return Err(HermesError::Validation(
                "SMS inbound JSON must be a single message object".to_owned(),
            ));
        }
        Ok(self.parse_json_map(payload).into_iter().collect())
    }

    /// Alias for [`SmsAdapter::parse_inbound_form`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_webhook_form(&self, body: &[u8]) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_form(body)
    }

    /// Alias for [`SmsAdapter::parse_inbound_json`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_webhook_json(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_json(payload)
    }

    /// Alias for [`SmsAdapter::parse_inbound_json`].
    ///
    /// # Errors
    /// Returns the same validation errors as the aliased method.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_json(payload)
    }

    /// Authorize an inbound SMS message through the pairing gate.
    ///
    /// # Errors
    /// Returns a validation refusal for a foreign platform label or a security
    /// refusal when the sender has not completed pairing.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(SMS_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{SMS_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(SMS_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(SMS_PLATFORM, sender_id)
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
        self.auth.pair(SMS_PLATFORM, sender_id, code)
    }

    /// Send text to a strict E.164 recipient.
    ///
    /// Long bodies are split at [`SMS_MAX_MESSAGE_CHARS`] characters (at most
    /// 32 chunks). The destination is resolved, SSRF-validated, and
    /// address-pinned once for the entire batch.
    ///
    /// # Errors
    /// Returns validation errors for malformed recipients or oversized text,
    /// a security refusal for an unvetted destination, and provider errors for
    /// transport failures or non-2xx responses.
    pub async fn send_message(&self, to: &str, text: &str) -> HermesResult<()> {
        let target = validate_e164(to)?.to_owned();
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        validate_account_sid(&self.config.account_sid)?;
        validate_e164(&self.config.from_number)?;
        validate_auth_token(self.config.auth_token.as_str())?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "SMS outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, SMS_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "SMS outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let endpoint = build_messages_url(&base, &self.config.account_sid)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = basic_authorization(&self.config)?;
        for chunk in &chunks {
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, authorization.clone())
                .form(&[
                    ("From", self.config.from_number.as_str()),
                    ("To", target.as_str()),
                    ("Body", chunk.as_str()),
                ])
                .send()
                .await
                .map_err(|error| transport_error(error, &self.config))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_sms_error(&body, &self.config);
                return Err(HermesError::Provider(format!(
                    "Twilio SMS send returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`SmsAdapter::send_message`].
    ///
    /// # Errors
    /// Returns the same errors as the aliased method.
    pub async fn send_text(&self, to: &str, text: &str) -> HermesResult<()> {
        self.send_message(to, text).await
    }

    /// Verify a signature for one exact URL (no port variant).
    fn verify_signature_for_url(
        &self,
        url: &str,
        params: &BTreeMap<String, String>,
        signature: &str,
    ) -> bool {
        let trimmed = signature.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_SIGNATURE_CHARS {
            return false;
        }
        let Ok(provided) = base64::engine::general_purpose::STANDARD.decode(trimmed) else {
            return false;
        };
        let mut canonical = String::from(url);
        for (key, value) in params {
            canonical.push_str(key);
            canonical.push_str(value);
        }
        let expected = hmac_sha1(
            self.config.auth_token.as_str().as_bytes(),
            canonical.as_bytes(),
        );
        Redactor::constant_time_eq(&expected, provided.as_slice())
    }

    /// Return the URL with its scheme-default port toggled, or `None`.
    fn twilio_port_variant(raw: &str) -> Option<String> {
        let (scheme, remainder) = raw.split_once("://")?;
        let default_port = if scheme.eq_ignore_ascii_case("http") {
            "80"
        } else if scheme.eq_ignore_ascii_case("https") {
            "443"
        } else {
            return None;
        };
        let end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
        let authority = remainder.get(..end)?;
        let suffix = remainder.get(end..)?;
        if authority.is_empty() {
            return None;
        }
        let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            let close = bracketed.find(']')?;
            let host_end = close.checked_add(2)?;
            let host = authority.get(..host_end)?;
            let after = authority.get(host_end..)?;
            if after.is_empty() {
                (host, None)
            } else {
                (host, Some(after.strip_prefix(':')?))
            }
        } else if let Some((host, port)) = authority.rsplit_once(':') {
            if host.is_empty() || port.is_empty() {
                return None;
            }
            (host, Some(port))
        } else {
            (authority, None)
        };
        match port {
            None => Some(format!("{scheme}://{host}:{default_port}{suffix}")),
            Some(port) if port == default_port => Some(format!("{scheme}://{host}{suffix}")),
            Some(_) => None,
        }
    }

    /// Parse the canonical inbound fields from a form map.
    fn parse_form_map(&self, params: &BTreeMap<String, String>) -> Option<InboundMessage> {
        if form_has_media(params) {
            return None;
        }
        let from = params.get("From")?;
        let body = params.get("Body")?;
        let to = params.get("To")?;
        let message_sid = params.get("MessageSid");
        self.build_inbound(from, to, body, message_sid.map(String::as_str))
    }

    /// Parse the canonical inbound fields from a JSON object.
    fn parse_json_map(&self, payload: &Value) -> Option<InboundMessage> {
        if json_has_media(payload) {
            return None;
        }
        let from = json_string(payload, &["From", "from"])?;
        let to = json_string(payload, &["To", "to"])?;
        let body = json_string(payload, &["Body", "body"])?;
        let message_sid = json_string(payload, &["MessageSid", "message_sid", "sid"]);
        self.build_inbound(from, to, body, message_sid)
    }

    /// Validate and construct one inbound message.
    fn build_inbound(
        &self,
        from: &str,
        to: &str,
        body: &str,
        message_sid: Option<&str>,
    ) -> Option<InboundMessage> {
        let from = validate_e164(from).ok()?;
        let to = validate_e164(to).ok()?;
        if from == self.config.from_number.as_str() || to.is_empty() || body.trim().is_empty() {
            return None;
        }
        if let Some(message_sid) = message_sid
            && !validate_message_sid(message_sid)
        {
            return None;
        }
        Some(InboundMessage {
            platform: SMS_PLATFORM.to_owned(),
            channel_id: from.to_owned(),
            sender_id: from.to_owned(),
            text: body.trim().to_owned(),
            timestamp: OffsetDateTime::now_utc(),
        })
    }
}

impl fmt::Debug for SmsAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SmsAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for SmsAdapter {
    fn platform(&self) -> &str {
        SMS_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, SMS_PLATFORM)?;
        validate_e164(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Build the account-scoped Messages.json endpoint.
fn build_messages_url(api_base: &str, account_sid: &str) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "SMS API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "SMS API base URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["2010-04-01", "Accounts", account_sid, "Messages.json"]);
    drop(segments);
    Ok(url)
}

/// Build a sensitive HTTP Basic authorization header.
fn basic_authorization(config: &SmsConfig) -> HermesResult<HeaderValue> {
    let joined = Zeroizing::new(format!(
        "{}:{}",
        config.account_sid,
        config.auth_token.as_str()
    ));
    let encoded = Zeroizing::new(
        base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
    );
    let value = Zeroizing::new(format!("Basic {}", encoded.as_str()));
    let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
        HermesError::Validation(
            "SMS Basic authorization credential is not valid header text".to_owned(),
        )
    })?;
    header.set_sensitive(true);
    Ok(header)
}

/// Parse a bounded form body into a duplicate-free map.
fn parse_form_params(body: &[u8]) -> HermesResult<BTreeMap<String, String>> {
    if body.len() > MAX_WEBHOOK_BYTES {
        return Err(HermesError::Validation(format!(
            "SMS webhook body must be at most {MAX_WEBHOOK_BYTES} bytes"
        )));
    }
    let text = std::str::from_utf8(body)
        .map_err(|_| HermesError::Validation("SMS webhook body is not UTF-8".to_owned()))?;
    let mut params = BTreeMap::new();
    for (key, value) in url::form_urlencoded::parse(text.as_bytes()) {
        let key = key.into_owned();
        if key.is_empty() {
            return Err(HermesError::Validation(
                "SMS webhook field names must not be empty".to_owned(),
            ));
        }
        if params.insert(key.clone(), value.into_owned()).is_some() {
            return Err(HermesError::Validation(format!(
                "SMS webhook field '{key}' appears more than once"
            )));
        }
    }
    Ok(params)
}

/// Return whether a form payload advertises an attachment.
fn form_has_media(params: &BTreeMap<String, String>) -> bool {
    if params.contains_key("MediaUrl0") {
        return true;
    }
    params
        .get("NumMedia")
        .and_then(|value| value.trim().parse::<u64>().ok())
        .is_some_and(|count| count > 0)
}

/// Return whether a JSON payload advertises an attachment.
fn json_has_media(payload: &Value) -> bool {
    if payload.get("MediaUrl0").is_some() {
        return true;
    }
    payload
        .get("NumMedia")
        .or_else(|| payload.get("num_media"))
        .and_then(|value| {
            value
                .as_u64()
                .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
        })
        .is_some_and(|count| count > 0)
}

/// Read the first present string-valued key.
fn json_string<'a>(payload: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| payload.get(*key).and_then(Value::as_str))
}

/// Validate a Twilio message SID without echoing it.
fn validate_message_sid(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.len() == 34
        && trimmed.starts_with("SM")
        && trimmed[2..].bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Map a transport failure to a bounded, credential-free provider error.
fn transport_error(error: reqwest::Error, config: &SmsConfig) -> HermesError {
    let detail = scrub_sms_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("SMS request transport failure: {detail}"))
}

/// Scrub the raw token and its Base64 Basic form before bounding a preview.
fn scrub_sms_error(raw: &str, config: &SmsConfig) -> String {
    let mut stripped = raw.to_owned();
    let token = config.auth_token.as_str();
    if !token.is_empty() {
        stripped = stripped.replace(token, "[REDACTED]");
    }
    let joined = Zeroizing::new(format!("{}:{token}", config.account_sid));
    let encoded = Zeroizing::new(
        base64::engine::general_purpose::STANDARD.encode(joined.as_str().as_bytes()),
    );
    if !encoded.is_empty() {
        stripped = stripped.replace(encoded.as_str(), "[REDACTED]");
        stripped = stripped.replace(&format!("Basic {}", encoded.as_str()), "[REDACTED]");
    }
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// RFC 3174 SHA-1 digest.
#[allow(clippy::similar_names)]
fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut state = [
        0x6745_2301_u32,
        0xEFCD_AB89_u32,
        0x98BA_DCFE_u32,
        0x1032_5476_u32,
        0xC3D2_E1F0_u32,
    ];
    let bit_len = u64::try_from(data.len()).map_or(u64::MAX, |length| length.wrapping_mul(8));
    let mut padded = Vec::with_capacity(data.len().saturating_add(72));
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut words = [0_u32; 80];
        for (index, word) in words.iter_mut().take(16).enumerate() {
            let offset = index.saturating_mul(4);
            *word = u32::from_be_bytes([
                chunk[offset],
                chunk[offset + 1],
                chunk[offset + 2],
                chunk[offset + 3],
            ]);
        }
        let mut index = 16;
        while index < 80 {
            let value = words[index - 3] ^ words[index - 8] ^ words[index - 14] ^ words[index - 16];
            words[index] = value.rotate_left(1);
            index += 1;
        }
        let mut work_a = state[0];
        let mut work_b = state[1];
        let mut work_c = state[2];
        let mut work_d = state[3];
        let mut work_e = state[4];
        for (index, word) in words.iter().enumerate() {
            let (function, constant) = match index {
                0..=19 => ((work_b & work_c) | ((!work_b) & work_d), 0x5A82_7999_u32),
                20..=39 => (work_b ^ work_c ^ work_d, 0x6ED9_EBA1_u32),
                40..=59 => (
                    (work_b & work_c) | (work_b & work_d) | (work_c & work_d),
                    0x8F1B_BCDC_u32,
                ),
                _ => (work_b ^ work_c ^ work_d, 0xCA62_C1D6_u32),
            };
            let temporary = work_a
                .rotate_left(5)
                .wrapping_add(function)
                .wrapping_add(work_e)
                .wrapping_add(constant)
                .wrapping_add(*word);
            work_e = work_d;
            work_d = work_c;
            work_c = work_b.rotate_left(30);
            work_b = work_a;
            work_a = temporary;
        }
        state[0] = state[0].wrapping_add(work_a);
        state[1] = state[1].wrapping_add(work_b);
        state[2] = state[2].wrapping_add(work_c);
        state[3] = state[3].wrapping_add(work_d);
        state[4] = state[4].wrapping_add(work_e);
    }
    let mut digest = [0_u8; 20];
    for (index, word) in state.iter().enumerate() {
        let offset = index.saturating_mul(4);
        digest[offset..offset + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// HMAC-SHA1 using the RFC 3174 helper above.
fn hmac_sha1(key: &[u8], data: &[u8]) -> [u8; 20] {
    let mut block = [0_u8; 64];
    if key.len() > block.len() {
        block[..20].copy_from_slice(&sha1_digest(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(block.len().saturating_add(data.len()));
    inner.extend(block.iter().map(|byte| *byte ^ 0x36));
    inner.extend_from_slice(data);
    let inner_digest = sha1_digest(&inner);
    let mut outer = Vec::with_capacity(block.len().saturating_add(inner_digest.len()));
    outer.extend(block.iter().map(|byte| *byte ^ 0x5C));
    outer.extend_from_slice(&inner_digest);
    sha1_digest(&outer)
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

    /// Build a valid synthetic Twilio account SID.
    fn test_account_sid() -> String {
        format!("AC{}", "a".repeat(32))
    }

    /// Build an adapter with public defaults and a webhook URL.
    fn default_adapter() -> SmsAdapter {
        let config = SmsConfig::new(test_account_sid(), test_secret("token"), "+15551234567")
            .unwrap()
            .with_webhook_url("https://hooks.example.org/twilio")
            .unwrap();
        SmsAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Build a loopback adapter.
    fn loopback_adapter(server: &MockServer) -> SmsAdapter {
        let config = SmsConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_account_sid(),
            test_secret("token"),
            "+15551234567",
            true,
        )
        .unwrap()
        .with_webhook_url("https://hooks.example.org/twilio")
        .unwrap();
        SmsAdapter::new(config, test_secret("pairing")).unwrap()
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

    /// One captured form POST.
    #[derive(Debug, Clone)]
    struct CapturedForm {
        path: String,
        authorization: Option<String>,
        body: String,
    }

    /// Spawn a mock that records form posts.
    async fn spawn_form_mock() -> (SocketAddr, Arc<Mutex<Vec<CapturedForm>>>) {
        let captured: Arc<Mutex<Vec<CapturedForm>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/{*path}",
            post(move |headers: HeaderMap, uri: Uri, body: Bytes| {
                let log = captured_for_handler.clone();
                async move {
                    log.lock()
                        .expect("mock log is available")
                        .push(CapturedForm {
                            path: uri.path().to_owned(),
                            authorization: headers
                                .get(AUTHORIZATION)
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            body: String::from_utf8_lossy(&body).into_owned(),
                        });
                    StatusCode::OK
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

    /// Compute a Twilio signature for tests.
    fn twilio_signature(secret: &str, url: &str, params: &BTreeMap<String, String>) -> String {
        let mut canonical = String::from(url);
        for (key, value) in params {
            canonical.push_str(key);
            canonical.push_str(value);
        }
        base64::engine::general_purpose::STANDARD
            .encode(hmac_sha1(secret.as_bytes(), canonical.as_bytes()))
    }

    /// Encode a form map for tests.
    fn form_body(params: &BTreeMap<String, String>) -> Vec<u8> {
        let mut serializer = url::form_urlencoded::Serializer::new(String::new());
        for (key, value) in params {
            serializer.append_pair(key, value);
        }
        serializer.finish().into_bytes()
    }

    #[test]
    fn account_phone_and_url_validation_rejects_traversal_and_private_hosts() {
        assert_eq!(
            validate_account_sid(&test_account_sid()).unwrap(),
            test_account_sid()
        );
        for bad in [
            "",
            "AC",
            "XXaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "ACaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/",
            "AC../../../../2010-04-01",
            "ACaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaZ",
        ] {
            assert!(
                validate_account_sid(bad).is_err(),
                "account SID accepted: {bad:?}"
            );
        }
        assert_eq!(validate_e164(" +15551234567 ").unwrap(), "+15551234567");
        for bad in [
            "",
            "15551234567",
            "+1555",
            "+01234567",
            "+1555123456789012",
            "+1555\n1234567",
            "+15551234567\n",
        ] {
            assert!(
                validate_e164(bad).is_err(),
                "phone number accepted: {bad:?}"
            );
        }
        let userinfo = ["https://user:secret", "api.twilio.example.org"].join("@");
        for bad in [
            "",
            "http://api.twilio.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            userinfo.as_str(),
            "https://api.twilio.example.org?token=1",
        ] {
            assert!(
                SmsConfig::new_with_private_access(
                    bad,
                    test_account_sid(),
                    test_secret("token"),
                    "+15551234567",
                    false
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let config = SmsConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_account_sid(),
            test_secret("token"),
            "+15551234567",
            true,
        )
        .unwrap();
        assert_eq!(config.api_base(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        assert!(!config.has_webhook_url());
        assert!(
            SmsAdapter::new(config.with_private_access(false), test_secret("pairing")).is_err()
        );
        assert!(
            SmsConfig::new(test_account_sid(), test_secret("token"), "+15551234567")
                .unwrap()
                .with_webhook_url("https://hooks.example.org/bad\npath")
                .is_err()
        );
    }

    #[test]
    fn debug_output_and_errors_redact_the_auth_token() {
        let token = test_secret("token");
        let config = SmsConfig::new(test_account_sid(), &token, "+15551234567").unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(rendered.contains(DEFAULT_SMS_API_BASE), "{rendered}");
        assert!(SmsConfig::new(test_account_sid(), "bad\ntoken", "+15551234567").is_err());
    }

    #[test]
    fn twilio_signature_accepts_sorted_payloads_and_rejects_tampering() {
        let adapter = default_adapter();
        let url = "https://hooks.example.org/twilio";
        let params = BTreeMap::from([
            ("To".to_owned(), "+15557654321".to_owned()),
            ("Body".to_owned(), "hello world".to_owned()),
            ("From".to_owned(), "+15557654321".to_owned()),
        ]);
        let signature = twilio_signature(test_secret("token").as_str(), url, &params);
        assert!(adapter.verify_twilio_signature(url, &params, &signature));
        let explicit_port = "https://hooks.example.org:443/twilio";
        let explicit_signature =
            twilio_signature(test_secret("token").as_str(), explicit_port, &params);
        assert!(adapter.verify_twilio_signature(url, &params, &explicit_signature));
        assert!(adapter.verify_twilio_signature(explicit_port, &params, &signature));
        assert!(adapter.verify_webhook_signature(&params, &format!("  {signature} ")));
        assert!(!adapter.verify_twilio_signature(url, &params, "not-base64"));
        assert!(!adapter.verify_twilio_signature(url, &params, ""));
        let wrong = base64::engine::general_purpose::STANDARD.encode([0_u8; 20]);
        assert!(!adapter.verify_twilio_signature(url, &params, &wrong));
        let mut changed = params.clone();
        changed.insert("Body".to_owned(), "changed".to_owned());
        assert!(!adapter.verify_twilio_signature(url, &changed, &signature));
    }

    #[test]
    fn sha1_and_hmac_match_published_vectors() {
        assert_eq!(
            hex::encode(sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        assert_eq!(
            hex::encode(hmac_sha1(
                b"key",
                b"The quick brown fox jumps over the lazy dog"
            )),
            "de7c9b85b8b78aa6bc8a7a36f70a90701c9db4d9"
        );
    }

    #[test]
    fn webhook_form_signature_and_parser_handle_forms_and_media_refusal() {
        let adapter = default_adapter();
        let url = "https://hooks.example.org/twilio";
        let params = BTreeMap::from([
            ("From".to_owned(), "+15557654321".to_owned()),
            ("To".to_owned(), "+15551234567".to_owned()),
            ("Body".to_owned(), "hello from SMS".to_owned()),
            ("MessageSid".to_owned(), format!("SM{}", "b".repeat(32))),
            ("NumMedia".to_owned(), "0".to_owned()),
        ]);
        let body = form_body(&params);
        let signature = twilio_signature(test_secret("token").as_str(), url, &params);
        assert!(adapter.verify_webhook_form(&body, &signature));
        let messages = adapter
            .parse_verified_webhook_form(&body, &signature)
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, SMS_PLATFORM);
        assert_eq!(messages[0].sender_id, "+15557654321");
        assert_eq!(messages[0].channel_id, "+15557654321");
        assert_eq!(messages[0].text, "hello from SMS");
        assert!(
            adapter
                .parse_verified_webhook_form(&body, "invalid")
                .is_err()
        );

        let mut media = params.clone();
        media.insert("NumMedia".to_owned(), "1".to_owned());
        media.insert(
            "MediaUrl0".to_owned(),
            "https://media.example.org/item.png".to_owned(),
        );
        assert!(
            adapter
                .parse_inbound_form(&form_body(&media))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            adapter
                .parse_inbound_json(&serde_json::json!({
                    "From": "+15557654321",
                    "To": "+15551234567",
                    "Body": "json body",
                    "NumMedia": 0
                }))
                .unwrap()
                .len(),
            1
        );
        assert!(
            adapter
                .parse_inbound_json(&serde_json::json!({ "messages": [] }))
                .is_err()
        );
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(SMS_PLATFORM, "+15557654321", "+15557654321", "hello");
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
    async fn send_posts_chunked_form_bodies_with_basic_auth() {
        let (address, captured) = spawn_form_mock().await;
        let config = SmsConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            test_account_sid(),
            test_secret("token"),
            "+15551234567",
            true,
        )
        .unwrap();
        let adapter = SmsAdapter::new(config, test_secret("pairing")).unwrap();
        let text = "a".repeat(SMS_MAX_MESSAGE_CHARS + 1);

        adapter.send_message("+15557654321", &text).await.unwrap();

        let posts = captured.lock().unwrap().clone();
        assert_eq!(posts.len(), 2);
        let expected_authorization = format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD
                .encode(format!("{}:{}", test_account_sid(), test_secret("token")).as_bytes())
        );
        for post in &posts {
            assert_eq!(
                post.path,
                format!("/2010-04-01/Accounts/{}/Messages.json", test_account_sid())
            );
            assert_eq!(
                post.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            let fields: BTreeMap<String, String> =
                url::form_urlencoded::parse(post.body.as_bytes())
                    .map(|(key, value)| (key.into_owned(), value.into_owned()))
                    .collect();
            assert_eq!(fields.get("From").map(String::as_str), Some("+15551234567"));
            assert_eq!(fields.get("To").map(String::as_str), Some("+15557654321"));
        }
        assert_eq!(
            posts[0].body.split("Body=").nth(1).map_or(0, str::len),
            SMS_MAX_MESSAGE_CHARS
        );
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_overflow_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);

        for target in ["", "15557654321", "+01234567", "+15557654321\n"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let overflow = "b".repeat(SMS_MAX_MESSAGE_CHARS * (MAX_OUTBOUND_CHUNKS + 1));
        assert!(
            adapter
                .send_message("+15557654321", &overflow)
                .await
                .is_err()
        );

        let mut text_and_media = OutboundMessage::new(SMS_PLATFORM, "+15557654321", "summary text");
        text_and_media
            .media
            .push("https://example.org/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(SMS_PLATFORM, "+15557654321", "");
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
        let account = test_account_sid();
        let encoded = base64::engine::general_purpose::STANDARD
            .encode(format!("{account}:{token}").as_bytes());
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {token}, Basic {encoded}, and {{ \"password\": \"{token}\" }} {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::INTERNAL_SERVER_ERROR, body).await;
        let config = SmsConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            account,
            token.clone(),
            "+15551234567",
            true,
        )
        .unwrap();
        let adapter = SmsAdapter::new(config, test_secret("pairing")).unwrap();

        let error = adapter
            .send_message("+15557654321", "hello")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&encoded), "{rendered}");
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
    }

    #[test]
    fn endpoint_builder_preserves_a_proxy_path() {
        let url = build_messages_url("https://api.twilio.example.org/proxy/", &test_account_sid())
            .unwrap();
        assert_eq!(
            url.path(),
            format!(
                "/proxy/2010-04-01/Accounts/{}/Messages.json",
                test_account_sid()
            )
        );
        assert_eq!(url.query(), None);
    }
}
