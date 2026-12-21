//! Weixin / WeChat Official Account and bridge adapter.
//!
//! [`WeixinAdapter`] verifies Official Account callbacks and delivers custom
//! text messages:
//!
//! - `signature` is a pure-Rust SHA-1 digest over the lexically sorted token,
//!   timestamp, and nonce, compared with [`Redactor::constant_time_eq`];
//! - timestamps are bounded to [`WEIXIN_MAX_CLOCK_SKEW_SECS`] seconds;
//! - XML callbacks are size-bounded and reject `DOCTYPE`/`ENTITY` declarations
//!   before a small, allocation-bounded element parser runs;
//! - `openid` values use a strict bounded ASCII grammar;
//! - the bridge/API base is SSRF-validated, resolved, and address-pinned with
//!   redirects disabled; the app secret and access token are [`Zeroizing`];
//! - inbound senders are admitted only through a [`PairingGate`].

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::HeaderValue;
use serde_json::Value;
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
pub const WEIXIN_PLATFORM: &str = "weixin";

/// Default WeChat Official Account API origin.
pub const DEFAULT_WEIXIN_API_BASE: &str = "https://api.weixin.qq.com";

/// Maximum UTF-8 characters per outbound text chunk.
pub const WEIXIN_MAX_MESSAGE_CHARS: usize = 2_048;

/// Maximum accepted callback clock skew, in seconds.
pub const WEIXIN_MAX_CLOCK_SKEW_SECS: i64 = 3_600;

/// Maximum openid or account identifier length, in bytes.
pub const WEIXIN_MAX_ID_BYTES: usize = 128;

/// Maximum callback XML size, in bytes.
pub const WEIXIN_MAX_WEBHOOK_BYTES: usize = 64 * 1024;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum signature length, in characters.
const MAX_SIGNATURE_CHARS: usize = 512;

/// Configuration for the Weixin adapter.
///
/// The app secret, callback token, and optional access token live in
/// [`Zeroizing`] buffers and never appear in [`Debug`] output.
#[derive(Clone)]
pub struct WeixinConfig {
    /// Validated API/bridge base URL without a trailing slash.
    api_base: String,
    /// Official Account app id.
    app_id: String,
    /// Official Account app secret.
    app_secret: Zeroizing<String>,
    /// Callback signature token.
    callback_token: Zeroizing<String>,
    /// Optional pre-acquired API access token.
    access_token: Option<Zeroizing<String>>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl WeixinConfig {
    /// Construct a production configuration with the default API origin.
    pub fn new(
        app_id: impl AsRef<str>,
        app_secret: impl AsRef<str>,
        callback_token: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_WEIXIN_API_BASE,
            app_id,
            app_secret,
            callback_token,
            false,
        )
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        app_id: impl AsRef<str>,
        app_secret: impl AsRef<str>,
        callback_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let app_id = validate_app_id(app_id.as_ref())?;
        let app_secret = Zeroizing::new(validate_header_secret(
            "weixin app secret",
            app_secret.as_ref(),
        )?);
        let callback_token = Zeroizing::new(validate_callback_secret(callback_token.as_ref())?);
        Ok(Self {
            api_base,
            app_id,
            app_secret,
            callback_token,
            access_token: None,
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

    /// Attach a pre-acquired Weixin API access token.
    pub fn with_access_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        let token = validate_header_secret("weixin access token", token.as_ref())?;
        self.access_token = Some(Zeroizing::new(token));
        Ok(self)
    }

    /// Validated API/bridge base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Official Account app id.
    pub fn app_id(&self) -> &str {
        &self.app_id
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether an API access token was supplied directly.
    pub fn has_access_token(&self) -> bool {
        self.access_token.is_some()
    }
}

impl fmt::Debug for WeixinConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeixinConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("app_id", &self.app_id)
            .field("app_secret", &"[REDACTED]")
            .field("callback_token", &"[REDACTED]")
            .field("access_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Weixin API/bridge base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "weixin API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "weixin API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "weixin API base URL must not contain a query or fragment".to_owned(),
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
            "weixin API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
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

/// Validate a callback token.
fn validate_callback_secret(raw: &str) -> HermesResult<String> {
    validate_identity_field("weixin callback token", raw, MAX_SECRET_CHARS)?;
    Ok(raw.trim().to_owned())
}

/// Validate a bounded app id (`wx...`).
fn validate_app_id(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > WEIXIN_MAX_ID_BYTES {
        return Err(HermesError::Validation(
            "weixin app id must be non-empty and bounded".to_owned(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "weixin app id must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a strict Weixin `openid`.
pub fn validate_weixin_openid(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "weixin openid must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > WEIXIN_MAX_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "weixin openid must be at most {WEIXIN_MAX_ID_BYTES} bytes"
        )));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "weixin openid must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Validate the Official Account's original id used as a destination.
pub fn validate_weixin_account_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > WEIXIN_MAX_ID_BYTES {
        return Err(HermesError::Validation(
            "weixin account id must be non-empty and bounded".to_owned(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "weixin account id must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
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
    difference <= u64::try_from(WEIXIN_MAX_CLOCK_SKEW_SECS).unwrap_or(u64::MAX)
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

/// Compute the sorted Weixin callback signature as lowercase SHA-1 hex.
fn callback_signature(token: &str, timestamp: &str, nonce: &str) -> String {
    let mut parts = [token, timestamp, nonce];
    parts.sort_unstable();
    hex::encode(sha1_digest(parts.concat().as_bytes()))
}

/// Reject XML declarations that can enable external entity expansion.
fn reject_unsafe_xml(xml: &str) -> HermesResult<()> {
    let upper = xml.to_ascii_uppercase();
    if upper.contains("<!DOCTYPE") || upper.contains("<!ENTITY") {
        return Err(HermesError::Security(
            "weixin callback XML must not contain DOCTYPE or ENTITY declarations".to_owned(),
        ));
    }
    Ok(())
}

/// Extract the first simple XML element value, including CDATA content.
fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)?.saturating_add(open.len());
    let rest = xml.get(start..)?;
    let end = rest.find(&close)?;
    let value = rest.get(..end)?.trim();
    let value = value
        .strip_prefix("<![CDATA[")
        .and_then(|inner| inner.strip_suffix("]]>"))
        .unwrap_or(value)
        .trim();
    Some(decode_xml_text(value))
}

/// Decode the five XML entities used by Official Account callbacks.
fn decode_xml_text(raw: &str) -> String {
    raw.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Parse one inbound message from simple XML tags.
fn message_from_xml(xml: &str) -> Option<InboundMessage> {
    let message_type = extract_xml_tag(xml, "MsgType")?;
    let sender = extract_xml_tag(xml, "FromUserName")?;
    let sender = validate_weixin_openid(&sender).ok()?;
    let account = extract_xml_tag(xml, "ToUserName")?;
    let account = validate_weixin_account_id(&account).ok()?;
    let text = match message_type.as_str() {
        "text" => extract_xml_tag(xml, "Content"),
        "event" => extract_xml_tag(xml, "EventKey"),
        _ => None,
    }?;
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let create_time = extract_xml_tag(xml, "CreateTime")
        .and_then(|value| value.parse::<i64>().ok())
        .and_then(|value| OffsetDateTime::from_unix_timestamp(value).ok())
        .unwrap_or_else(OffsetDateTime::now_utc);
    Some(InboundMessage {
        platform: WEIXIN_PLATFORM.to_owned(),
        channel_id: account.to_owned(),
        sender_id: sender.to_owned(),
        text: text.to_owned(),
        timestamp: create_time,
    })
}

/// Parse a bounded Weixin XML callback into inbound text or event messages.
///
/// `DOCTYPE`/`ENTITY` declarations, oversized bodies, non-UTF-8 input, and
/// malformed envelopes fail closed. No recursive entity expansion is possible.
pub fn parse_inbound_xml(body: &[u8]) -> HermesResult<Vec<InboundMessage>> {
    if body.len() > WEIXIN_MAX_WEBHOOK_BYTES {
        return Err(HermesError::Validation(format!(
            "weixin callback body must be at most {WEIXIN_MAX_WEBHOOK_BYTES} bytes"
        )));
    }
    let xml = std::str::from_utf8(body)
        .map_err(|_| HermesError::Validation("weixin callback body is not UTF-8".to_owned()))?;
    reject_unsafe_xml(xml)?;
    Ok(message_from_xml(xml).into_iter().collect())
}

/// Weixin adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct WeixinAdapter {
    /// Validated configuration.
    config: WeixinConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl WeixinAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: WeixinConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.app_id = validate_app_id(&config.app_id)?;
        config.app_secret = Zeroizing::new(validate_header_secret(
            "weixin app secret",
            config.app_secret.as_str(),
        )?);
        config.callback_token =
            Zeroizing::new(validate_callback_secret(config.callback_token.as_str())?);
        if let Some(token) = config.access_token.as_ref() {
            let validated = validate_header_secret("weixin access token", token.as_str())?;
            config.access_token = Some(Zeroizing::new(validated));
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &WeixinConfig {
        &self.config
    }

    /// Verify a Weixin callback signature at an explicit clock value.
    pub fn verify_webhook_signature_at(
        &self,
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        let signature = signature.trim();
        let nonce = nonce.trim();
        if signature.is_empty()
            || signature.len() > MAX_SIGNATURE_CHARS
            || nonce.is_empty()
            || nonce.len() > MAX_SIGNATURE_CHARS
            || !timestamp_is_fresh(timestamp, now)
        {
            return false;
        }
        let expected =
            callback_signature(self.config.callback_token.as_str(), timestamp.trim(), nonce);
        Redactor::constant_time_eq(expected.as_bytes(), signature.as_bytes())
    }

    /// Verify a Weixin callback signature using the current clock.
    pub fn verify_webhook_signature(&self, timestamp: &str, nonce: &str, signature: &str) -> bool {
        self.verify_webhook_signature_at(timestamp, nonce, signature, OffsetDateTime::now_utc())
    }

    /// Alias for [`WeixinAdapter::verify_webhook_signature`].
    pub fn verify_signature(&self, timestamp: &str, nonce: &str, signature: &str) -> bool {
        self.verify_webhook_signature(timestamp, nonce, signature)
    }

    /// Verify and parse an XML callback body.
    pub fn verify_and_parse_webhook_xml_at(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
        now: OffsetDateTime,
    ) -> HermesResult<Vec<InboundMessage>> {
        if !self.verify_webhook_signature_at(timestamp, nonce, signature, now) {
            return Err(HermesError::Security(
                "weixin callback signature verification failed".to_owned(),
            ));
        }
        parse_inbound_xml(body)
    }

    /// Verify and parse an XML callback using the current clock.
    pub fn verify_and_parse_webhook_xml(
        &self,
        body: &[u8],
        timestamp: &str,
        nonce: &str,
        signature: &str,
    ) -> HermesResult<Vec<InboundMessage>> {
        self.verify_and_parse_webhook_xml_at(
            body,
            timestamp,
            nonce,
            signature,
            OffsetDateTime::now_utc(),
        )
    }

    /// Parse bounded JSON callbacks used by local relays.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        if let Some(items) = payload.as_array() {
            for item in items {
                if let Some(message) = message_from_value(item) {
                    messages.push(message);
                }
            }
        } else if let Some(message) = message_from_value(payload) {
            messages.push(message);
        }
        Ok(messages)
    }

    /// Alias for [`WeixinAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`WeixinAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`WeixinAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Authorize an inbound Weixin message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(WEIXIN_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{WEIXIN_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(WEIXIN_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(WEIXIN_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(WEIXIN_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(WEIXIN_PLATFORM, sender_id, code)
    }

    /// Send text to a validated Weixin `openid`.
    pub async fn send_message(&self, openid: &str, text: &str) -> HermesResult<()> {
        let openid = validate_weixin_openid(openid)?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "weixin outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, WEIXIN_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "weixin outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        let access_token = match self.config.access_token.as_ref() {
            Some(token) => Zeroizing::new(token.as_str().to_owned()),
            None => self.fetch_access_token(&base).await?,
        };
        let endpoint = build_send_url(&base, access_token.as_str())?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for chunk in &chunks {
            let payload = serde_json::json!({
                "touser": openid,
                "msgtype": "text",
                "text": { "content": chunk.as_str() },
            });
            let response = client
                .post(url.as_str())
                .json(&payload)
                .send()
                .await
                .map_err(|error| {
                    weixin_transport_error(error, &self.config, access_token.as_str())
                })?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_weixin_error(&body, &self.config, access_token.as_str());
                return Err(HermesError::Provider(format!(
                    "weixin message send returned HTTP {status}: {preview}"
                )));
            }
            let body = read_error_body_bounded(response, MAX_APPLICATION_BODY_BYTES).await;
            if let Some(code) = application_error_code(&body, "errcode") {
                return Err(HermesError::Provider(format!(
                    "weixin message send returned application errcode {code}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`WeixinAdapter::send_message`].
    pub async fn send_text(&self, openid: &str, text: &str) -> HermesResult<()> {
        self.send_message(openid, text).await
    }

    /// Exchange app credentials for an Official Account access token.
    async fn fetch_access_token(&self, base: &str) -> HermesResult<Zeroizing<String>> {
        let endpoint = build_token_url(base, &self.config.app_id, self.config.app_secret.as_str())?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let empty_token = Zeroizing::new(String::new());
        let response =
            client.get(url.as_str()).send().await.map_err(|error| {
                weixin_transport_error(error, &self.config, empty_token.as_str())
            })?;
        let status = response.status();
        let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
        if !status.is_success() {
            let preview = scrub_weixin_error(&body, &self.config, empty_token.as_str());
            return Err(HermesError::Provider(format!(
                "weixin access token returned HTTP {status}: {preview}"
            )));
        }
        let parsed = serde_json::from_str::<Value>(&body).map_err(|_| {
            HermesError::Provider("weixin access token response was not valid JSON".to_owned())
        })?;
        if parsed
            .get("errcode")
            .and_then(Value::as_i64)
            .is_some_and(|code| code != 0)
        {
            return Err(HermesError::Provider(
                "weixin access token request was rejected".to_owned(),
            ));
        }
        let token = parsed
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Provider("weixin access token response omitted the token".to_owned())
            })?;
        let token = validate_header_secret("weixin access token", token)?;
        Ok(Zeroizing::new(token))
    }
}

impl fmt::Debug for WeixinAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeixinAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for WeixinAdapter {
    fn platform(&self) -> &str {
        WEIXIN_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, WEIXIN_PLATFORM)?;
        validate_weixin_openid(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Parse an inbound message from a bounded JSON callback object.
fn message_from_value(payload: &Value) -> Option<InboundMessage> {
    let message_type = payload
        .get("MsgType")
        .or_else(|| payload.get("msg_type"))
        .and_then(Value::as_str)?;
    let sender = payload
        .get("FromUserName")
        .or_else(|| payload.get("from_user_name"))
        .or_else(|| payload.get("openid"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_weixin_openid(raw).ok())?;
    let account = payload
        .get("ToUserName")
        .or_else(|| payload.get("to_user_name"))
        .or_else(|| payload.get("account_id"))
        .and_then(Value::as_str)
        .and_then(|raw| validate_weixin_account_id(raw).ok())?;
    let text = match message_type {
        "text" => payload.get("Content").or_else(|| payload.get("content")),
        "event" => payload.get("EventKey").or_else(|| payload.get("event_key")),
        _ => None,
    }
    .and_then(Value::as_str)
    .map(str::trim)
    .filter(|value| !value.is_empty())?;
    let timestamp = payload
        .get("CreateTime")
        .or_else(|| payload.get("create_time"))
        .and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
        })
        .and_then(|value| OffsetDateTime::from_unix_timestamp(value).ok())
        .unwrap_or_else(OffsetDateTime::now_utc);
    Some(InboundMessage {
        platform: WEIXIN_PLATFORM.to_owned(),
        channel_id: account.to_owned(),
        sender_id: sender.to_owned(),
        text: text.to_owned(),
        timestamp,
    })
}

/// Build the access-token endpoint below a validated base.
fn build_token_url(api_base: &str, app_id: &str, app_secret: &str) -> HermesResult<Url> {
    let mut url = build_path_url(api_base, &["cgi-bin", "token"])?;
    url.query_pairs_mut()
        .append_pair("grant_type", "client_credential")
        .append_pair("appid", app_id)
        .append_pair("secret", app_secret);
    Ok(url)
}

/// Build the custom-message endpoint with an access token query parameter.
fn build_send_url(api_base: &str, access_token: &str) -> HermesResult<Url> {
    let mut url = build_path_url(api_base, &["cgi-bin", "message", "custom", "send"])?;
    url.query_pairs_mut()
        .append_pair("access_token", access_token);
    Ok(url)
}

/// Append a fixed path below a validated base URL.
fn build_path_url(api_base: &str, path: &[&str]) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "weixin API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "weixin API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(path);
    drop(segments);
    Ok(url)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn weixin_transport_error(
    error: reqwest::Error,
    config: &WeixinConfig,
    access_token: &str,
) -> HermesError {
    let detail = scrub_weixin_error(&error.without_url().to_string(), config, access_token);
    HermesError::Provider(format!("weixin transport failure: {detail}"))
}

/// Scrub app and callback credentials from a bounded error preview.
fn scrub_weixin_error(raw: &str, config: &WeixinConfig, access_token: &str) -> String {
    let mut stripped = raw.to_owned();
    for secret in [
        config.app_secret.as_str(),
        config.callback_token.as_str(),
        access_token,
    ] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
        }
    }
    scrub_error_preview(&stripped, "")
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
    fn default_adapter() -> WeixinAdapter {
        let config = WeixinConfig::new(
            "wx_test_app",
            test_secret("app-secret"),
            test_secret("callback"),
        )
        .unwrap();
        WeixinAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter with a pre-acquired access token.
    fn loopback_adapter(server: &MockServer) -> WeixinAdapter {
        let config = WeixinConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "wx_test_app",
            test_secret("app-secret"),
            test_secret("callback"),
            true,
        )
        .unwrap()
        .with_access_token(test_secret("access"))
        .unwrap();
        WeixinAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Generate a signature for tests without exposing production internals.
    fn signature_for(adapter: &WeixinAdapter, timestamp: &str, nonce: &str) -> String {
        callback_signature(adapter.config.callback_token.as_str(), timestamp, nonce)
    }

    #[test]
    fn sha1_and_callback_signatures_are_stable() {
        assert_eq!(
            hex::encode(sha1_digest(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        let signature = callback_signature("token", "1700000000", "nonce");
        let mut parts = ["token", "1700000000", "nonce"];
        parts.sort_unstable();
        assert_eq!(
            signature,
            hex::encode(sha1_digest(parts.concat().as_bytes()))
        );
        assert_eq!(signature.len(), 40);
    }

    #[test]
    fn openids_and_accounts_reject_path_and_control_injection() {
        assert_eq!(validate_weixin_openid(" openid_1 ").unwrap(), "openid_1");
        assert_eq!(
            validate_weixin_account_id("gh_abc123").unwrap(),
            "gh_abc123"
        );
        let oversized = "a".repeat(WEIXIN_MAX_ID_BYTES + 1);
        for bad in [
            "",
            "   ",
            "../openid",
            "openid/1",
            "openid 1",
            "openid\n1",
            "openid?x=1",
            "openid#frag",
            oversized.as_str(),
        ] {
            assert!(
                validate_weixin_openid(bad).is_err(),
                "openid accepted: {bad:?}"
            );
            assert!(
                validate_weixin_account_id(bad).is_err(),
                "account accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn config_refuses_private_urls_and_redacts_all_secrets() {
        for bad in [
            "http://api.weixin.qq.com",
            "https://10.0.0.1",
            "https://127.0.0.1",
            "https://169.254.169.254",
            "ftp://api.weixin.qq.com",
            "https://api.weixin.qq.com?token=1",
            "https://api.weixin.qq.com#fragment",
        ] {
            assert!(
                WeixinConfig::new_with_private_access(
                    bad,
                    "wx_test_app",
                    test_secret("app-secret"),
                    test_secret("callback"),
                    false,
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let app_secret = test_secret("app-secret");
        let callback = test_secret("callback");
        let access = test_secret("access");
        let config = WeixinConfig::new("wx_test_app", &app_secret, &callback)
            .unwrap()
            .with_access_token(&access)
            .unwrap();
        let rendered = format!("{config:?}");
        for secret in [&app_secret, &callback, &access] {
            assert!(!rendered.contains(secret), "secret leaked: {rendered}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let adapter = WeixinAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&app_secret), "{rendered}");
        assert!(!rendered.contains(&access), "{rendered}");
        assert!(
            WeixinConfig::new("wx_test_app", "bad\r\nsecret", test_secret("callback")).is_err()
        );
    }

    #[test]
    fn signatures_accept_fresh_and_reject_tampered_or_stale() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "nonce-1";
        let signature = signature_for(&adapter, &timestamp, nonce);
        assert!(adapter.verify_webhook_signature_at(&timestamp, nonce, &signature, now));
        assert!(adapter.verify_webhook_signature_at(
            &timestamp,
            nonce,
            &format!(" {signature} "),
            now
        ));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, "", now));
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, &signature.repeat(8), now));
        let first = signature.as_bytes()[0];
        let replacement = if first == b'0' { '1' } else { '0' };
        let tampered = format!("{replacement}{}", &signature[1..]);
        assert!(!adapter.verify_webhook_signature_at(&timestamp, nonce, &tampered, now));
        let stale = (now.unix_timestamp() - WEIXIN_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature = signature_for(&adapter, &stale, nonce);
        assert!(!adapter.verify_webhook_signature_at(&stale, nonce, &stale_signature, now));
        let future = (now.unix_timestamp() + WEIXIN_MAX_CLOCK_SKEW_SECS + 1).to_string();
        let future_signature = signature_for(&adapter, &future, nonce);
        assert!(!adapter.verify_webhook_signature_at(&future, nonce, &future_signature, now));
    }

    #[test]
    fn xml_parser_rejects_doctype_entities_and_handles_text_and_events() {
        let text = "<xml><ToUserName><![CDATA[gh_abc123]]></ToUserName><FromUserName><![CDATA[openid_1]]></FromUserName><CreateTime>1700000000</CreateTime><MsgType><![CDATA[text]]></MsgType><Content><![CDATA[hello <world> & all]]></Content><MsgId>1</MsgId></xml>";
        let messages = parse_inbound_xml(text.as_bytes()).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, WEIXIN_PLATFORM);
        assert_eq!(messages[0].channel_id, "gh_abc123");
        assert_eq!(messages[0].sender_id, "openid_1");
        assert_eq!(messages[0].text, "hello <world> & all");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);

        let event = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_2</FromUserName><CreateTime>1700000001</CreateTime><MsgType>event</MsgType><EventKey>menu-open</EventKey></xml>";
        let messages = parse_inbound_xml(event.as_bytes()).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].text, "menu-open");

        for unsafe_body in [
            "<!DOCTYPE xml [<!ENTITY xxe SYSTEM \"https://example.invalid/x\">]><xml/>",
            "<xml><!ENTITY xxe SYSTEM \"file:///tmp/x\"><Content>x</Content></xml>",
        ] {
            assert!(
                parse_inbound_xml(unsafe_body.as_bytes()).is_err(),
                "unsafe XML accepted: {unsafe_body}"
            );
        }
        assert_eq!(
            parse_inbound_xml(
                b"<xml><FromUserName>../bad</FromUserName><ToUserName>gh_abc</ToUserName><MsgType>text</MsgType><Content>x</Content></xml>"
            )
            .unwrap()
            .len(),
            0
        );
        assert!(parse_inbound_xml(&vec![b'x'; WEIXIN_MAX_WEBHOOK_BYTES + 1]).is_err());
        assert!(parse_inbound_xml(&[0xFF, 0xFE]).is_err());
    }

    #[test]
    fn verified_xml_requires_signature_and_clock_window() {
        let adapter = default_adapter();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let nonce = "nonce-1";
        let signature = signature_for(&adapter, &timestamp, nonce);
        let body = "<xml><ToUserName>gh_abc123</ToUserName><FromUserName>openid_1</FromUserName><CreateTime>1700000000</CreateTime><MsgType>text</MsgType><Content>hello</Content></xml>";
        let messages = adapter
            .verify_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, &signature, now)
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, "openid_1");
        assert!(
            adapter
                .verify_and_parse_webhook_xml_at(body.as_bytes(), &timestamp, nonce, "", now)
                .is_err()
        );
        assert!(
            adapter
                .verify_and_parse_webhook_xml_at(
                    body.as_bytes(),
                    &timestamp,
                    nonce,
                    &signature,
                    now - time::Duration::seconds(WEIXIN_MAX_CLOCK_SKEW_SECS + 1)
                )
                .is_err()
        );
    }

    #[test]
    fn json_callback_parser_skips_malformed_events() {
        let adapter = default_adapter();
        let payload = serde_json::json!([
            {
                "ToUserName": "gh_abc123",
                "FromUserName": "openid_1",
                "CreateTime": 1_700_000_000,
                "MsgType": "text",
                "Content": "hello"
            },
            {
                "ToUserName": "gh_abc123",
                "FromUserName": "../bad",
                "MsgType": "text",
                "Content": "bad"
            },
            {
                "ToUserName": "gh_abc123",
                "FromUserName": "openid_2",
                "MsgType": "text",
                "Content": "  "
            }
        ]);
        let messages = adapter.parse_webhook_events(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, "openid_1");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(
            adapter
                .parse_inbound_messages(&serde_json::json!({ "MsgType": "image" }))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn pairing_gate_rejects_then_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(WEIXIN_PLATFORM, "gh_abc123", "openid_1", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("openid_1", &code).unwrap();
        assert!(adapter.is_authorized("openid_1"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("openid_2", &code).is_err());
        let foreign = InboundMessage::new("other", "gh_abc123", "openid_1", "hello");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        for target in ["", " ", "../openid", "openid/1", "openid?x=1"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut message = OutboundMessage::new(WEIXIN_PLATFORM, "openid_1", "hello");
        message
            .media
            .push("https://example.com/chart.png".to_owned());
        let error = adapter.send(message).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(server.captured().len(), 0);
    }

    #[tokio::test]
    async fn send_chunks_utf8_text_with_preacquired_token() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = format!(
            "{}{}",
            "a".repeat(WEIXIN_MAX_MESSAGE_CHARS - 1),
            "é".repeat(2)
        );
        adapter.send_message("openid_1", &text).await.unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/cgi-bin/message/custom/send");
            assert_eq!(call.body["touser"], "openid_1");
            assert_eq!(call.body["msgtype"], "text");
        }
        let joined: String = calls
            .iter()
            .map(|call| call.body["text"]["content"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn send_fails_closed_on_nonzero_errcode_and_accepts_zero() {
        let server = MockServer::spawn_with_body(
            StatusCode::OK,
            r#"{"errcode":40003,"errmsg":"invalid openid"}"#,
        )
        .await;
        let adapter = loopback_adapter(&server);
        let error = adapter.send_message("openid_1", "hello").await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert!(error.to_string().contains("40003"), "{error}");
        assert_eq!(server.captured().len(), 1);

        let server =
            MockServer::spawn_with_body(StatusCode::OK, r#"{"errcode":0,"errmsg":"ok"}"#).await;
        let adapter = loopback_adapter(&server);
        adapter.send_message("openid_1", "hello").await.unwrap();
        assert_eq!(server.captured().len(), 1);
    }

    #[test]
    fn endpoints_preserve_paths_and_escape_query_secrets() {
        let token = build_token_url("https://example.org/gateway/", "wx_app", "sec+/=").unwrap();
        assert_eq!(token.path(), "/gateway/cgi-bin/token");
        let pairs: std::collections::HashMap<_, _> = token.query_pairs().into_owned().collect();
        assert_eq!(
            pairs.get("grant_type").map(String::as_str),
            Some("client_credential")
        );
        assert_eq!(pairs.get("appid").map(String::as_str), Some("wx_app"));
        assert_eq!(pairs.get("secret").map(String::as_str), Some("sec+/="));
        let send = build_send_url("https://example.org/gateway/", "tok+/=").unwrap();
        assert_eq!(send.path(), "/gateway/cgi-bin/message/custom/send");
        let pairs: std::collections::HashMap<_, _> = send.query_pairs().into_owned().collect();
        assert_eq!(
            pairs.get("access_token").map(String::as_str),
            Some("tok+/=")
        );
    }
}
