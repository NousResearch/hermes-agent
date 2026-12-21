//! Home Assistant REST, Notify, and Assist bridge adapter.
//!
//! [`HomeAssistantAdapter`] calls a self-hosted Home Assistant instance:
//!
//! - webhook secrets are compared with [`Redactor::constant_time_eq`];
//! - `domain.service`, `entity_id`, and notify targets must match
//!   `^[a-z0-9_]+\.[a-z0-9_]+$`, rejecting path traversal, URL delimiters,
//!   uppercase aliases, and extra dots;
//! - the Home Assistant base URL is SSRF-validated, resolved, and
//!   address-pinned with redirects disabled;
//! - the long-lived access token is held in [`Zeroizing`] and never rendered by
//!   [`Debug`];
//! - notification and Assist request text is split on UTF-8 boundaries;
//! - inbound senders are admitted only through a [`PairingGate`].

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
    resolve_and_validate, sanitize_url_error, scrub_error_preview, scrub_url_for_debug,
    validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const HOME_ASSISTANT_PLATFORM: &str = "home_assistant";

/// Maximum UTF-8 characters per notification chunk.
pub const HOME_ASSISTANT_MAX_MESSAGE_CHARS: usize = 4_096;

/// Maximum service, entity, or notify identifier segment length, in bytes.
pub const HOME_ASSISTANT_MAX_ID_SEGMENT_BYTES: usize = 64;

/// Maximum webhook secret length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum Assist response body size, in bytes.
const MAX_ASSIST_RESPONSE_BYTES: usize = 64 * 1024;

/// Configuration for the Home Assistant adapter.
///
/// The long-lived access token and webhook secret are held in [`Zeroizing`]
/// buffers and omitted from [`Debug`] output.
#[derive(Clone)]
pub struct HomeAssistantConfig {
    /// Validated base URL without a trailing slash.
    api_base: String,
    /// Long-lived bearer access token.
    access_token: Zeroizing<String>,
    /// Webhook verification secret.
    webhook_secret: Zeroizing<String>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl HomeAssistantConfig {
    /// Construct a production configuration.
    pub fn new(
        api_base: impl Into<String>,
        access_token: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(api_base, access_token, webhook_secret, false)
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        access_token: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let access_token = Zeroizing::new(validate_header_secret(
            "home assistant access token",
            access_token.as_ref(),
        )?);
        let webhook_secret = Zeroizing::new(validate_webhook_secret(webhook_secret.as_ref())?);
        Ok(Self {
            api_base,
            access_token,
            webhook_secret,
            allow_private,
        })
    }

    /// Replace the base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every request re-validate the stored URL, so
    /// clearing this flag fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether both credentials are populated.
    pub fn has_credentials(&self) -> bool {
        !self.access_token.is_empty() && !self.webhook_secret.is_empty()
    }
}

impl fmt::Debug for HomeAssistantConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HomeAssistantConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("access_token", &"[REDACTED]")
            .field("webhook_secret", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Home Assistant base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "home assistant base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "home assistant base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "home assistant base URL must not contain a query or fragment".to_owned(),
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
            "home assistant base URL must use HTTPS (or loopback HTTP when private access is allowed)"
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

/// Validate the webhook verification secret.
fn validate_webhook_secret(raw: &str) -> HermesResult<String> {
    validate_identity_field("home assistant webhook secret", raw, MAX_SECRET_CHARS)?;
    Ok(raw.trim().to_owned())
}

/// Validate a `domain.service` target with the strict Home Assistant grammar.
///
/// Both segments must be non-empty, at most 64 bytes, and contain only
/// lowercase ASCII letters, digits, and underscores. Slashes, backslashes,
/// percent escapes, URL delimiters, uppercase text, and extra dots are
/// rejected.
pub fn validate_home_assistant_service(raw: &str) -> HermesResult<&str> {
    validate_domain_object("home assistant service", raw)
}

/// Validate a Home Assistant `entity_id`.
pub fn validate_home_assistant_entity_id(raw: &str) -> HermesResult<&str> {
    validate_domain_object("home assistant entity id", raw)
}

/// Validate a Home Assistant notify target (`notify.mobile_app_*`).
pub fn validate_home_assistant_notify_target(raw: &str) -> HermesResult<&str> {
    validate_domain_object("home assistant notify target", raw)
}

/// Validate a `domain.object_id` pair.
fn validate_domain_object<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.len()
        > HOME_ASSISTANT_MAX_ID_SEGMENT_BYTES
            .saturating_mul(2)
            .saturating_add(1)
    {
        return Err(HermesError::Validation(format!("{kind} is too long")));
    }
    let Some((domain, object)) = trimmed.split_once('.') else {
        return Err(HermesError::Validation(format!(
            "{kind} must match '<domain>.<object>'"
        )));
    };
    if object.contains('.') {
        return Err(HermesError::Validation(format!(
            "{kind} must contain exactly one '.'"
        )));
    }
    validate_id_segment(kind, "domain", domain)?;
    validate_id_segment(kind, "object", object)?;
    Ok(trimmed)
}

/// Validate one lowercase Home Assistant identifier segment.
fn validate_id_segment<'a>(kind: &str, label: &str, segment: &'a str) -> HermesResult<&'a str> {
    if segment.is_empty() || segment.len() > HOME_ASSISTANT_MAX_ID_SEGMENT_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} {label} segment must be 1 to {HOME_ASSISTANT_MAX_ID_SEGMENT_BYTES} bytes"
        )));
    }
    if !segment
        .bytes()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return Err(HermesError::Validation(format!(
            "{kind} {label} segment must contain only lowercase ASCII letters, digits, or '_'"
        )));
    }
    Ok(segment)
}

/// Home Assistant adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct HomeAssistantAdapter {
    /// Validated configuration.
    config: HomeAssistantConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
}

impl HomeAssistantAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(
        mut config: HomeAssistantConfig,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.access_token = Zeroizing::new(validate_header_secret(
            "home assistant access token",
            config.access_token.as_str(),
        )?);
        config.webhook_secret =
            Zeroizing::new(validate_webhook_secret(config.webhook_secret.as_str())?);
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &HomeAssistantConfig {
        &self.config
    }

    /// Verify a webhook secret in constant time.
    ///
    /// A `Bearer ` prefix is accepted for convenience. An empty configured or
    /// supplied secret, or any mismatch, returns `false`.
    pub fn verify_webhook_secret(&self, supplied: &str) -> bool {
        let supplied = supplied.trim();
        let supplied = supplied
            .strip_prefix("Bearer ")
            .or_else(|| supplied.strip_prefix("bearer "))
            .unwrap_or(supplied);
        !supplied.is_empty()
            && !self.config.webhook_secret.is_empty()
            && Redactor::constant_time_eq(
                supplied.as_bytes(),
                self.config.webhook_secret.as_str().as_bytes(),
            )
    }

    /// Alias for [`HomeAssistantAdapter::verify_webhook_secret`].
    pub fn verify_webhook(&self, supplied: &str) -> bool {
        self.verify_webhook_secret(supplied)
    }

    /// Alias for [`HomeAssistantAdapter::verify_webhook_secret`].
    pub fn verify_signature(&self, supplied: &str) -> bool {
        self.verify_webhook_secret(supplied)
    }

    /// Parse bounded JSON webhook events from local relays.
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        if let Some(items) = payload.as_array() {
            for item in items {
                Self::parse_one_event(item, &mut messages);
            }
        } else {
            Self::parse_one_event(payload, &mut messages);
        }
        Ok(messages)
    }

    /// Alias for [`HomeAssistantAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one webhook event, skipping malformed payloads.
    fn parse_one_event(payload: &Value, messages: &mut Vec<InboundMessage>) {
        let event = payload.get("event").unwrap_or(payload);
        let sender = event
            .get("sender_id")
            .or_else(|| event.get("sender"))
            .or_else(|| event.pointer("/source/user_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| {
                !value.is_empty()
                    && value.len() <= HOME_ASSISTANT_MAX_ID_SEGMENT_BYTES
                    && !value.chars().any(char::is_control)
                    && value.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.')
                    })
                    && !value.contains("..")
                    && !value.starts_with('.')
                    && !value.ends_with('.')
            });
        let target = event
            .get("target")
            .or_else(|| event.get("channel_id"))
            .or_else(|| event.get("service"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_home_assistant_notify_target(raw).ok());
        let text = event
            .get("text")
            .or_else(|| event.get("message"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let (Some(sender), Some(target), Some(text)) = (sender, target, text) else {
            return;
        };
        messages.push(InboundMessage {
            platform: HOME_ASSISTANT_PLATFORM.to_owned(),
            channel_id: target.to_owned(),
            sender_id: sender.to_owned(),
            text: text.to_owned(),
            timestamp: home_assistant_timestamp(event.get("timestamp")),
        });
    }

    /// Alias for [`HomeAssistantAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`HomeAssistantAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Authorize an inbound Home Assistant event through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(HOME_ASSISTANT_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{HOME_ASSISTANT_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(HOME_ASSISTANT_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(HOME_ASSISTANT_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(HOME_ASSISTANT_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(HOME_ASSISTANT_PLATFORM, sender_id, code)
    }

    /// Send a notification through a validated `domain.service` target.
    pub async fn send_notification(&self, service: &str, text: &str) -> HermesResult<()> {
        let service = validate_home_assistant_notify_target(service)?;
        let Some((domain, name)) = service.split_once('.') else {
            return Err(HermesError::Validation(
                "home assistant notify target must contain a domain and service".to_owned(),
            ));
        };
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "home assistant outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, HOME_ASSISTANT_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "home assistant outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        let endpoint = build_service_url(&base, domain, name)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = bearer_header(self.config.access_token.as_str())?;
        for chunk in &chunks {
            let payload = serde_json::json!({ "message": chunk.as_str() });
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, authorization.clone())
                .json(&payload)
                .send()
                .await
                .map_err(|error| home_assistant_transport_error(error, &self.config))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_home_assistant_error(&body, &self.config);
                return Err(HermesError::Provider(format!(
                    "home assistant service call returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`HomeAssistantAdapter::send_notification`].
    pub async fn send_message(&self, service: &str, text: &str) -> HermesResult<()> {
        self.send_notification(service, text).await
    }

    /// Alias for [`HomeAssistantAdapter::send_notification`].
    pub async fn send_text(&self, service: &str, text: &str) -> HermesResult<()> {
        self.send_notification(service, text).await
    }

    /// Send a text conversation turn to Home Assistant Assist.
    ///
    /// Long text is split into bounded UTF-8 chunks; the final nonempty speech
    /// response is returned when the API provides one.
    pub async fn assist(
        &self,
        text: &str,
        conversation_id: Option<&str>,
    ) -> HermesResult<Option<String>> {
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "home assistant assist text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(None);
        }
        if let Some(conversation_id) = conversation_id
            && (conversation_id.trim().is_empty()
                || conversation_id.len() > HOME_ASSISTANT_MAX_ID_SEGMENT_BYTES
                || conversation_id.chars().any(char::is_control))
        {
            return Err(HermesError::Validation(
                "home assistant conversation id is invalid".to_owned(),
            ));
        }
        let chunks = chunk_platform_text(text, HOME_ASSISTANT_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "home assistant assist text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        let endpoint = build_assist_url(&base)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = bearer_header(self.config.access_token.as_str())?;
        let mut speech = None;
        for chunk in &chunks {
            let mut payload = serde_json::Map::new();
            payload.insert("text".to_owned(), Value::String(chunk.clone()));
            payload.insert("language".to_owned(), Value::String("en".to_owned()));
            if let Some(conversation_id) = conversation_id {
                payload.insert(
                    "conversation_id".to_owned(),
                    Value::String(conversation_id.to_owned()),
                );
            }
            let payload = Value::Object(payload);
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, authorization.clone())
                .json(&payload)
                .send()
                .await
                .map_err(|error| home_assistant_transport_error(error, &self.config))?;
            let status = response.status();
            let body = read_error_body_bounded(response, MAX_ASSIST_RESPONSE_BYTES).await;
            if !status.is_success() {
                let preview = scrub_home_assistant_error(&body, &self.config);
                return Err(HermesError::Provider(format!(
                    "home assistant assist returned HTTP {status}: {preview}"
                )));
            }
            let parsed = serde_json::from_str::<Value>(&body).map_err(|_| {
                HermesError::Provider(
                    "home assistant assist response was not valid JSON".to_owned(),
                )
            })?;
            if let Some(value) = parsed
                .pointer("/response/speech/plain/speech")
                .or_else(|| parsed.pointer("/speech/plain/speech"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
            {
                speech = Some(value.to_owned());
            }
        }
        Ok(speech)
    }
}

impl fmt::Debug for HomeAssistantAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HomeAssistantAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for HomeAssistantAdapter {
    fn platform(&self) -> &str {
        HOME_ASSISTANT_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, HOME_ASSISTANT_PLATFORM)?;
        validate_home_assistant_notify_target(&msg.channel_id)?;
        self.send_notification(&msg.channel_id, &msg.text).await
    }
}

/// Build a service-call endpoint below a validated base.
fn build_service_url(api_base: &str, domain: &str, service: &str) -> HermesResult<Url> {
    let domain = validate_id_segment("home assistant service", "domain", domain)?;
    let service = validate_id_segment("home assistant service", "object", service)?;
    build_path_url(api_base, &["api", "services", domain, service])
}

/// Build the Assist conversation endpoint below a validated base.
fn build_assist_url(api_base: &str) -> HermesResult<Url> {
    build_path_url(api_base, &["api", "conversation", "process"])
}

/// Append a fixed path below a validated base URL.
fn build_path_url(api_base: &str, path: &[&str]) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "home assistant base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "home assistant base URL cannot be a base".to_owned(),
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
        HermesError::Validation(
            "home assistant access token is not valid HTTP header text".to_owned(),
        )
    })?;
    header.set_sensitive(true);
    Ok(header)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn home_assistant_transport_error(
    error: reqwest::Error,
    config: &HomeAssistantConfig,
) -> HermesError {
    let detail = scrub_home_assistant_error(&error.without_url().to_string(), config);
    HermesError::Provider(format!("home assistant transport failure: {detail}"))
}

/// Scrub the access token and webhook secret from a bounded error preview.
fn scrub_home_assistant_error(raw: &str, config: &HomeAssistantConfig) -> String {
    let mut stripped = raw.to_owned();
    for secret in [config.access_token.as_str(), config.webhook_secret.as_str()] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
        }
    }
    scrub_error_preview(&stripped, "")
}

/// Parse a Home Assistant timestamp, falling back to the current clock.
fn home_assistant_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    raw.and_then(|value| {
        value.as_str().and_then(|text| {
            time::OffsetDateTime::parse(text, &time::format_description::well_known::Rfc3339).ok()
        })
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
    fn default_adapter() -> HomeAssistantAdapter {
        let config = HomeAssistantConfig::new(
            "https://ha.example.org",
            test_secret("token"),
            test_secret("webhook"),
        )
        .unwrap();
        HomeAssistantAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter used by outbound delivery tests.
    fn loopback_adapter(server: &MockServer) -> HomeAssistantAdapter {
        let config = HomeAssistantConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_secret("token"),
            test_secret("webhook"),
            true,
        )
        .unwrap();
        HomeAssistantAdapter::new(config, test_secret("pairing")).unwrap()
    }

    #[test]
    fn service_and_entity_grammars_reject_injection() {
        assert_eq!(
            validate_home_assistant_service(" light.turn_on ").unwrap(),
            "light.turn_on"
        );
        assert_eq!(
            validate_home_assistant_entity_id("sensor.entry_1").unwrap(),
            "sensor.entry_1"
        );
        assert_eq!(
            validate_home_assistant_notify_target("notify.mobile_app_phone").unwrap(),
            "notify.mobile_app_phone"
        );
        let long = format!("a.{}", "b".repeat(HOME_ASSISTANT_MAX_ID_SEGMENT_BYTES + 1));
        for bad in [
            "",
            " ",
            "light",
            ".turn_on",
            "light.",
            "light.turn.on",
            "light/turn_on",
            "light..turn_on",
            "../light.turn_on",
            "light.turn_on?x=1",
            "light.turn_on#fragment",
            "light.turn-on",
            "Light.turn_on",
            "light.TURN_ON",
            "light.turn_on%2f..",
            "light.turn_on\\..",
            long.as_str(),
        ] {
            assert!(
                validate_home_assistant_service(bad).is_err(),
                "service accepted: {bad:?}"
            );
            assert!(
                validate_home_assistant_entity_id(bad).is_err(),
                "entity accepted: {bad:?}"
            );
            assert!(
                validate_home_assistant_notify_target(bad).is_err(),
                "notify target accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn config_refuses_private_urls_and_credential_bearing_values() {
        let userinfo = format!("https://{}", ["user:pw", "ha.example.org"].join("@"));
        for bad in [
            "",
            "http://ha.example.org",
            "http://127.0.0.1:8123",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://ha.example.org",
            "https://ha.example.org?token=1",
            "https://ha.example.org#fragment",
            userinfo.as_str(),
        ] {
            assert!(
                HomeAssistantConfig::new_with_private_access(
                    bad,
                    test_secret("token"),
                    test_secret("webhook"),
                    false,
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let config = HomeAssistantConfig::new_with_private_access(
            "http://127.0.0.1:8123/",
            test_secret("token"),
            test_secret("webhook"),
            true,
        )
        .unwrap();
        assert_eq!(config.api_base(), "http://127.0.0.1:8123");
        assert!(config.allows_private_targets());
        assert!(config.has_credentials());
        assert!(
            HomeAssistantAdapter::new(config.with_private_access(false), test_secret("pairing"))
                .is_err()
        );
    }

    #[test]
    fn debug_and_errors_redact_credentials() {
        let token = test_secret("token");
        let webhook = test_secret("webhook");
        let config = HomeAssistantConfig::new("https://ha.example.org", &token, &webhook).unwrap();
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let adapter = HomeAssistantAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        let error = scrub_home_assistant_error(
            &format!("failed with {token} and {webhook}"),
            adapter.config(),
        );
        assert!(!error.contains(&token), "{error}");
        assert!(!error.contains(&webhook), "{error}");
        assert!(
            HomeAssistantConfig::new("https://ha.example.org", "bad\r\ntoken", &webhook).is_err()
        );
        assert!(
            HomeAssistantConfig::new("https://ha.example.org", &token, "bad\nwebhook").is_err()
        );
    }

    #[test]
    fn webhook_secret_verification_is_constant_time_and_fail_closed() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        assert!(adapter.verify_webhook_secret(&secret));
        assert!(adapter.verify_webhook_secret(&format!("  {secret}  ")));
        assert!(adapter.verify_webhook(&format!("Bearer {secret}")));
        assert!(adapter.verify_signature(&secret));
        assert!(!adapter.verify_webhook_secret(""));
        assert!(!adapter.verify_webhook_secret(&format!("{secret}x")));
        assert!(!adapter.verify_webhook_secret(&secret.to_ascii_uppercase()));
    }

    #[test]
    fn inbound_parser_skips_malformed_events() {
        let adapter = default_adapter();
        let payload = serde_json::json!([
            {
                "event": {
                    "sender_id": "user_1",
                    "target": "notify.mobile_app_phone",
                    "text": "hello",
                    "timestamp": "2023-11-14T22:13:20Z"
                }
            },
            {
                "event": {
                    "sender_id": "../bad",
                    "target": "notify.mobile_app_phone",
                    "text": "bad"
                }
            },
            {
                "event": {
                    "sender_id": "user_2",
                    "target": "notify.mobile_app/phone",
                    "text": "bad"
                }
            },
            {
                "event": {
                    "sender_id": "user_3",
                    "target": "notify.mobile_app_phone",
                    "text": " "
                }
            }
        ]);
        let messages = adapter.parse_webhook_events(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, HOME_ASSISTANT_PLATFORM);
        assert_eq!(messages[0].sender_id, "user_1");
        assert_eq!(messages[0].channel_id, "notify.mobile_app_phone");
        assert_eq!(messages[0].text, "hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
        assert_eq!(
            adapter
                .parse_inbound_messages(&serde_json::json!({ "event": {} }))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn pairing_gate_rejects_then_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(
            HOME_ASSISTANT_PLATFORM,
            "notify.mobile_app_phone",
            "user_1",
            "hello",
        );
        assert!(adapter.authorize_inbound(&message).is_err());
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("user_1", &code).unwrap();
        assert!(adapter.is_authorized("user_1"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("user_2", &code).is_err());
        let foreign = InboundMessage::new("other", "notify.mobile_app_phone", "user_1", "hello");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        for target in [
            "",
            "notify",
            "../notify.mobile_app_phone",
            "notify.mobile_app_phone/1",
            "notify.mobile_app_phone?x=1",
            "notify.Mobile_App_Phone",
        ] {
            assert!(
                adapter.send_notification(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut message =
            OutboundMessage::new(HOME_ASSISTANT_PLATFORM, "notify.mobile_app_phone", "hello");
        message
            .media
            .push("https://example.com/chart.png".to_owned());
        let error = adapter.send(message).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(server.captured().len(), 0);
    }

    #[tokio::test]
    async fn notifications_chunk_utf8_text_and_bearer_auth() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = format!(
            "{}{}",
            "a".repeat(HOME_ASSISTANT_MAX_MESSAGE_CHARS - 1),
            "é".repeat(2)
        );
        adapter
            .send_notification("notify.mobile_app_phone", &text)
            .await
            .unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        let expected = format!("Bearer {}", test_secret("token"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/api/services/notify/mobile_app_phone");
            assert_eq!(call.authorization.as_deref(), Some(expected.as_str()));
            assert!(call.body["message"].is_string());
        }
        let joined: String = calls
            .iter()
            .map(|call| call.body["message"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn assist_rejects_empty_text_and_invalid_conversation_id() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        assert_eq!(adapter.assist("   ", None).await.unwrap(), None);
        assert!(adapter.assist("hello", Some("")).await.is_err());
        assert!(
            adapter
                .assist("hello", Some("bad\nconversation"))
                .await
                .is_err()
        );
        assert_eq!(server.captured().len(), 0);
    }

    #[test]
    fn service_and_assist_endpoints_preserve_base_paths() {
        let service =
            build_service_url("https://example.org/ha/", "notify", "mobile_app_phone").unwrap();
        assert_eq!(service.path(), "/ha/api/services/notify/mobile_app_phone");
        let assist = build_assist_url("https://example.org/ha/").unwrap();
        assert_eq!(assist.path(), "/ha/api/conversation/process");
        assert!(build_service_url("https://example.org", "../bad", "notify").is_err());
        assert!(build_service_url("https://example.org", "notify", "../bad").is_err());
    }
}
