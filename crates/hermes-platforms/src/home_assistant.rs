//! Home Assistant REST, Notify, and Assist bridge adapter.
//!
//! [`HomeAssistantAdapter`] calls a self-hosted Home Assistant instance:
//!
//! - webhook secrets are compared with [`Redactor::constant_time_eq`], and
//!   timestamped HMAC-SHA256 webhook signatures are additionally bounded to
//!   [`HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS`] seconds of clock skew and a TTL
//!   replay cache;
//! - `domain.service`, `entity_id`, and notify targets must match
//!   `^[a-z0-9_]+\.[a-z0-9_]+$`, rejecting path traversal, URL delimiters,
//!   uppercase aliases, and extra dots; notify targets and outbound sends
//!   are restricted to the `notify` domain so only notification services
//!   can ever be invoked;
//! - inbound payloads are bounded in event count and text size;
//! - the Home Assistant base URL is SSRF-validated, resolved, and
//!   address-pinned with redirects disabled;
//! - the long-lived access token is held in [`Zeroizing`] and never rendered by
//!   [`Debug`];
//! - notification and Assist request text is split on UTF-8 boundaries;
//! - inbound senders are admitted only through a [`PairingGate`].

use std::fmt;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use serde_json::Value;
use sha2::{Digest, Sha256};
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

/// Maximum accepted webhook clock skew, in seconds.
pub const HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS: i64 = 300;

/// Maximum webhook secret length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum signature-header length, in characters.
const MAX_SIGNATURE_CHARS: usize = 512;

/// Replay-cache entry lifetime, in seconds: twice the maximum clock skew.
const REPLAY_TTL_SECS: i64 = HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS * 2;

/// Maximum replay-cache entries before the oldest are evicted.
const MAX_REPLAY_CACHE_ENTRIES: usize = 4_096;

/// Maximum number of events parsed from one inbound payload.
const MAX_INBOUND_EVENTS: usize = 256;

/// Maximum accepted text length of one inbound event, in bytes.
const MAX_INBOUND_TEXT_BYTES: usize = 64 * 1024;

/// Home Assistant webhook HMAC-SHA256 hasher.
type HmacSha256 = Hmac<Sha256>;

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
///
/// The domain must be exactly `notify`, so callers and inbound webhooks can
/// only ever invoke `notify.<service>` targets; destructive or arbitrary
/// services such as `homeassistant.stop`, `script.run`, or
/// `shell_command.exec` are rejected.
pub fn validate_home_assistant_notify_target(raw: &str) -> HermesResult<&str> {
    let validated = validate_domain_object("home assistant notify target", raw)?;
    if !validated.starts_with("notify.") {
        return Err(HermesError::Validation(
            "home assistant notify target must use the 'notify' domain".to_owned(),
        ));
    }
    Ok(validated)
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

/// Parse a webhook timestamp expressed in seconds or milliseconds.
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

/// Whether a webhook timestamp is inside the bounded window around `now`.
fn timestamp_is_fresh(raw: &str, now: OffsetDateTime) -> bool {
    let Some(seconds) = parse_timestamp_secs(raw) else {
        return false;
    };
    let difference = (seconds - now.unix_timestamp()).unsigned_abs();
    difference <= u64::try_from(HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS).unwrap_or(u64::MAX)
}

/// One recorded webhook replay-cache entry.
struct ReplayCacheEntry {
    /// SHA-256 digest of one verified `(timestamp, body, signature)` tuple.
    digest: [u8; 32],
    /// Unix second after which the entry expires.
    expires_at: i64,
}

/// Bounded, TTL-evicting replay cache for cryptographically verified
/// Home Assistant webhooks.
///
/// Entries are recorded only after HMAC verification succeeds, so invalid
/// attacker signatures cannot fill the cache. The cache is shared through
/// an [`Arc`] so [`HomeAssistantAdapter`] stays [`Clone`], and it is bounded
/// to [`MAX_REPLAY_CACHE_ENTRIES`] entries with a [`REPLAY_TTL_SECS`]
/// lifetime, evicting the oldest entries when full.
#[derive(Clone)]
struct ReplayCache {
    entries: Arc<Mutex<Vec<ReplayCacheEntry>>>,
    ttl_secs: i64,
    max_entries: usize,
}

impl ReplayCache {
    /// Construct an empty cache with the supplied TTL and entry cap.
    fn new(ttl_secs: i64, max_entries: usize) -> Self {
        Self {
            entries: Arc::new(Mutex::new(Vec::new())),
            ttl_secs,
            max_entries,
        }
    }

    /// Whether a verified webhook tuple is fresh, recording it when it is.
    ///
    /// Returns `false` when the exact tuple was recorded previously and has
    /// not yet expired. Expired entries are pruned on every check and the
    /// oldest entries are evicted when the cap is reached; lock poisoning is
    /// recovered from the same way the pairing gate recovers.
    fn check_and_record(
        &self,
        timestamp: &str,
        body: &[u8],
        signature: &[u8],
        now: OffsetDateTime,
    ) -> bool {
        let digest = replay_digest(timestamp, body, signature);
        let now_secs = now.unix_timestamp();
        let mut entries = match self.entries.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        entries.retain(|entry| entry.expires_at > now_secs);
        let replayed = entries.iter().any(|entry| entry.digest == digest);
        if !replayed {
            entries.push(ReplayCacheEntry {
                digest,
                expires_at: now_secs.saturating_add(self.ttl_secs),
            });
            let overflow = entries.len().saturating_sub(self.max_entries);
            entries.drain(..overflow);
        }
        !replayed
    }
}

/// Digest a verified `(timestamp, body, signature)` tuple for replay
/// recording, framing the fields so distinct tuples cannot collide.
fn replay_digest(timestamp: &str, body: &[u8], signature: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(timestamp.as_bytes());
    hasher.update(b"\0");
    let body_len = body.len().to_string();
    hasher.update(body_len.as_bytes());
    hasher.update(b"\0");
    hasher.update(body);
    hasher.update(signature);
    let digest = hasher.finalize();
    let mut output = [0_u8; 32];
    output.copy_from_slice(digest.as_slice());
    output
}

/// Home Assistant adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct HomeAssistantAdapter {
    /// Validated configuration.
    config: HomeAssistantConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    /// Replay cache shared with every clone of this adapter.
    replay_cache: ReplayCache,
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
            replay_cache: ReplayCache::new(REPLAY_TTL_SECS, MAX_REPLAY_CACHE_ENTRIES),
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
    ///
    /// # Security
    ///
    /// This comparison proves only that the caller knows the shared secret:
    /// on its own it provides neither message integrity nor replay
    /// protection. It is safe only when the webhook endpoint is reachable
    /// exclusively over an isolated network (a host-local bridge or private
    /// VLAN) or is terminated with TLS before the Home Assistant origin, and
    /// the secret must never be shared with untrusted parties. Pair it with
    /// [`HomeAssistantAdapter::verify_webhook_hmac`] for timestamped,
    /// replay-resistant verification of a request body.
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

    /// Verify a timestamped HMAC-SHA256 webhook signature over
    /// `timestamp + body` at a known clock.
    ///
    /// The signature is compared in constant time, the timestamp must be
    /// within [`HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS`] of `now`, and the
    /// verified tuple is recorded in the replay cache, so replaying the
    /// exact same webhook a second time is rejected.
    pub fn verify_webhook_hmac_at(
        &self,
        timestamp: &str,
        body: &[u8],
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        let signature = signature.trim();
        if signature.is_empty() || signature.len() > MAX_SIGNATURE_CHARS {
            return false;
        }
        let timestamp = timestamp.trim();
        if !timestamp_is_fresh(timestamp, now) {
            return false;
        }
        let Ok(provided) = hex::decode(signature) else {
            return false;
        };
        let Ok(mut mac) =
            HmacSha256::new_from_slice(self.config.webhook_secret.as_str().as_bytes())
        else {
            return false;
        };
        mac.update(timestamp.as_bytes());
        mac.update(body);
        let expected = mac.finalize().into_bytes();
        Redactor::constant_time_eq(expected.as_slice(), provided.as_slice())
            && self
                .replay_cache
                .check_and_record(timestamp, body, &provided, now)
    }

    /// Verify a timestamped HMAC-SHA256 webhook signature with the current
    /// clock.
    ///
    /// Delegates to [`HomeAssistantAdapter::verify_webhook_hmac_at`].
    pub fn verify_webhook_hmac(&self, timestamp: &str, body: &[u8], signature: &str) -> bool {
        self.verify_webhook_hmac_at(timestamp, body, signature, OffsetDateTime::now_utc())
    }

    /// Parse bounded JSON webhook events from local relays.
    ///
    /// Payloads are bounded to `MAX_INBOUND_EVENTS` events with text of at
    /// most `MAX_INBOUND_TEXT_BYTES` bytes each, rejecting anything larger
    /// with [`HermesError::Validation`].
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        let mut parsed = 0_usize;
        if let Some(items) = payload.as_array() {
            for item in items {
                consume_event_budget(&mut parsed)?;
                Self::parse_one_event(item, &mut messages)?;
            }
        } else {
            consume_event_budget(&mut parsed)?;
            Self::parse_one_event(payload, &mut messages)?;
        }
        Ok(messages)
    }

    /// Alias for [`HomeAssistantAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one webhook event, skipping malformed payloads and bounding
    /// event text.
    fn parse_one_event(payload: &Value, messages: &mut Vec<InboundMessage>) -> HermesResult<()> {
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
        let raw_text = event
            .get("text")
            .or_else(|| event.get("message"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        if raw_text.is_some_and(|value| value.len() > MAX_INBOUND_TEXT_BYTES) {
            return Err(HermesError::Validation(format!(
                "home assistant inbound event text must be at most {MAX_INBOUND_TEXT_BYTES} bytes"
            )));
        }
        let text = raw_text.map(str::to_owned);
        let (Some(sender), Some(target), Some(text)) = (sender, target, text) else {
            return Ok(());
        };
        messages.push(InboundMessage {
            platform: HOME_ASSISTANT_PLATFORM.to_owned(),
            channel_id: target.to_owned(),
            sender_id: sender.to_owned(),
            text: text.clone(),
            timestamp: home_assistant_timestamp(event.get("timestamp")),
        });
        Ok(())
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

/// Consume one slot of the inbound event parsing budget.
fn consume_event_budget(parsed: &mut usize) -> HermesResult<()> {
    if *parsed >= MAX_INBOUND_EVENTS {
        return Err(HermesError::Validation(format!(
            "home assistant inbound payloads must contain at most {MAX_INBOUND_EVENTS} events"
        )));
    }
    *parsed += 1;
    Ok(())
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

    /// HMAC signature generation for tests.
    fn hmac_signature(secret: &str, timestamp: &str, body: &[u8]) -> String {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(timestamp.as_bytes());
        mac.update(body);
        hex::encode(mac.finalize().into_bytes())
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
    fn notify_targets_are_restricted_to_the_notify_domain() {
        assert_eq!(
            validate_home_assistant_notify_target(" notify.mobile_app_phone ").unwrap(),
            "notify.mobile_app_phone"
        );
        // Arbitrary service invocation through other domains is rejected.
        for bad in [
            "homeassistant.stop",
            "script.run",
            "shell_command.exec",
            "light.turn_on",
            "notifyx.mobile_app_phone",
            "notify",
            "notify.",
        ] {
            assert!(
                validate_home_assistant_notify_target(bad).is_err(),
                "notify target accepted: {bad}"
            );
        }
        // Inbound parsing only admits notify-domain targets.
        let payload = serde_json::json!([
            {
                "event": {
                    "sender_id": "user_1",
                    "target": "notify.mobile_app_phone",
                    "text": "ok"
                }
            },
            {
                "event": {
                    "sender_id": "user_2",
                    "target": "homeassistant.stop",
                    "text": "bad"
                }
            },
            {
                "event": {
                    "sender_id": "user_3",
                    "service": "shell_command.exec",
                    "text": "bad"
                }
            }
        ]);
        let messages = default_adapter().parse_webhook_events(&payload).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].channel_id, "notify.mobile_app_phone");
        assert_eq!(messages[0].sender_id, "user_1");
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
    fn webhook_hmac_verification_accepts_fresh_and_rejects_replays() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let body = br#"{"event":{"sender_id":"user_1","text":"hello"}}"#;
        let timestamp = now.unix_timestamp().to_string();
        let signature = hmac_signature(secret.as_str(), &timestamp, body);
        assert!(adapter.verify_webhook_hmac_at(&timestamp, body, &signature, now));
        // Replaying the exact verified webhook is rejected.
        assert!(!adapter.verify_webhook_hmac_at(&timestamp, body, &signature, now));
        // Tampered bodies, wrong secrets, and malformed signatures fail.
        assert!(!adapter.verify_webhook_hmac_at(&timestamp, b"tampered", &signature, now));
        assert!(!adapter.verify_webhook_hmac_at(&timestamp, body, "not-hex", now));
        let wrong = hmac_signature("wrong-secret", &timestamp, body);
        assert!(!adapter.verify_webhook_hmac_at(&timestamp, body, &wrong, now));
        // Boundary timestamps inside the +/-300 second window verify.
        for offset in [
            -HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS,
            HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS,
        ] {
            let boundary = (now.unix_timestamp() + offset).to_string();
            let boundary_signature = hmac_signature(secret.as_str(), &boundary, body);
            assert!(
                adapter.verify_webhook_hmac_at(&boundary, body, &boundary_signature, now),
                "timestamp with offset {offset} rejected"
            );
        }
        // Timestamps more than 300 seconds old or in the future are rejected.
        for offset in [
            -(HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS + 1),
            HOME_ASSISTANT_MAX_CLOCK_SKEW_SECS + 1,
        ] {
            let skewed = (now.unix_timestamp() + offset).to_string();
            let skewed_signature = hmac_signature(secret.as_str(), &skewed, body);
            assert!(
                !adapter.verify_webhook_hmac_at(&skewed, body, &skewed_signature, now),
                "timestamp with offset {offset} accepted"
            );
        }
        // The current-clock wrapper verifies a freshly signed webhook.
        let fresh = OffsetDateTime::now_utc().unix_timestamp().to_string();
        let fresh_signature = hmac_signature(secret.as_str(), &fresh, body);
        assert!(adapter.verify_webhook_hmac(&fresh, body, &fresh_signature));
        // Replaying it is still rejected.
        assert!(!adapter.verify_webhook_hmac(&fresh, body, &fresh_signature));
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
    fn inbound_parser_enforces_event_and_text_bounds() {
        let adapter = default_adapter();
        let event = |index: i64| {
            serde_json::json!({
                "event": {
                    "sender_id": format!("user_{index}"),
                    "target": "notify.mobile_app_phone",
                    "text": format!("hello {index}")
                }
            })
        };
        let limit = i64::try_from(MAX_INBOUND_EVENTS).unwrap();
        let events: Vec<Value> = (0..limit).map(event).collect();
        assert_eq!(
            adapter
                .parse_inbound_events(&Value::Array(events.clone()))
                .unwrap()
                .len(),
            MAX_INBOUND_EVENTS
        );
        let mut oversized = events;
        oversized.push(event(limit));
        let error = adapter
            .parse_inbound_events(&Value::Array(oversized))
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let huge_text = serde_json::json!({
            "event": {
                "sender_id": "user_1",
                "target": "notify.mobile_app_phone",
                "text": "a".repeat(MAX_INBOUND_TEXT_BYTES + 1)
            }
        });
        let error = adapter.parse_inbound_events(&huge_text).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let bounded = serde_json::json!({
            "event": {
                "sender_id": "user_1",
                "target": "notify.mobile_app_phone",
                "text": "a".repeat(MAX_INBOUND_TEXT_BYTES)
            }
        });
        assert_eq!(adapter.parse_inbound_events(&bounded).unwrap().len(), 1);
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
