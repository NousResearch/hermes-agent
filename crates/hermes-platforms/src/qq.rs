//! QQ Bot Open API v2 adapter.
//!
//! [`QqAdapter`] verifies webhook signatures and delivers text through the
//! QQ Bot v2 message API:
//!
//! - webhook signatures support Ed25519 (through the constant-time `ring`
//!   implementation, guarded by strict RFC 8032 canonicality and
//!   small-order torsion rejection) and an HMAC-SHA256 bridge mode, both
//!   compared with [`Redactor::constant_time_eq`] after a bounded
//!   replay-window check backed by a TTL replay cache;
//! - opcode 13 validation events are answered with an Ed25519 signature over
//!   `event_ts + plain_token` only when validation challenge signing is
//!   explicitly enabled with [`QqConfig::with_validation_challenge`], the
//!   token matches a strict ASCII grammar, and `event_ts` is fresh;
//! - `openid`, `group_openid`, and `channel_id` values use strict bounded ASCII
//!   grammars before reaching a request path or body;
//! - inbound payloads are bounded in event count and text size;
//! - the API base is SSRF-validated, resolved, and address-pinned with
//!   redirects disabled; the app secret, webhook secret, and access token are
//!   [`Zeroizing`];
//! - inbound senders are admitted only through a [`PairingGate`].

use std::fmt;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use ring::signature::{ED25519, Ed25519KeyPair, KeyPair, UnparsedPublicKey};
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

/// QQ Bot HMAC-SHA256 hasher.
type HmacSha256 = Hmac<Sha256>;

/// Stable lowercase platform label.
pub const QQ_PLATFORM: &str = "qq";

/// Default QQ Bot API origin for messaging.
pub const DEFAULT_QQ_API_BASE: &str = "https://api.sgroup.qq.com";

/// Default QQ Bot v2 access-token acquisition URL.
pub const DEFAULT_QQ_TOKEN_URL: &str = "https://api.bot.qq.com/app/getAppAccessToken";

/// Maximum UTF-8 characters per outbound text chunk.
pub const QQ_MAX_MESSAGE_CHARS: usize = 2_000;

/// Maximum accepted callback clock skew, in seconds.
pub const QQ_MAX_CLOCK_SKEW_SECS: i64 = 300;

/// Replay-cache entry lifetime, in seconds: twice the maximum clock skew.
const QQ_REPLAY_TTL_SECS: i64 = QQ_MAX_CLOCK_SKEW_SECS * 2;

/// Maximum replay-cache entries before the oldest are evicted.
const QQ_MAX_REPLAY_CACHE_ENTRIES: usize = 4_096;

/// Maximum number of events parsed from one inbound payload.
const MAX_INBOUND_EVENTS: usize = 256;

/// Maximum accepted text length of one inbound event, in bytes.
const MAX_INBOUND_TEXT_BYTES: usize = 64 * 1024;

/// Maximum openid, group openid, or channel id length, in bytes.
pub const QQ_MAX_ID_BYTES: usize = 256;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Maximum credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum signature-header length, in characters.
const MAX_SIGNATURE_CHARS: usize = 512;

/// Maximum validation token length, in characters.
const MAX_VALIDATION_TOKEN_CHARS: usize = 1_024;

/// QQ validation opcode.
const VALIDATION_OPCODE: i64 = 13;

/// Ed25519 field prime `2^255 - 19`, little-endian.
const ED25519_P_LE: [u8; 32] = [
    0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
];

/// The field element `p - 1`, little-endian; the y-coordinate of the
/// order-2 point.
const ED25519_P_MINUS_ONE_LE: [u8; 32] = [
    0xec, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
];

/// The field element `1`, little-endian.
const ED25519_ONE_LE: [u8; 32] = [
    1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Ed25519 group order `L = 2^252 + 27742317777372353535851937790883648493`,
/// little-endian.
const ED25519_L_LE: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

/// The eight canonical encodings of Ed25519 small-order (torsion) points.
///
/// The identity (order 1), the order-2 point `(0, p - 1)`, both order-4
/// points `(±√-1, 0)`, and all four order-8 points are rejected as public
/// keys and as signature `R` values so no small-subgroup value can reach
/// the verification equation. Encodings were verified against the standard
/// RFC 8032 torsion decomposition.
const ED25519_SMALL_ORDER_POINTS: [[u8; 32]; 8] = [
    // order 1: the identity (0, 1)
    [
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    ],
    // order 2: (0, p - 1)
    [
        0xec, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0x7f,
    ],
    // order 4: (√-1, 0)
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0,
    ],
    // order 4: (p - √-1, 0)
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0x80,
    ],
    // order 8
    [
        0x26, 0xe8, 0x95, 0x8f, 0xc2, 0xb2, 0x27, 0xb0, 0x45, 0xc3, 0xf4, 0x89, 0xf2, 0xef, 0x98,
        0xf0, 0xd5, 0xdf, 0xac, 0x05, 0xd3, 0xc6, 0x33, 0x39, 0xb1, 0x38, 0x02, 0x88, 0x6d, 0x53,
        0xfc, 0x05,
    ],
    // order 8
    [
        0x26, 0xe8, 0x95, 0x8f, 0xc2, 0xb2, 0x27, 0xb0, 0x45, 0xc3, 0xf4, 0x89, 0xf2, 0xef, 0x98,
        0xf0, 0xd5, 0xdf, 0xac, 0x05, 0xd3, 0xc6, 0x33, 0x39, 0xb1, 0x38, 0x02, 0x88, 0x6d, 0x53,
        0xfc, 0x85,
    ],
    // order 8
    [
        0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10, 0x67,
        0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77, 0x92, 0xac,
        0x03, 0x7a,
    ],
    // order 8
    [
        0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10, 0x67,
        0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77, 0x92, 0xac,
        0x03, 0xfa,
    ],
];

/// Configuration for the QQ Bot adapter.
///
/// The app secret, webhook secret, optional Ed25519 seed, and optional access
/// token are held in [`Zeroizing`] buffers and never appear in [`Debug`].
#[derive(Clone)]
pub struct QqConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Validated access-token acquisition URL.
    token_url: String,
    /// QQ application id.
    app_id: String,
    /// QQ application secret.
    app_secret: Zeroizing<String>,
    /// HMAC-SHA256 webhook secret used when Ed25519 is not configured.
    webhook_secret: Zeroizing<String>,
    /// Optional Ed25519 signing seed (32 bytes).
    ed25519_seed: Option<Zeroizing<[u8; 32]>>,
    /// Optional Ed25519 verification public key (32 bytes).
    ed25519_public_key: Option<[u8; 32]>,
    /// Optional pre-acquired bot access token.
    access_token: Option<Zeroizing<String>>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
    /// Whether opcode 13 validation challenge signing is allowed.
    ///
    /// Disabled by default: challenge signing is a credential-backed oracle
    /// that must be opted into explicitly.
    allow_validation_challenge: bool,
}

impl QqConfig {
    /// Construct a production configuration with the default API origin.
    pub fn new(
        app_id: impl AsRef<str>,
        app_secret: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(
            DEFAULT_QQ_API_BASE,
            app_id,
            app_secret,
            webhook_secret,
            false,
        )
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        app_id: impl AsRef<str>,
        app_secret: impl AsRef<str>,
        webhook_secret: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let token_url = normalize_token_url(DEFAULT_QQ_TOKEN_URL, allow_private)?;
        let app_id = validate_app_id(app_id.as_ref())?;
        let app_secret = Zeroizing::new(validate_header_secret(
            "qq app secret",
            app_secret.as_ref(),
        )?);
        let webhook_secret = Zeroizing::new(validate_callback_secret(
            "qq webhook secret",
            webhook_secret.as_ref(),
        )?);
        Ok(Self {
            api_base,
            token_url,
            app_id,
            app_secret,
            webhook_secret,
            ed25519_seed: None,
            ed25519_public_key: None,
            access_token: None,
            allow_private,
            allow_validation_challenge: false,
        })
    }

    /// Replace the API base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Replace the access-token acquisition URL.
    ///
    /// Defaults to [`DEFAULT_QQ_TOKEN_URL`]. Callers may point this at a
    /// loopback mock server when private access is enabled.
    pub fn with_token_url(mut self, token_url: impl AsRef<str>) -> HermesResult<Self> {
        self.token_url = normalize_token_url(token_url.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Set whether opcode 13 validation challenge signing is allowed.
    ///
    /// Disabled by default: the challenge signing path is a credential-backed
    /// signing oracle and must be enabled explicitly.
    #[must_use]
    pub fn with_validation_challenge(mut self, allow: bool) -> Self {
        self.allow_validation_challenge = allow;
        self
    }

    /// Attach a pre-acquired bot access token.
    pub fn with_access_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        let token = validate_header_secret("qq access token", token.as_ref())?;
        self.access_token = Some(Zeroizing::new(token));
        Ok(self)
    }

    /// Attach the 32-byte Ed25519 signing seed as hexadecimal.
    ///
    /// The matching public key is derived immediately and used for webhook
    /// verification and opcode 13 validation responses.
    pub fn with_ed25519_seed_hex(mut self, seed: impl AsRef<str>) -> HermesResult<Self> {
        let seed = parse_hex_32("qq ed25519 seed", seed.as_ref())?;
        let public_key = ed25519_public_key(&seed)?;
        self.ed25519_seed = Some(Zeroizing::new(seed));
        self.ed25519_public_key = Some(public_key);
        Ok(self)
    }

    /// Attach the 32-byte Ed25519 public key as hexadecimal for verification.
    pub fn with_ed25519_public_key_hex(
        mut self,
        public_key: impl AsRef<str>,
    ) -> HermesResult<Self> {
        self.ed25519_public_key = Some(parse_hex_32("qq ed25519 public key", public_key.as_ref())?);
        Ok(self)
    }

    /// Validated API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Validated access-token acquisition URL.
    pub fn token_url(&self) -> &str {
        &self.token_url
    }

    /// Application id.
    pub fn app_id(&self) -> &str {
        &self.app_id
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }

    /// Whether opcode 13 validation challenge signing is allowed.
    pub fn allow_validation_challenge(&self) -> bool {
        self.allow_validation_challenge
    }

    /// Whether Ed25519 verification material is configured.
    pub fn has_ed25519(&self) -> bool {
        self.ed25519_public_key.is_some()
    }

    /// Whether an access token was supplied directly.
    pub fn has_access_token(&self) -> bool {
        self.access_token.is_some()
    }
}

impl fmt::Debug for QqConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("QqConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("token_url", &scrub_url_for_debug(&self.token_url))
            .field("app_id", &self.app_id)
            .field("app_secret", &"[REDACTED]")
            .field("webhook_secret", &"[REDACTED]")
            .field("ed25519_seed", &"[REDACTED]")
            .field("ed25519_public_key", &"[REDACTED]")
            .field("access_token", &"[REDACTED]")
            .field("allow_private", &self.allow_private)
            .field(
                "allow_validation_challenge",
                &self.allow_validation_challenge,
            )
            .finish()
    }
}

/// Normalize and SSRF-validate the QQ Bot API base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "qq API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "qq API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "qq API base URL must not contain a query or fragment".to_owned(),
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
            "qq API base URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Normalize and SSRF-validate the QQ Bot access-token URL.
fn normalize_token_url(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "qq token URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "qq token URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "qq token URL must not contain a query or fragment".to_owned(),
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
            "qq token URL must use HTTPS (or loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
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

/// Validate a callback/HMAC secret.
fn validate_callback_secret(kind: &str, raw: &str) -> HermesResult<String> {
    validate_identity_field(kind, raw, MAX_SECRET_CHARS)?;
    Ok(raw.trim().to_owned())
}

/// Validate a bounded QQ application id.
fn validate_app_id(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > QQ_MAX_ID_BYTES {
        return Err(HermesError::Validation(
            "qq app id must be non-empty and bounded".to_owned(),
        ));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "qq app id must contain only ASCII letters, digits, '_' or '-'".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate a strict QQ `openid`.
pub fn validate_qq_openid(raw: &str) -> HermesResult<&str> {
    validate_id("qq openid", raw)
}

/// Validate a strict QQ `group_openid`.
pub fn validate_qq_group_openid(raw: &str) -> HermesResult<&str> {
    validate_id("qq group openid", raw)
}

/// Validate a strict QQ `channel_id`.
pub fn validate_qq_channel_id(raw: &str) -> HermesResult<&str> {
    validate_id("qq channel id", raw)
}

/// Validate one bounded ASCII identifier.
fn validate_id<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if trimmed.len() > QQ_MAX_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {QQ_MAX_ID_BYTES} bytes"
        )));
    }
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only ASCII letters, digits, '_' or '-'"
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
    difference <= u64::try_from(QQ_MAX_CLOCK_SKEW_SECS).unwrap_or(u64::MAX)
}

/// Whether a QQ validation token matches the strict ASCII token grammar.
///
/// Only 16 to 128 characters from `[0-9A-Za-z_-]` are accepted, so JSON
/// webhook payloads (or anything containing braces, quotes, colons,
/// whitespace, or control characters) can never be signed as a validation
/// token.
fn validation_token_matches_grammar(token: &str) -> bool {
    (16..=128).contains(&token.len())
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

/// Parse exactly 32 bytes from hexadecimal.
fn parse_hex_32(kind: &str, raw: &str) -> HermesResult<[u8; 32]> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(HermesError::Validation(format!(
            "{kind} must be a 32-byte hexadecimal value"
        )));
    }
    let decoded = hex::decode(trimmed)
        .map_err(|_| HermesError::Validation(format!("{kind} must be valid hexadecimal")))?;
    let bytes: [u8; 32] = decoded
        .try_into()
        .map_err(|_| HermesError::Validation(format!("{kind} must contain exactly 32 bytes")))?;
    Ok(bytes)
}

/// Encode an Ed25519 public key as lowercase hexadecimal.
fn public_key_hex(public_key: &[u8; 32]) -> String {
    hex::encode(public_key)
}

// ---------------------------------------------------------------------------
// Ed25519 helpers (ring-backed, with strict RFC 8032 pre-validation).
// ---------------------------------------------------------------------------

/// Whether a little-endian 32-byte integer is strictly below `bound`.
fn bytes_are_below_bound_le(bytes: &[u8; 32], bound: &[u8; 32]) -> bool {
    for index in (0..32).rev() {
        if bytes[index] != bound[index] {
            return bytes[index] < bound[index];
        }
    }
    false
}

/// Whether a 32-byte point encoding is canonical and not a small-order point.
///
/// Rejects, in order:
///
/// - non-canonical y-coordinates (`y >= p`, comparing with the sign bit
///   ignored, because `ring` reduces them modulo `p` and would therefore
///   accept mirrored encodings of small-order points);
/// - encodings whose only x-coordinate is zero (`y == 1` or `y == p - 1`)
///   combined with a set sign bit, which strict RFC 8032 decoding rejects;
/// - all eight canonical small-order (torsion) encodings, compared with
///   [`Redactor::constant_time_eq`].
fn ed25519_point_is_canonical_non_torsion(encoded: &[u8; 32]) -> bool {
    let mut y = *encoded;
    let sign = y[31] >> 7;
    y[31] &= 0x7f;
    if !bytes_are_below_bound_le(&y, &ED25519_P_LE) {
        return false;
    }
    if sign == 1 && (y == ED25519_ONE_LE || y == ED25519_P_MINUS_ONE_LE) {
        return false;
    }
    !ED25519_SMALL_ORDER_POINTS
        .iter()
        .any(|torsion| Redactor::constant_time_eq(encoded, torsion))
}

/// Derive the Ed25519 public key from a 32-byte seed.
fn ed25519_public_key(seed: &[u8; 32]) -> HermesResult<[u8; 32]> {
    let key_pair = Ed25519KeyPair::from_seed_unchecked(seed)
        .map_err(|_| HermesError::Config("qq ed25519 seed was rejected".to_owned()))?;
    KeyPair::public_key(&key_pair)
        .as_ref()
        .try_into()
        .map_err(|_| {
            HermesError::Config("qq ed25519 seed produced an invalid public key".to_owned())
        })
}

/// Sign a message with a 32-byte Ed25519 seed.
fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> HermesResult<[u8; 64]> {
    let key_pair = Ed25519KeyPair::from_seed_unchecked(seed)
        .map_err(|_| HermesError::Config("qq ed25519 seed was rejected".to_owned()))?;
    key_pair
        .sign(message)
        .as_ref()
        .try_into()
        .map_err(|_| HermesError::Config("qq ed25519 signing failed".to_owned()))
}

/// Verify an Ed25519 signature over `message`.
///
/// The public key, the signature `R` value, and the scalar `S` are strictly
/// validated before the constant-time `ring` verification runs: `ring`
/// accepts small-subgroup inputs and non-canonical `R` encodings that a
/// strict RFC 8032 decoder rejects, so rejecting them up front keeps
/// torsion-forgeries and malleable scalars away from the verification
/// equation.
fn ed25519_verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let mut r = [0_u8; 32];
    r.copy_from_slice(&signature[..32]);
    let mut s = [0_u8; 32];
    s.copy_from_slice(&signature[32..]);
    if !ed25519_point_is_canonical_non_torsion(public_key)
        || !ed25519_point_is_canonical_non_torsion(&r)
        || !bytes_are_below_bound_le(&s, &ED25519_L_LE)
    {
        return false;
    }
    let key = UnparsedPublicKey::new(&ED25519, public_key.as_slice());
    key.verify(message, signature.as_slice()).is_ok()
}

// ---------------------------------------------------------------------------
// Verified-webhook replay cache.
// ---------------------------------------------------------------------------

/// One recorded replay-cache entry.
struct ReplayCacheEntry {
    /// SHA-256 digest of one verified `(timestamp, body, signature)` tuple.
    digest: [u8; 32],
    /// Unix second after which the entry expires.
    expires_at: i64,
}

/// Bounded, TTL-evicting replay cache for cryptographically verified webhooks.
///
/// Entries are recorded only after signature verification succeeds, so
/// invalid attacker signatures cannot fill the cache. The cache is shared
/// through an [`Arc`] so [`QqAdapter`] stays [`Clone`], and it is bounded to
/// [`QQ_MAX_REPLAY_CACHE_ENTRIES`] entries with a [`QQ_REPLAY_TTL_SECS`]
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

// ---------------------------------------------------------------------------
// QQ Bot adapter.
// ---------------------------------------------------------------------------

/// Outbound QQ recipient selector.
enum QqTarget {
    /// C2C user openid.
    User(String),
    /// Group openid.
    Group(String),
    /// Guild channel id.
    Channel(String),
}

/// QQ Bot adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct QqAdapter {
    /// Validated configuration.
    config: QqConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    /// Replay cache shared with every clone of this adapter.
    replay_cache: ReplayCache,
}

impl QqAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: QqConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.token_url = normalize_token_url(&config.token_url, config.allow_private)?;
        config.app_id = validate_app_id(&config.app_id)?;
        config.app_secret = Zeroizing::new(validate_header_secret(
            "qq app secret",
            config.app_secret.as_str(),
        )?);
        config.webhook_secret = Zeroizing::new(validate_callback_secret(
            "qq webhook secret",
            config.webhook_secret.as_str(),
        )?);
        if let Some(token) = config.access_token.as_ref() {
            let validated = validate_header_secret("qq access token", token.as_str())?;
            config.access_token = Some(Zeroizing::new(validated));
        }
        if let Some(public_key) = config.ed25519_public_key.as_ref()
            && !ed25519_point_is_canonical_non_torsion(public_key)
        {
            return Err(HermesError::Validation(
                "qq ed25519 public key is not a canonical non-torsion curve point".to_owned(),
            ));
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            replay_cache: ReplayCache::new(QQ_REPLAY_TTL_SECS, QQ_MAX_REPLAY_CACHE_ENTRIES),
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &QqConfig {
        &self.config
    }

    /// Configured Ed25519 public key as hexadecimal, when present.
    pub fn ed25519_public_key_hex(&self) -> Option<String> {
        self.config.ed25519_public_key.as_ref().map(public_key_hex)
    }

    /// Verify an Ed25519 webhook signature over `timestamp + body`.
    ///
    /// The verified tuple is recorded in the replay cache, so presenting the
    /// exact same webhook a second time is rejected.
    pub fn verify_ed25519_signature_at(
        &self,
        timestamp: &str,
        body: &[u8],
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        let Some(public_key) = self.config.ed25519_public_key.as_ref() else {
            return false;
        };
        let Some(signature) = decode_signature(signature) else {
            return false;
        };
        let timestamp = timestamp.trim();
        if !timestamp_is_fresh(timestamp, now) {
            return false;
        }
        let mut message = Vec::with_capacity(timestamp.len().saturating_add(body.len()));
        message.extend_from_slice(timestamp.as_bytes());
        message.extend_from_slice(body);
        ed25519_verify(public_key, &message, &signature)
            && self
                .replay_cache
                .check_and_record(timestamp, body, &signature, now)
    }

    /// Verify an HMAC-SHA256 webhook signature over `timestamp + body`.
    ///
    /// The verified tuple is recorded in the replay cache, so presenting the
    /// exact same webhook a second time is rejected.
    pub fn verify_hmac_signature_at(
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

    /// Verify a webhook signature using Ed25519 when configured, otherwise
    /// HMAC-SHA256.
    pub fn verify_webhook_signature_at(
        &self,
        timestamp: &str,
        body: &[u8],
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        if self.config.ed25519_public_key.is_some() {
            self.verify_ed25519_signature_at(timestamp, body, signature, now)
        } else {
            self.verify_hmac_signature_at(timestamp, body, signature, now)
        }
    }

    /// Verify a webhook signature using the current clock.
    pub fn verify_webhook_signature(&self, timestamp: &str, body: &[u8], signature: &str) -> bool {
        self.verify_webhook_signature_at(timestamp, body, signature, OffsetDateTime::now_utc())
    }

    /// Alias for [`QqAdapter::verify_webhook_signature`].
    pub fn verify_signature(&self, timestamp: &str, body: &[u8], signature: &str) -> bool {
        self.verify_webhook_signature(timestamp, body, signature)
    }

    /// Sign an opcode 13 `plain_token` challenge with the configured seed.
    ///
    /// Delegates to [`QqAdapter::sign_validation_token_at`] with the current
    /// clock.
    pub fn sign_validation_token(&self, event_ts: &str, plain_token: &str) -> HermesResult<String> {
        self.sign_validation_token_at(event_ts, plain_token, OffsetDateTime::now_utc())
    }

    /// Sign an opcode 13 `plain_token` challenge at a known clock.
    ///
    /// Fails closed with [`HermesError::Security`] unless validation
    /// challenge signing was explicitly enabled with
    /// [`QqConfig::with_validation_challenge`]. The event timestamp must be
    /// numeric and fresh around `now`, and the token must match the strict
    /// `[0-9A-Za-z_-]{16,128}` grammar so a JSON webhook payload can never be
    /// signed, even when the challenge path is enabled.
    pub fn sign_validation_token_at(
        &self,
        event_ts: &str,
        plain_token: &str,
        now: OffsetDateTime,
    ) -> HermesResult<String> {
        if !self.config.allow_validation_challenge {
            return Err(HermesError::Security(
                "qq validation challenge signing is disabled".to_owned(),
            ));
        }
        let event_ts = event_ts.trim();
        if event_ts.is_empty()
            || event_ts.len() > MAX_VALIDATION_TOKEN_CHARS
            || !event_ts.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(HermesError::Validation(
                "qq validation event_ts must be numeric".to_owned(),
            ));
        }
        if !validation_token_matches_grammar(plain_token) {
            return Err(HermesError::Validation(
                "qq validation plain_token must be 16 to 128 characters of ASCII letters, digits, '_' or '-'"
                    .to_owned(),
            ));
        }
        if !timestamp_is_fresh(event_ts, now) {
            return Err(HermesError::Validation(
                "qq validation event_ts is outside the allowed clock skew".to_owned(),
            ));
        }
        let Some(seed) = self.config.ed25519_seed.as_ref() else {
            return Err(HermesError::Config(
                "qq validation requires an ed25519 signing seed".to_owned(),
            ));
        };
        let mut message = Vec::with_capacity(event_ts.len().saturating_add(plain_token.len()));
        message.extend_from_slice(event_ts.as_bytes());
        message.extend_from_slice(plain_token.as_bytes());
        let signature = ed25519_sign(seed, &message)?;
        Ok(hex::encode(signature))
    }

    /// Handle a QQ opcode 13 validation event.
    ///
    /// Delegates to [`QqAdapter::handle_validation_event_at`] with the
    /// current clock.
    pub fn handle_validation_event(&self, payload: &Value) -> HermesResult<Option<Value>> {
        self.handle_validation_event_at(payload, OffsetDateTime::now_utc())
    }

    /// Handle a QQ opcode 13 validation event at a known clock.
    ///
    /// Returns `None` for other opcodes. A validation event fails closed
    /// unless validation challenge signing is explicitly enabled, and a
    /// signing seed must be configured.
    pub fn handle_validation_event_at(
        &self,
        payload: &Value,
        now: OffsetDateTime,
    ) -> HermesResult<Option<Value>> {
        let opcode = payload
            .get("op")
            .and_then(Value::as_i64)
            .unwrap_or_default();
        if opcode != VALIDATION_OPCODE {
            return Ok(None);
        }
        let data = payload.get("d").unwrap_or(payload);
        let event_ts = data
            .get("event_ts")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Validation("qq validation event_ts is missing".to_owned())
            })?;
        let plain_token = data
            .get("plain_token")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Validation("qq validation plain_token is missing".to_owned())
            })?;
        let signature = self.sign_validation_token_at(event_ts, plain_token, now)?;
        Ok(Some(serde_json::json!({
            "plain_token": plain_token,
            "signature": signature,
        })))
    }

    /// Alias for [`QqAdapter::handle_validation_event`].
    pub fn handle_validation_payload(&self, payload: &Value) -> HermesResult<Option<Value>> {
        self.handle_validation_event(payload)
    }

    /// Parse QQ Bot v2 message callbacks into inbound text messages.
    ///
    /// Payloads are bounded to `MAX_INBOUND_EVENTS` events with text of at
    /// most `MAX_INBOUND_TEXT_BYTES` bytes each, rejecting anything larger
    /// with [`HermesError::Validation`].
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        if payload.get("op").and_then(Value::as_i64) == Some(VALIDATION_OPCODE) {
            return Ok(messages);
        }
        let mut parsed = 0_usize;
        if let Some(items) = payload.as_array() {
            for item in items {
                if item.get("op").and_then(Value::as_i64) == Some(VALIDATION_OPCODE) {
                    continue;
                }
                let data = item.get("d").unwrap_or(item);
                if let Some(nested) = data.as_array() {
                    for event in nested {
                        consume_event_budget(&mut parsed)?;
                        Self::parse_one_event(event, &mut messages)?;
                    }
                } else {
                    consume_event_budget(&mut parsed)?;
                    Self::parse_one_event(data, &mut messages)?;
                }
            }
        } else {
            let data = payload.get("d").unwrap_or(payload);
            if let Some(items) = data.as_array() {
                for item in items {
                    consume_event_budget(&mut parsed)?;
                    Self::parse_one_event(item, &mut messages)?;
                }
            } else {
                consume_event_budget(&mut parsed)?;
                Self::parse_one_event(data, &mut messages)?;
            }
        }
        Ok(messages)
    }

    /// Alias for [`QqAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one QQ event object, skipping malformed payloads and bounding
    /// event text.
    fn parse_one_event(event: &Value, messages: &mut Vec<InboundMessage>) -> HermesResult<()> {
        let raw_text = event
            .get("content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        if raw_text.is_some_and(|value| value.len() > MAX_INBOUND_TEXT_BYTES) {
            return Err(HermesError::Validation(format!(
                "qq inbound event text must be at most {MAX_INBOUND_TEXT_BYTES} bytes"
            )));
        }
        let text = raw_text.map(str::to_owned);
        let sender = event
            .pointer("/author/openid")
            .or_else(|| event.pointer("/author/user_openid"))
            .or_else(|| event.pointer("/author/id"))
            .and_then(Value::as_str)
            .and_then(|raw| validate_qq_openid(raw).ok());
        let group_raw = event.get("group_openid").and_then(Value::as_str);
        let channel_raw = event.get("channel_id").and_then(Value::as_str);
        let group = group_raw.and_then(|raw| validate_qq_group_openid(raw).ok());
        let channel = channel_raw.and_then(|raw| validate_qq_channel_id(raw).ok());
        if (group_raw.is_some() && group.is_none()) || (channel_raw.is_some() && channel.is_none())
        {
            return Ok(());
        }
        let (Some(text), Some(sender)) = (text, sender) else {
            return Ok(());
        };
        let channel_id = match (group, channel) {
            (Some(group), _) => format!("group:{group}"),
            (None, Some(channel)) => format!("channel:{channel}"),
            (None, None) => sender.to_owned(),
        };
        messages.push(InboundMessage {
            platform: QQ_PLATFORM.to_owned(),
            channel_id,
            sender_id: sender.to_owned(),
            text,
            timestamp: qq_timestamp(
                event
                    .get("timestamp")
                    .or_else(|| event.get("time"))
                    .or_else(|| event.get("created_at")),
            ),
        });
        Ok(())
    }

    /// Alias for [`QqAdapter::parse_inbound_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Alias for [`QqAdapter::parse_inbound_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Authorize an inbound QQ message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(QQ_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{QQ_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(QQ_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(QQ_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(QQ_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(QQ_PLATFORM, sender_id, code)
    }

    /// Send text to a `user:`, `group:`, or `channel:` target.
    ///
    /// A bare target is treated as a C2C `user:` target. Long bodies are split
    /// into at most 32 chunks and sent with `Authorization: QQBot <token>`.
    pub async fn send_message(&self, target: &str, text: &str) -> HermesResult<()> {
        let target = parse_target(target)?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "qq outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, QQ_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "qq outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        let access_token = match self.config.access_token.as_ref() {
            Some(token) => Zeroizing::new(token.as_str().to_owned()),
            None => self.fetch_access_token().await?,
        };
        let endpoint = build_send_url(&base, &target)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let authorization = qq_bearer_header(access_token.as_str())?;
        for chunk in &chunks {
            let payload = serde_json::json!({
                "content": chunk.as_str(),
                "msg_type": 0,
            });
            let response = client
                .post(url.as_str())
                .header(AUTHORIZATION, authorization.clone())
                .json(&payload)
                .send()
                .await
                .map_err(|error| qq_transport_error(error, &self.config, access_token.as_str()))?;
            let status = response.status();
            if !status.is_success() {
                let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
                let preview = scrub_qq_error(&body, &self.config, access_token.as_str());
                return Err(HermesError::Provider(format!(
                    "qq message send returned HTTP {status}: {preview}"
                )));
            }
        }
        Ok(())
    }

    /// Alias for [`QqAdapter::send_message`].
    pub async fn send_text(&self, target: &str, text: &str) -> HermesResult<()> {
        self.send_message(target, text).await
    }

    /// Exchange app credentials for a bot access token.
    async fn fetch_access_token(&self) -> HermesResult<Zeroizing<String>> {
        let endpoint = build_token_url(&self.config.token_url)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let payload = serde_json::json!({
            "appId": self.config.app_id,
            "clientSecret": self.config.app_secret.as_str(),
        });
        let empty_token = Zeroizing::new(String::new());
        let response = client
            .post(url.as_str())
            .json(&payload)
            .send()
            .await
            .map_err(|error| qq_transport_error(error, &self.config, empty_token.as_str()))?;
        let status = response.status();
        let body = Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
        if !status.is_success() {
            let preview = scrub_qq_error(body.as_str(), &self.config, empty_token.as_str());
            return Err(HermesError::Provider(format!(
                "qq access token returned HTTP {status}: {preview}"
            )));
        }
        let parsed = serde_json::from_str::<Value>(body.as_str()).map_err(|_| {
            HermesError::Provider("qq access token response was not valid JSON".to_owned())
        })?;
        if parsed
            .get("code")
            .and_then(Value::as_i64)
            .is_some_and(|code| code != 0)
        {
            return Err(HermesError::Provider(
                "qq access token request was rejected".to_owned(),
            ));
        }
        let token = parsed
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Provider("qq access token response omitted the token".to_owned())
            })?;
        let token = validate_header_secret("qq access token", token)?;
        Ok(Zeroizing::new(token))
    }
}

impl fmt::Debug for QqAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("QqAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for QqAdapter {
    fn platform(&self) -> &str {
        QQ_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, QQ_PLATFORM)?;
        parse_target(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text).await
    }
}

/// Consume one slot of the inbound event parsing budget.
fn consume_event_budget(parsed: &mut usize) -> HermesResult<()> {
    if *parsed >= MAX_INBOUND_EVENTS {
        return Err(HermesError::Validation(format!(
            "qq inbound payloads must contain at most {MAX_INBOUND_EVENTS} events"
        )));
    }
    *parsed += 1;
    Ok(())
}

/// Parse a user, group, or channel target.
fn parse_target(raw: &str) -> HermesResult<QqTarget> {
    let trimmed = raw.trim();
    if let Some(value) = trimmed
        .strip_prefix("group:")
        .or_else(|| trimmed.strip_prefix("group_openid:"))
    {
        return Ok(QqTarget::Group(validate_qq_group_openid(value)?.to_owned()));
    }
    if let Some(value) = trimmed
        .strip_prefix("channel:")
        .or_else(|| trimmed.strip_prefix("channel_id:"))
    {
        return Ok(QqTarget::Channel(validate_qq_channel_id(value)?.to_owned()));
    }
    if let Some(value) = trimmed
        .strip_prefix("user:")
        .or_else(|| trimmed.strip_prefix("openid:"))
        .or_else(|| trimmed.strip_prefix("c2c:"))
    {
        return Ok(QqTarget::User(validate_qq_openid(value)?.to_owned()));
    }
    Ok(QqTarget::User(validate_qq_openid(trimmed)?.to_owned()))
}

/// Decode a hexadecimal Ed25519 signature.
fn decode_signature(raw: &str) -> Option<[u8; 64]> {
    let raw = raw.trim();
    if raw.is_empty() || raw.len() > MAX_SIGNATURE_CHARS {
        return None;
    }
    let decoded = hex::decode(raw).ok()?;
    decoded.try_into().ok()
}

/// Parse the configured QQ access-token endpoint.
fn build_token_url(token_url: &str) -> HermesResult<Url> {
    Url::parse(token_url).map_err(|_| HermesError::Validation("qq token URL is invalid".to_owned()))
}

/// Build the versioned message endpoint for a target.
fn build_send_url(api_base: &str, target: &QqTarget) -> HermesResult<Url> {
    match target {
        QqTarget::User(openid) => build_path_url(api_base, &["v2", "users", openid, "messages"]),
        QqTarget::Group(group) => build_path_url(api_base, &["v2", "groups", group, "messages"]),
        QqTarget::Channel(channel) => build_path_url(api_base, &["channels", channel, "messages"]),
    }
}

/// Append a fixed path below a validated base URL.
fn build_path_url(api_base: &str, path: &[&str]) -> HermesResult<Url> {
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "qq API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "qq API base URL cannot be a base".to_owned(),
        ));
    };
    segments.pop_if_empty().extend(path);
    drop(segments);
    Ok(url)
}

/// Build a sensitive `Authorization: QQBot` header.
fn qq_bearer_header(token: &str) -> HermesResult<HeaderValue> {
    let value = Zeroizing::new(format!("QQBot {token}"));
    let mut header = HeaderValue::from_str(value.as_str()).map_err(|_| {
        HermesError::Validation("qq access token is not valid header text".to_owned())
    })?;
    header.set_sensitive(true);
    Ok(header)
}

/// Map a transport failure to a bounded, credential-free provider error.
fn qq_transport_error(error: reqwest::Error, config: &QqConfig, access_token: &str) -> HermesError {
    let detail = scrub_qq_error(&error.without_url().to_string(), config, access_token);
    HermesError::Provider(format!("qq transport failure: {detail}"))
}

/// Scrub app, webhook, and bearer credentials from a bounded error preview.
fn scrub_qq_error(raw: &str, config: &QqConfig, access_token: &str) -> String {
    let mut stripped = raw.to_owned();
    for secret in [
        config.app_secret.as_str(),
        config.webhook_secret.as_str(),
        access_token,
    ] {
        if !secret.is_empty() {
            stripped = stripped.replace(secret, "[REDACTED]");
        }
    }
    scrub_error_preview(&stripped, "")
}

/// Parse a QQ second timestamp, falling back to the current clock.
fn qq_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    let seconds = raw.and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_str().and_then(|text| text.parse::<i64>().ok()))
    });
    seconds
        .and_then(|value| OffsetDateTime::from_unix_timestamp(value).ok())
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

    /// Build a synthetic 32-byte seed as hexadecimal.
    fn test_seed() -> String {
        hex::encode((0_u8..32).collect::<Vec<_>>())
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> QqAdapter {
        let config =
            QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook")).unwrap();
        QqAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// Loopback adapter with a pre-acquired access token.
    fn loopback_adapter(server: &MockServer) -> QqAdapter {
        let config = QqConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            "1024",
            test_secret("app-secret"),
            test_secret("webhook"),
            true,
        )
        .unwrap()
        .with_access_token(test_secret("access"))
        .unwrap();
        QqAdapter::new(config, test_secret("pairing")).unwrap()
    }

    /// HMAC signature generation for tests.
    fn hmac_signature(secret: &str, timestamp: &str, body: &[u8]) -> String {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(timestamp.as_bytes());
        mac.update(body);
        hex::encode(mac.finalize().into_bytes())
    }

    /// Concatenate a webhook timestamp and body into the signed message.
    fn signed_message(timestamp: &str, body: &[u8]) -> Vec<u8> {
        let mut message = Vec::with_capacity(timestamp.len().saturating_add(body.len()));
        message.extend_from_slice(timestamp.as_bytes());
        message.extend_from_slice(body);
        message
    }

    #[test]
    fn ed25519_matches_rfc8032_test_vectors() {
        // RFC 8032 section 7.1, TEST 1 and TEST 2.
        for (seed_hex, public_hex, message_hex, signature_hex) in [
            (
                "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
                "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
                "",
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
            ),
            (
                "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
                "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
                "72",
                "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
            ),
        ] {
            let seed: [u8; 32] = hex::decode(seed_hex).unwrap().try_into().unwrap();
            let expected_public = hex::decode(public_hex).unwrap();
            assert_eq!(
                ed25519_public_key(&seed).unwrap().as_slice(),
                expected_public.as_slice()
            );
            let message = hex::decode(message_hex).unwrap();
            let signature = ed25519_sign(&seed, &message).unwrap();
            assert_eq!(hex::encode(signature), signature_hex);
            let public: [u8; 32] = expected_public.try_into().unwrap();
            assert!(ed25519_verify(&public, &message, &signature));
            assert!(!ed25519_verify(&public, b"tampered", &signature));
            let mut flipped = signature;
            flipped[0] ^= 1;
            assert!(!ed25519_verify(&public, &message, &flipped));
        }
    }

    #[test]
    fn ed25519_rejects_non_canonical_and_small_order_points() {
        let public: [u8; 32] =
            hex::decode("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
                .unwrap()
                .try_into()
                .unwrap();
        // Non-canonical y >= p is rejected as a configured public key and as
        // the R half of a signature.
        let mut high_y = [0xFF_u8; 32];
        high_y[31] = 0x7F;
        let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
            .unwrap()
            .with_ed25519_public_key_hex(hex::encode(high_y))
            .unwrap();
        assert!(QqAdapter::new(config, test_secret("pairing")).is_err());
        let mut high_r = [0_u8; 64];
        high_r[..32].copy_from_slice(&high_y);
        high_r[32] = 1;
        assert!(!ed25519_verify(&public, b"message", &high_r));
        // All eight canonical small-order torsion encodings are rejected as
        // public keys and as signature R values.
        for torsion in ED25519_SMALL_ORDER_POINTS {
            let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
                .unwrap()
                .with_ed25519_public_key_hex(hex::encode(torsion))
                .unwrap();
            assert!(QqAdapter::new(config, test_secret("pairing")).is_err());
            let mut signature = [0_u8; 64];
            signature[..32].copy_from_slice(&torsion);
            assert!(!ed25519_verify(&public, b"message", &signature));
            assert!(!ed25519_point_is_canonical_non_torsion(&torsion));
        }
        // Encodings whose only x-coordinate is zero (y == 1 or y == p - 1)
        // with the sign bit set are non-canonical.
        let mut identity_flipped = [0_u8; 32];
        identity_flipped[0] = 1;
        identity_flipped[31] = 0x80;
        assert!(!ed25519_point_is_canonical_non_torsion(&identity_flipped));
        let mut order_two_flipped = ED25519_SMALL_ORDER_POINTS[1];
        order_two_flipped[31] = 0xFF;
        assert!(!ed25519_point_is_canonical_non_torsion(&order_two_flipped));
        // A non-canonical scalar S >= L is rejected.
        let mut signature = [0_u8; 64];
        signature[..32].copy_from_slice(&public);
        signature[32..].copy_from_slice(&ED25519_L_LE);
        assert!(!ed25519_verify(&public, b"message", &signature));
    }

    #[test]
    fn identifiers_reject_injection_and_oversize_values() {
        assert_eq!(validate_qq_openid(" openid_1 ").unwrap(), "openid_1");
        assert_eq!(validate_qq_group_openid("group_1").unwrap(), "group_1");
        assert_eq!(validate_qq_channel_id("channel-1").unwrap(), "channel-1");
        let oversized = "a".repeat(QQ_MAX_ID_BYTES + 1);
        for bad in [
            "",
            "   ",
            "../openid",
            "openid/1",
            "openid 1",
            "openid\n1",
            "openid?x=1",
            oversized.as_str(),
        ] {
            assert!(validate_qq_openid(bad).is_err(), "openid accepted: {bad:?}");
            assert!(
                validate_qq_group_openid(bad).is_err(),
                "group accepted: {bad:?}"
            );
            assert!(
                validate_qq_channel_id(bad).is_err(),
                "channel accepted: {bad:?}"
            );
        }
    }

    #[test]
    fn config_refuses_private_urls_and_redacts_all_secrets() {
        for bad in [
            "http://api.sgroup.qq.com",
            "https://10.0.0.1",
            "https://127.0.0.1",
            "https://169.254.169.254",
            "ftp://api.sgroup.qq.com",
            "https://api.sgroup.qq.com?token=1",
            "https://api.sgroup.qq.com#fragment",
        ] {
            assert!(
                QqConfig::new_with_private_access(
                    bad,
                    "1024",
                    test_secret("app-secret"),
                    test_secret("webhook"),
                    false,
                )
                .is_err(),
                "URL accepted: {bad}"
            );
        }
        let app_secret = test_secret("app-secret");
        let webhook = test_secret("webhook");
        let access = test_secret("access");
        let seed = test_seed();
        let config = QqConfig::new("1024", &app_secret, &webhook)
            .unwrap()
            .with_access_token(&access)
            .unwrap()
            .with_ed25519_seed_hex(&seed)
            .unwrap();
        let rendered = format!("{config:?}");
        for secret in [&app_secret, &webhook, &access, &seed] {
            assert!(!rendered.contains(secret), "secret leaked: {rendered}");
        }
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let adapter = QqAdapter::new(config, test_secret("pairing")).unwrap();
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&app_secret), "{rendered}");
        assert!(!rendered.contains(&access), "{rendered}");
        assert!(QqConfig::new("1024", "bad\r\nsecret", test_secret("webhook")).is_err());
        assert!(QqConfig::new("bad id", &app_secret, &webhook).is_err());
        assert!(
            QqConfig::new("1024", &app_secret, &webhook)
                .unwrap()
                .with_ed25519_seed_hex("not-hex")
                .is_err()
        );
    }

    #[test]
    fn default_config_uses_official_token_and_messaging_endpoints() {
        let config =
            QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook")).unwrap();
        assert_eq!(config.api_base(), DEFAULT_QQ_API_BASE);
        assert_eq!(config.api_base(), "https://api.sgroup.qq.com");
        assert_eq!(config.token_url(), DEFAULT_QQ_TOKEN_URL);
        assert_eq!(
            config.token_url(),
            "https://api.bot.qq.com/app/getAppAccessToken"
        );
        let token = build_token_url(config.token_url()).unwrap();
        assert_eq!(token.scheme(), "https");
        assert_eq!(token.host_str(), Some("api.bot.qq.com"));
        assert_eq!(token.path(), "/app/getAppAccessToken");
        let message =
            build_send_url(config.api_base(), &QqTarget::User("openid_1".to_owned())).unwrap();
        assert_eq!(message.scheme(), "https");
        assert_eq!(message.host_str(), Some("api.sgroup.qq.com"));

        let overridden = config
            .with_token_url("https://token.example.org/custom")
            .unwrap();
        assert_eq!(overridden.token_url(), "https://token.example.org/custom");
        assert!(
            overridden
                .clone()
                .with_token_url("http://token.example.org/custom")
                .is_err()
        );
        assert!(
            overridden
                .with_private_access(true)
                .with_token_url("http://127.0.0.1:9/app/getAppAccessToken")
                .is_ok()
        );
    }

    #[test]
    fn hmac_signatures_accept_fresh_and_reject_tampering_and_replay() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let body = br#"{"op":0,"t":"MESSAGE_CREATE"}"#;
        let timestamp = now.unix_timestamp().to_string();
        let signature = hmac_signature(secret.as_str(), &timestamp, body);
        assert!(adapter.verify_hmac_signature_at(&timestamp, body, &signature, now));
        // Replaying the exact verified webhook is rejected.
        assert!(!adapter.verify_hmac_signature_at(&timestamp, body, &signature, now));
        // Distinct fresh webhooks verify through the dispatch path, including
        // with surrounding signature whitespace.
        let timestamp_two = (now.unix_timestamp() + 1).to_string();
        let signature_two = hmac_signature(secret.as_str(), &timestamp_two, body);
        assert!(adapter.verify_webhook_signature_at(&timestamp_two, body, &signature_two, now));
        let timestamp_three = (now.unix_timestamp() + 2).to_string();
        let signature_three = hmac_signature(secret.as_str(), &timestamp_three, body);
        assert!(adapter.verify_webhook_signature_at(
            &timestamp_three,
            body,
            &format!(" {signature_three} "),
            now
        ));
        assert!(!adapter.verify_hmac_signature_at(&timestamp_three, body, "not-hex", now));
        assert!(!adapter.verify_hmac_signature_at(&timestamp_three, body, "", now));
        assert!(!adapter.verify_hmac_signature_at(
            &timestamp_three,
            body,
            &signature_three.repeat(8),
            now
        ));
        assert!(!adapter.verify_hmac_signature_at(
            &timestamp_three,
            br#"{"op":0,"t":"TAMPERED"}"#,
            &signature_three,
            now
        ));
        let stale = (now.unix_timestamp() - QQ_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature = hmac_signature(secret.as_str(), &stale, body);
        assert!(!adapter.verify_hmac_signature_at(&stale, body, &stale_signature, now));
        let future = (now.unix_timestamp() + QQ_MAX_CLOCK_SKEW_SECS + 1).to_string();
        let future_signature = hmac_signature(secret.as_str(), &future, body);
        assert!(!adapter.verify_hmac_signature_at(&future, body, &future_signature, now));
    }

    #[test]
    fn webhooks_outside_skew_window_and_replays_are_rejected() {
        let adapter = default_adapter();
        let secret = test_secret("webhook");
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let body = br#"{"op":0,"t":"MESSAGE_CREATE"}"#;
        // Boundary timestamps inside the +/-300 second window verify.
        for offset in [0, -QQ_MAX_CLOCK_SKEW_SECS, QQ_MAX_CLOCK_SKEW_SECS] {
            let timestamp = (now.unix_timestamp() + offset).to_string();
            let signature = hmac_signature(secret.as_str(), &timestamp, body);
            assert!(
                adapter.verify_hmac_signature_at(&timestamp, body, &signature, now),
                "timestamp with offset {offset} rejected"
            );
        }
        // Timestamps more than 300 seconds old or in the future are rejected.
        for offset in [-(QQ_MAX_CLOCK_SKEW_SECS + 1), QQ_MAX_CLOCK_SKEW_SECS + 1] {
            let timestamp = (now.unix_timestamp() + offset).to_string();
            let signature = hmac_signature(secret.as_str(), &timestamp, body);
            assert!(
                !adapter.verify_hmac_signature_at(&timestamp, body, &signature, now),
                "timestamp with offset {offset} accepted"
            );
        }
        // Invalid signature attempts do not pollute the replay cache.
        let timestamp = (now.unix_timestamp() + 100).to_string();
        let wrong = hmac_signature("wrong-secret", &timestamp, body);
        let zeros = "0".repeat(128);
        for bad in ["", "not-hex", zeros.as_str(), wrong.as_str()] {
            assert!(!adapter.verify_hmac_signature_at(&timestamp, body, bad, now));
        }
        let signature = hmac_signature(secret.as_str(), &timestamp, body);
        assert!(adapter.verify_hmac_signature_at(&timestamp, body, &signature, now));
        // The exact verified webhook cannot be replayed.
        assert!(!adapter.verify_hmac_signature_at(&timestamp, body, &signature, now));
    }

    #[test]
    fn replay_cache_prunes_expired_entries_and_evicts_oldest() {
        let cache = ReplayCache::new(QQ_REPLAY_TTL_SECS, 2);
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        assert!(cache.check_and_record("1000", b"body", b"sig-a", now));
        assert!(!cache.check_and_record("1000", b"body", b"sig-a", now));
        assert!(cache.check_and_record("1001", b"body", b"sig-b", now));
        // Exceeding the cap evicts the oldest entry, which can then be
        // recorded again.
        assert!(cache.check_and_record("1002", b"body", b"sig-c", now));
        assert!(cache.check_and_record("1000", b"body", b"sig-a", now));
        // Entries expire after the TTL and no longer block.
        let later = now + time::Duration::seconds(QQ_REPLAY_TTL_SECS + 1);
        assert!(cache.check_and_record("1000", b"body", b"sig-a", later));
        // Distinct tuples never collide.
        assert!(cache.check_and_record("1000", b"body", b"sig-d", later));
        assert!(cache.check_and_record("1000", b"other", b"sig-d", later));
    }

    #[test]
    fn ed25519_webhook_signatures_verify_and_reject_tampering() {
        let seed = test_seed();
        let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
            .unwrap()
            .with_ed25519_seed_hex(&seed)
            .unwrap();
        let adapter = QqAdapter::new(config, test_secret("pairing")).unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let body = br#"{"op":0,"t":"MESSAGE_CREATE"}"#;
        let seed_bytes: [u8; 32] = hex::decode(&seed).unwrap().try_into().unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let signature =
            hex::encode(ed25519_sign(&seed_bytes, &signed_message(&timestamp, body)).unwrap());
        assert!(adapter.verify_ed25519_signature_at(&timestamp, body, &signature, now));
        // Replaying the exact verified webhook is rejected.
        assert!(!adapter.verify_ed25519_signature_at(&timestamp, body, &signature, now));
        // A distinct fresh webhook verifies through the dispatch path.
        let timestamp_two = (now.unix_timestamp() + 1).to_string();
        let signature_two =
            hex::encode(ed25519_sign(&seed_bytes, &signed_message(&timestamp_two, body)).unwrap());
        assert!(adapter.verify_webhook_signature_at(&timestamp_two, body, &signature_two, now));
        assert!(!adapter.verify_ed25519_signature_at(&timestamp, body, &signature.repeat(2), now));
        assert!(!adapter.verify_ed25519_signature_at(
            &timestamp,
            br#"{"op":0,"t":"TAMPERED"}"#,
            &signature,
            now
        ));
        assert!(!adapter.verify_hmac_signature_at(&timestamp, body, &signature, now));
    }

    #[test]
    fn validation_challenge_is_disabled_by_default_and_opt_in_gated() {
        let seed = test_seed();
        let mut config =
            QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook")).unwrap();
        assert!(!config.allow_validation_challenge());
        config = config.with_ed25519_seed_hex(&seed).unwrap();
        let adapter = QqAdapter::new(config, test_secret("pairing")).unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let event_ts = now.unix_timestamp().to_string();
        let payload = serde_json::json!({
            "op": 13,
            "d": { "plain_token": "token_0123456789", "event_ts": event_ts }
        });
        // Disabled by default: every signing path fails closed.
        for result in [
            adapter.sign_validation_token(&event_ts, "token_0123456789"),
            adapter.sign_validation_token_at(&event_ts, "token_0123456789", now),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error}");
        }
        for result in [
            adapter.handle_validation_event(&payload),
            adapter.handle_validation_event_at(&payload, now),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error}");
        }
        // Opting in re-enables the signed challenge response.
        let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
            .unwrap()
            .with_ed25519_seed_hex(&seed)
            .unwrap()
            .with_validation_challenge(true);
        assert!(config.allow_validation_challenge());
        let adapter = QqAdapter::new(config, test_secret("pairing")).unwrap();
        let response = adapter
            .handle_validation_event_at(&payload, now)
            .unwrap()
            .unwrap();
        assert_eq!(response["plain_token"], "token_0123456789");
        let signature = response["signature"].as_str().unwrap();
        assert_eq!(signature.len(), 128);
        let public = adapter.ed25519_public_key_hex().unwrap();
        let public: [u8; 32] = hex::decode(public).unwrap().try_into().unwrap();
        let signature_bytes: [u8; 64] = hex::decode(signature).unwrap().try_into().unwrap();
        assert!(ed25519_verify(
            &public,
            signed_message(&event_ts, b"token_0123456789").as_slice(),
            &signature_bytes
        ));
        // Non-validation opcodes pass through unchanged.
        assert!(
            adapter
                .handle_validation_event_at(&serde_json::json!({ "op": 0 }), now)
                .unwrap()
                .is_none()
        );
        // Without a signing seed, challenge signing still fails closed.
        let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
            .unwrap()
            .with_validation_challenge(true);
        let no_seed = QqAdapter::new(config, test_secret("pairing")).unwrap();
        let error = no_seed
            .handle_validation_event_at(&payload, now)
            .unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error}");
    }

    #[test]
    fn validation_challenge_rejects_json_tokens_and_stale_timestamps() {
        let seed = test_seed();
        let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
            .unwrap()
            .with_ed25519_seed_hex(&seed)
            .unwrap()
            .with_validation_challenge(true);
        let adapter = QqAdapter::new(config, test_secret("pairing")).unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let event_ts = now.unix_timestamp().to_string();
        // JSON-shaped and grammar-violating tokens are rejected even when the
        // challenge path is opted in.
        let too_short = "a".repeat(15);
        let too_long = "a".repeat(129);
        for bad in [
            r#"{"op":13,"d":{"plain_token":"x"}}"#,
            r#"{"secret":"webhook"}"#,
            "",
            "short_token",
            "token with spaces",
            "token;extra",
            too_short.as_str(),
            too_long.as_str(),
        ] {
            let error = adapter
                .sign_validation_token_at(&event_ts, bad, now)
                .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
        // Stale event timestamps are rejected.
        let stale = (now.unix_timestamp() - QQ_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let error = adapter
            .sign_validation_token_at(&stale, "token_0123456789", now)
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        // Boundary grammar lengths are accepted.
        assert!(
            adapter
                .sign_validation_token_at(&event_ts, &"a".repeat(16), now)
                .is_ok()
        );
        assert!(
            adapter
                .sign_validation_token_at(&event_ts, &"a".repeat(128), now)
                .is_ok()
        );
        // A JSON-shaped plain_token inside an opcode 13 payload is rejected.
        let payload = serde_json::json!({
            "op": 13,
            "d": { "plain_token": r#"{"a":1}"#, "event_ts": event_ts }
        });
        let error = adapter
            .handle_validation_event_at(&payload, now)
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[test]
    fn inbound_parser_handles_group_channel_and_c2c_events() {
        let adapter = default_adapter();
        let group = serde_json::json!({
            "op": 0,
            "d": {
                "content": "group hello",
                "group_openid": "group_1",
                "timestamp": 1_700_000_000,
                "author": { "openid": "openid_1" }
            }
        });
        let channel = serde_json::json!({
            "op": 0,
            "d": {
                "content": "channel hello",
                "channel_id": "channel_1",
                "timestamp": 1_700_000_001,
                "author": { "openid": "openid_2" }
            }
        });
        let direct = serde_json::json!({
            "op": 0,
            "d": {
                "content": "direct hello",
                "timestamp": 1_700_000_002,
                "author": { "user_openid": "openid_3" }
            }
        });
        let malformed = serde_json::json!({
            "op": 0,
            "d": {
                "content": "bad",
                "group_openid": "../bad",
                "author": { "openid": "openid_4" }
            }
        });
        let messages = adapter
            .parse_webhook_events(&serde_json::json!([group, channel, direct, malformed]))
            .unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0].channel_id, "group:group_1");
        assert_eq!(messages[1].channel_id, "channel:channel_1");
        assert_eq!(messages[2].channel_id, "openid_3");
        assert_eq!(messages[0].sender_id, "openid_1");
        assert_eq!(messages[0].text, "group hello");
        assert_eq!(messages[0].timestamp.unix_timestamp(), 1_700_000_000);
        assert_eq!(
            adapter
                .parse_inbound_messages(&serde_json::json!({
                    "op": 13,
                    "d": { "plain_token": "x", "event_ts": "1" }
                }))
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
                "content": format!("hello {index}"),
                "author": { "openid": format!("openid_{index}") },
                "timestamp": 1_700_000_000 + index,
            })
        };
        let limit = i64::try_from(MAX_INBOUND_EVENTS).unwrap();
        let events: Vec<Value> = (0..limit).map(event).collect();
        assert_eq!(
            adapter
                .parse_inbound_events(&serde_json::json!([events.clone()]))
                .unwrap()
                .len(),
            MAX_INBOUND_EVENTS
        );
        let mut oversized = events;
        oversized.push(event(limit));
        let error = adapter
            .parse_inbound_events(&serde_json::json!([oversized]))
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let huge_text = serde_json::json!({
            "content": "a".repeat(MAX_INBOUND_TEXT_BYTES + 1),
            "author": { "openid": "openid_1" }
        });
        let error = adapter.parse_inbound_events(&huge_text).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let bounded = serde_json::json!({
            "content": "a".repeat(MAX_INBOUND_TEXT_BYTES),
            "author": { "openid": "openid_1" }
        });
        assert_eq!(adapter.parse_inbound_events(&bounded).unwrap().len(), 1);
    }

    #[test]
    fn pairing_gate_rejects_then_admits_senders() {
        let adapter = default_adapter();
        let message = InboundMessage::new(QQ_PLATFORM, "group:group_1", "openid_1", "hello");
        assert!(adapter.authorize_inbound(&message).is_err());
        let code = adapter.issue_pairing_code().unwrap();
        adapter.pair("openid_1", &code).unwrap();
        assert!(adapter.is_authorized("openid_1"));
        adapter.authorize_inbound(&message).unwrap();
        assert!(adapter.pair("openid_2", &code).is_err());
        let foreign = InboundMessage::new("other", "group:group_1", "openid_1", "hello");
        assert!(adapter.authorize_inbound(&foreign).is_err());
    }

    #[tokio::test]
    async fn send_rejects_bad_targets_and_media_without_network_io() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        for target in ["", " ", "../openid", "group:../bad", "channel:bad/1"] {
            assert!(
                adapter.send_message(target, "hello").await.is_err(),
                "target accepted: {target:?}"
            );
        }
        let mut message = OutboundMessage::new(QQ_PLATFORM, "group:group_1", "hello");
        message
            .media
            .push("https://example.com/chart.png".to_owned());
        let error = adapter.send(message).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(server.captured().len(), 0);
    }

    #[tokio::test]
    async fn send_chunks_utf8_text_for_group_and_channel_targets() {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server);
        let text = format!("{}{}", "a".repeat(QQ_MAX_MESSAGE_CHARS - 1), "é".repeat(2));
        adapter.send_message("group:group_1", &text).await.unwrap();
        adapter
            .send_message("channel:channel_1", "channel body")
            .await
            .unwrap();
        adapter
            .send_message("user:openid_1", "user body")
            .await
            .unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 4);
        assert_eq!(calls[0].path, "/v2/groups/group_1/messages");
        assert_eq!(calls[1].path, "/v2/groups/group_1/messages");
        assert_eq!(calls[2].path, "/channels/channel_1/messages");
        assert_eq!(calls[3].path, "/v2/users/openid_1/messages");
        let expected = format!("QQBot {}", test_secret("access"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.authorization.as_deref(), Some(expected.as_str()));
            assert_eq!(call.body["msg_type"], 0);
        }
        let joined: String = calls[..2]
            .iter()
            .map(|call| call.body["content"].as_str().unwrap())
            .collect();
        assert_eq!(joined, text);
    }

    #[tokio::test]
    async fn token_acquisition_uses_configured_token_url() {
        let server = MockServer::spawn_with_body(
            StatusCode::OK,
            r#"{"access_token":"test-access-placeholder","expires_in":7200,"code":0}"#,
        )
        .await;
        let api_base = format!("http://127.0.0.1:{}", server.address.port());
        let token_url = format!("{api_base}/app/getAppAccessToken");
        let config = QqConfig::new_with_private_access(
            api_base.as_str(),
            "1024",
            test_secret("app-secret"),
            test_secret("webhook"),
            true,
        )
        .unwrap()
        .with_token_url(token_url.as_str())
        .unwrap();
        let adapter = QqAdapter::new(config, test_secret("pairing")).unwrap();
        adapter
            .send_message("user:openid_1", "hello")
            .await
            .unwrap();
        let calls = server.captured();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].path, "/app/getAppAccessToken");
        assert_eq!(calls[0].body["appId"], "1024");
        assert_eq!(calls[1].path, "/v2/users/openid_1/messages");
        assert_eq!(
            calls[1].authorization.as_deref(),
            Some("QQBot test-access-placeholder")
        );
    }

    #[test]
    fn endpoint_builders_reject_path_injection() {
        let user = build_send_url(
            "https://example.org/gateway/",
            &QqTarget::User("openid_1".to_owned()),
        )
        .unwrap();
        assert_eq!(user.path(), "/gateway/v2/users/openid_1/messages");
        let group = build_send_url(
            "https://example.org/gateway/",
            &QqTarget::Group("group_1".to_owned()),
        )
        .unwrap();
        assert_eq!(group.path(), "/gateway/v2/groups/group_1/messages");
        let channel = build_send_url(
            "https://example.org/gateway/",
            &QqTarget::Channel("channel_1".to_owned()),
        )
        .unwrap();
        assert_eq!(channel.path(), "/gateway/channels/channel_1/messages");
        assert!(parse_target("group:../bad").is_err());
        assert!(parse_target("channel:bad/1").is_err());
        assert!(parse_target("user:bad?x=1").is_err());
    }
}
