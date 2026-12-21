//! QQ Bot Open API v2 adapter.
//!
//! [`QqAdapter`] verifies webhook signatures and delivers text through the
//! QQ Bot v2 message API:
//!
//! - webhook signatures support Ed25519 (pure Rust, no new Cargo dependency)
//!   and an HMAC-SHA256 bridge mode, both compared with
//!   [`Redactor::constant_time_eq`] after a bounded replay-window check;
//! - opcode 13 validation events are answered with an Ed25519 signature over
//!   `event_ts + plain_token` when a signing seed is configured;
//! - `openid`, `group_openid`, and `channel_id` values use strict bounded ASCII
//!   grammars before reaching a request path or body;
//! - the API base is SSRF-validated, resolved, and address-pinned with
//!   redirects disabled; the app secret, webhook secret, and access token are
//!   [`Zeroizing`];
//! - inbound senders are admitted only through a [`PairingGate`].

use std::fmt;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_gateway::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use hermes_security::{Redactor, SsrfPolicy};
use hmac::{Hmac, Mac};
use reqwest::header::{AUTHORIZATION, HeaderValue};
use serde_json::Value;
use sha2::{Digest, Sha256, Sha512};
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
pub const QQ_MAX_CLOCK_SKEW_SECS: i64 = 3_600;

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

/// Ed25519 field modulus `2^255 - 19`.
const ED25519_P: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFED,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
];

/// Ed25519 group order.
const ED25519_L: [u64; 4] = [
    0x5812_631A_5CF5_D3ED,
    0x14DE_F9DE_A2F7_9CD6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

/// Edwards curve constant `d = -121665 / 121666`.
const ED25519_D: [u64; 4] = [
    0x75EB_4DCA_1359_78A3,
    0x0070_0A4D_4141_D8AB,
    0x8CC7_4079_7779_E898,
    0x5203_6CEE_2B6F_FE73,
];

/// Twice the Edwards curve constant.
const ED25519_D2: [u64; 4] = [
    0xEBD6_9B94_26B2_F159,
    0x00E0_149A_8283_B156,
    0x198E_80F2_EEF3_D130,
    0x2406_D9DC_56DF_FCE7,
];

/// Square root of `-1` in the Ed25519 base field.
const ED25519_SQRT_M1: [u64; 4] = [
    0xC4EE_1B27_4A0E_A0B0,
    0x2F43_1806_AD2F_E478,
    0x2B4D_0099_3DFB_D7A7,
    0x2B83_2480_4FC1_DF0B,
];

/// Ed25519 base point in compressed Edwards form.
const ED25519_BASE: [u8; 32] = [
    0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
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
        let public_key = ed25519_public_key(&seed);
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
// Minimal pure-Rust Ed25519 (RFC 8032) implementation.
// ---------------------------------------------------------------------------

/// One element of the Ed25519 base field in four little-endian 64-bit limbs.
type Fe = [u64; 4];

/// One scalar modulo the Ed25519 group order.
type Scalar = [u64; 4];

/// Whether `a >= b` for canonical four-limb values.
fn limbs_ge(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for index in (0..4).rev() {
        if a[index] != b[index] {
            return a[index] > b[index];
        }
    }
    true
}

/// Subtract `b` from `a`, assuming `a >= b`.
fn limbs_sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut output = [0_u64; 4];
    let mut borrow = false;
    for index in 0..4 {
        let (value, first) = a[index].overflowing_sub(b[index]);
        let carry = u64::from(borrow);
        let (value, second) = value.overflowing_sub(carry);
        output[index] = value;
        borrow = first || second;
    }
    output
}

/// Canonical add modulo the Ed25519 field prime.
#[allow(clippy::cast_possible_truncation)]
fn fe_add(a: &Fe, b: &Fe) -> Fe {
    let mut output = [0_u64; 4];
    let mut carry = 0_u128;
    for index in 0..4 {
        let value = u128::from(a[index]) + u128::from(b[index]) + carry;
        output[index] = value as u64;
        carry = value >> 64;
    }
    if carry != 0 || limbs_ge(&output, &ED25519_P) {
        output = limbs_sub(&output, &ED25519_P);
    }
    output
}

/// Canonical subtract modulo the Ed25519 field prime.
fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    if limbs_ge(a, b) {
        limbs_sub(a, b)
    } else {
        let difference = limbs_sub(b, a);
        limbs_sub(&ED25519_P, &difference)
    }
}

/// Canonical negation modulo the Ed25519 field prime.
fn fe_neg(a: &Fe) -> Fe {
    if *a == [0_u64; 4] {
        [0_u64; 4]
    } else {
        limbs_sub(&ED25519_P, a)
    }
}

/// Reduce a 512-bit little-endian product modulo `2^255 - 19`.
fn fe_reduce_wide(wide: &[u64; 8]) -> Fe {
    let mut remainder = [0_u64; 4];
    for bit in (0..512).rev() {
        let word = bit / 64;
        let shift = bit % 64;
        let value = (wide[word] >> shift) & 1;
        let mut shifted = [0_u64; 4];
        let mut carry = value;
        for index in 0..4 {
            let next = remainder[index] >> 63;
            shifted[index] = (remainder[index] << 1) | carry;
            carry = next;
        }
        remainder = shifted;
        if limbs_ge(&remainder, &ED25519_P) {
            remainder = limbs_sub(&remainder, &ED25519_P);
        }
    }
    remainder
}

/// Field multiplication modulo `2^255 - 19`.
#[allow(clippy::cast_possible_truncation)]
fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    let mut wide = [0_u64; 8];
    for (left, left_limb) in a.iter().enumerate() {
        let mut carry = 0_u128;
        for (right, right_limb) in b.iter().enumerate() {
            let index = left + right;
            let value =
                u128::from(*left_limb) * u128::from(*right_limb) + u128::from(wide[index]) + carry;
            wide[index] = value as u64;
            carry = value >> 64;
        }
        let mut index = left + 4;
        while carry != 0 && index < 8 {
            let value = u128::from(wide[index]) + carry;
            wide[index] = value as u64;
            carry = value >> 64;
            index += 1;
        }
    }
    fe_reduce_wide(&wide)
}

/// Field squaring.
fn fe_sq(a: &Fe) -> Fe {
    fe_mul(a, a)
}

/// Field exponentiation with a 256-bit little-endian exponent.
fn fe_pow(base: &Fe, exponent: &[u64; 4]) -> Fe {
    let mut result = [1_u64, 0, 0, 0];
    let mut power = *base;
    for bit in 0..256 {
        let word = bit / 64;
        let shift = bit % 64;
        if (exponent[word] >> shift) & 1 == 1 {
            result = fe_mul(&result, &power);
        }
        power = fe_sq(&power);
    }
    result
}

/// Field inversion by Fermat's little theorem.
fn fe_inv(a: &Fe) -> Fe {
    let mut exponent = ED25519_P;
    exponent[0] = exponent[0].wrapping_sub(2);
    fe_pow(a, &exponent)
}

/// Whether a field element is zero.
fn fe_is_zero(a: &Fe) -> bool {
    *a == [0_u64; 4]
}

/// Encode a canonical field element as 32 little-endian bytes.
fn fe_to_bytes(value: &Fe) -> [u8; 32] {
    let mut output = [0_u8; 32];
    for (index, limb) in value.iter().enumerate() {
        let offset = index * 8;
        output[offset..offset + 8].copy_from_slice(&limb.to_le_bytes());
    }
    output
}

/// Decode 32 little-endian bytes as a canonical field element.
fn fe_from_bytes(bytes: &[u8; 32]) -> Option<Fe> {
    let mut limbs = [0_u64; 4];
    for (index, limb) in limbs.iter_mut().enumerate() {
        let offset = index * 8;
        let mut word = [0_u8; 8];
        word.copy_from_slice(&bytes[offset..offset + 8]);
        *limb = u64::from_le_bytes(word);
    }
    if limbs_ge(&limbs, &ED25519_P) {
        None
    } else {
        Some(limbs)
    }
}

/// Extended Edwards coordinates.
#[derive(Clone, Copy)]
struct EdwardsPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

/// Point at infinity in extended coordinates.
fn point_identity() -> EdwardsPoint {
    EdwardsPoint {
        x: [0_u64; 4],
        y: [1_u64, 0, 0, 0],
        z: [1_u64, 0, 0, 0],
        t: [0_u64; 4],
    }
}

/// Complete Edwards point addition.
fn point_add(left: &EdwardsPoint, right: &EdwardsPoint) -> EdwardsPoint {
    let diff_prod = fe_mul(&fe_sub(&left.y, &left.x), &fe_sub(&right.y, &right.x));
    let sum_prod = fe_mul(&fe_add(&left.y, &left.x), &fe_add(&right.y, &right.x));
    let t_prod = fe_mul(&ED25519_D2, &fe_mul(&left.t, &right.t));
    let z_prod = fe_mul(&[2_u64, 0, 0, 0], &fe_mul(&left.z, &right.z));
    let e_term = fe_sub(&sum_prod, &diff_prod);
    let f_term = fe_sub(&z_prod, &t_prod);
    let g_term = fe_add(&z_prod, &t_prod);
    let h_term = fe_add(&sum_prod, &diff_prod);
    EdwardsPoint {
        x: fe_mul(&e_term, &f_term),
        y: fe_mul(&g_term, &h_term),
        t: fe_mul(&e_term, &h_term),
        z: fe_mul(&f_term, &g_term),
    }
}

/// Scalar multiplication by double-and-add.
fn point_mul(point: &EdwardsPoint, scalar: &Scalar) -> EdwardsPoint {
    let mut result = point_identity();
    for bit in (0..256).rev() {
        result = point_add(&result, &result);
        let word = bit / 64;
        let shift = bit % 64;
        if (scalar[word] >> shift) & 1 == 1 {
            result = point_add(&result, point);
        }
    }
    result
}

/// Decode a compressed Edwards point, rejecting non-canonical encodings.
fn point_decode(encoded: &[u8; 32]) -> Option<EdwardsPoint> {
    let sign = encoded[31] >> 7;
    let mut y_bytes = *encoded;
    y_bytes[31] &= 0x7f;
    let y = fe_from_bytes(&y_bytes)?;
    let y_squared = fe_sq(&y);
    let numerator = fe_sub(&y_squared, &[1_u64, 0, 0, 0]);
    let denominator = fe_add(&fe_mul(&ED25519_D, &y_squared), &[1_u64, 0, 0, 0]);
    let denominator_squared = fe_sq(&denominator);
    let denominator_cubed = fe_mul(&denominator_squared, &denominator);
    let denominator_seventh = fe_mul(&fe_sq(&denominator_cubed), &denominator);
    let power = [
        0xFFFF_FFFF_FFFF_FFFD,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF,
        0x0FFF_FFFF_FFFF_FFFF,
    ];
    let root = fe_mul(
        &fe_mul(&numerator, &denominator_cubed),
        &fe_pow(&fe_mul(&numerator, &denominator_seventh), &power),
    );
    let check = fe_mul(&denominator, &fe_sq(&root));
    let mut x = if check == numerator {
        root
    } else {
        fe_mul(&root, &ED25519_SQRT_M1)
    };
    if fe_mul(&denominator, &fe_sq(&x)) != numerator {
        return None;
    }
    if fe_is_zero(&x) && sign == 1 {
        return None;
    }
    if (fe_to_bytes(&x)[0] & 1) != sign {
        x = fe_neg(&x);
    }
    let t = fe_mul(&x, &y);
    Some(EdwardsPoint {
        x,
        y,
        z: [1_u64, 0, 0, 0],
        t,
    })
}

/// Re-encode a point in compressed Edwards form.
fn point_encode(point: &EdwardsPoint) -> [u8; 32] {
    let z_inverse = fe_inv(&point.z);
    let x = fe_mul(&point.x, &z_inverse);
    let y = fe_mul(&point.y, &z_inverse);
    let mut encoded = fe_to_bytes(&y);
    encoded[31] |= (fe_to_bytes(&x)[0] & 1) << 7;
    encoded
}

/// Projective point equality without normalizing either operand.
fn point_eq(left: &EdwardsPoint, right: &EdwardsPoint) -> bool {
    fe_mul(&left.x, &right.z) == fe_mul(&right.x, &left.z)
        && fe_mul(&left.y, &right.z) == fe_mul(&right.y, &left.z)
}

/// Reduce a little-endian byte string modulo the Ed25519 group order.
fn scalar_reduce(bytes: &[u8]) -> Scalar {
    let mut remainder = [0_u64; 4];
    for bit in (0..bytes.len() * 8).rev() {
        let byte = bytes[bit / 8];
        let value = (byte >> (bit % 8)) & 1;
        let mut shifted = [0_u64; 4];
        let mut carry = u64::from(value);
        for index in 0..4 {
            let next = remainder[index] >> 63;
            shifted[index] = (remainder[index] << 1) | carry;
            carry = next;
        }
        remainder = shifted;
        if limbs_ge(&remainder, &ED25519_L) {
            remainder = limbs_sub(&remainder, &ED25519_L);
        }
    }
    remainder
}

/// Add two scalars modulo the group order.
#[allow(clippy::cast_possible_truncation)]
fn scalar_add(a: &Scalar, b: &Scalar) -> Scalar {
    let mut output = [0_u64; 4];
    let mut carry = 0_u128;
    for index in 0..4 {
        let value = u128::from(a[index]) + u128::from(b[index]) + carry;
        output[index] = value as u64;
        carry = value >> 64;
    }
    if carry != 0 || limbs_ge(&output, &ED25519_L) {
        output = limbs_sub(&output, &ED25519_L);
    }
    output
}

/// Multiply two scalars modulo the group order.
fn scalar_mul(a: &Scalar, b: &Scalar) -> Scalar {
    let mut result = [0_u64; 4];
    for bit in (0..256).rev() {
        result = scalar_add(&result, &result);
        let word = bit / 64;
        let shift = bit % 64;
        if (b[word] >> shift) & 1 == 1 {
            result = scalar_add(&result, a);
        }
    }
    result
}

/// Clamp an Ed25519 seed hash into the secret scalar bytes.
fn clamp_scalar(mut bytes: [u8; 32]) -> [u8; 32] {
    bytes[0] &= 0xf8;
    bytes[31] &= 63;
    bytes[31] |= 64;
    bytes
}

/// Derive the Ed25519 public key from a 32-byte seed.
fn ed25519_public_key(seed: &[u8; 32]) -> [u8; 32] {
    let digest = Sha512::digest(seed);
    let mut scalar_bytes = [0_u8; 32];
    scalar_bytes.copy_from_slice(&digest[..32]);
    let scalar_bytes = clamp_scalar(scalar_bytes);
    let scalar = scalar_reduce(&scalar_bytes);
    let Some(base) = point_decode(&ED25519_BASE) else {
        return [0_u8; 32];
    };
    point_encode(&point_mul(&base, &scalar))
}

/// Verify an Ed25519 signature over `message`.
fn ed25519_verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let mut scalar = [0_u64; 4];
    for (index, limb) in scalar.iter_mut().enumerate() {
        let offset = 32 + index * 8;
        let mut word = [0_u8; 8];
        word.copy_from_slice(&signature[offset..offset + 8]);
        *limb = u64::from_le_bytes(word);
    }
    if limbs_ge(&scalar, &ED25519_L) {
        return false;
    }
    let Some(public_point) = point_decode(public_key) else {
        return false;
    };
    let identity = point_identity();
    if point_eq(&public_point, &identity) {
        return false;
    }
    let mut encoded_r = [0_u8; 32];
    encoded_r.copy_from_slice(&signature[..32]);
    let Some(r_point) = point_decode(&encoded_r) else {
        return false;
    };
    if point_eq(&r_point, &identity) {
        return false;
    }
    let mut hasher = Sha512::new();
    hasher.update(encoded_r);
    hasher.update(public_key);
    hasher.update(message);
    let digest = hasher.finalize();
    let k = scalar_reduce(digest.as_slice());
    let Some(base) = point_decode(&ED25519_BASE) else {
        return false;
    };
    let left = point_mul(&base, &scalar);
    let right = point_add(&r_point, &point_mul(&public_point, &k));
    point_eq(&left, &right)
}

/// Sign a message with a 32-byte Ed25519 seed.
fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let digest = Sha512::digest(seed);
    let mut scalar_bytes = [0_u8; 32];
    scalar_bytes.copy_from_slice(&digest[..32]);
    let scalar_bytes = clamp_scalar(scalar_bytes);
    let scalar = scalar_reduce(&scalar_bytes);
    let prefix = &digest[32..];
    let Some(base) = point_decode(&ED25519_BASE) else {
        return [0_u8; 64];
    };
    let public_key = point_encode(&point_mul(&base, &scalar));
    let mut nonce_hasher = Sha512::new();
    nonce_hasher.update(prefix);
    nonce_hasher.update(message);
    let nonce_digest = nonce_hasher.finalize();
    let nonce = scalar_reduce(nonce_digest.as_slice());
    let encoded_r = point_encode(&point_mul(&base, &nonce));
    let mut challenge_hasher = Sha512::new();
    challenge_hasher.update(encoded_r);
    challenge_hasher.update(public_key);
    challenge_hasher.update(message);
    let challenge_digest = challenge_hasher.finalize();
    let challenge = scalar_reduce(challenge_digest.as_slice());
    let s = scalar_add(&nonce, &scalar_mul(&challenge, &scalar));
    let mut signature = [0_u8; 64];
    signature[..32].copy_from_slice(&encoded_r);
    signature[32..].copy_from_slice(&fe_to_bytes(&s));
    signature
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
            && point_decode(public_key).is_none()
        {
            return Err(HermesError::Validation(
                "qq ed25519 public key is not a valid curve point".to_owned(),
            ));
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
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
        if !timestamp_is_fresh(timestamp, now) {
            return false;
        }
        let mut message = Vec::with_capacity(timestamp.len().saturating_add(body.len()));
        message.extend_from_slice(timestamp.trim().as_bytes());
        message.extend_from_slice(body);
        ed25519_verify(public_key, &message, &signature)
    }

    /// Verify an HMAC-SHA256 webhook signature over `timestamp + body`.
    pub fn verify_hmac_signature_at(
        &self,
        timestamp: &str,
        body: &[u8],
        signature: &str,
        now: OffsetDateTime,
    ) -> bool {
        let signature = signature.trim();
        if signature.is_empty()
            || signature.len() > MAX_SIGNATURE_CHARS
            || !timestamp_is_fresh(timestamp, now)
        {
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
        mac.update(timestamp.trim().as_bytes());
        mac.update(body);
        let expected = mac.finalize().into_bytes();
        Redactor::constant_time_eq(expected.as_slice(), provided.as_slice())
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

    /// Sign an opcode 13 `plain_token` with the configured Ed25519 seed.
    pub fn sign_validation_token(&self, event_ts: &str, plain_token: &str) -> HermesResult<String> {
        let event_ts = event_ts.trim();
        let plain_token = plain_token.trim();
        if event_ts.is_empty()
            || event_ts.len() > MAX_VALIDATION_TOKEN_CHARS
            || !event_ts.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(HermesError::Validation(
                "qq validation event_ts must be numeric".to_owned(),
            ));
        }
        if plain_token.is_empty()
            || plain_token.len() > MAX_VALIDATION_TOKEN_CHARS
            || plain_token.chars().any(char::is_control)
        {
            return Err(HermesError::Validation(
                "qq validation plain_token must be non-empty and bounded".to_owned(),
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
        Ok(hex::encode(ed25519_sign(seed, &message)))
    }

    /// Handle a QQ opcode 13 validation event.
    ///
    /// Returns `None` for other opcodes. A validation event without a signing
    /// seed fails closed.
    pub fn handle_validation_event(&self, payload: &Value) -> HermesResult<Option<Value>> {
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
        let signature = self.sign_validation_token(event_ts, plain_token)?;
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
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        if payload.get("op").and_then(Value::as_i64) == Some(VALIDATION_OPCODE) {
            return Ok(messages);
        }
        if let Some(items) = payload.as_array() {
            for item in items {
                if item.get("op").and_then(Value::as_i64) == Some(VALIDATION_OPCODE) {
                    continue;
                }
                let data = item.get("d").unwrap_or(item);
                if let Some(nested) = data.as_array() {
                    for event in nested {
                        Self::parse_one_event(event, &mut messages);
                    }
                } else {
                    Self::parse_one_event(data, &mut messages);
                }
            }
        } else {
            let data = payload.get("d").unwrap_or(payload);
            if let Some(items) = data.as_array() {
                for item in items {
                    Self::parse_one_event(item, &mut messages);
                }
            } else {
                Self::parse_one_event(data, &mut messages);
            }
        }
        Ok(messages)
    }

    /// Alias for [`QqAdapter::parse_inbound_events`].
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_inbound_events(payload)
    }

    /// Parse one QQ event object, skipping malformed payloads.
    fn parse_one_event(event: &Value, messages: &mut Vec<InboundMessage>) {
        let text = event
            .get("content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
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
            return;
        }
        let (Some(text), Some(sender)) = (text, sender) else {
            return;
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
        let body = read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await;
        if !status.is_success() {
            let preview = scrub_qq_error(&body, &self.config, empty_token.as_str());
            return Err(HermesError::Provider(format!(
                "qq access token returned HTTP {status}: {preview}"
            )));
        }
        let parsed = serde_json::from_str::<Value>(&body).map_err(|_| {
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

    #[test]
    fn ed25519_matches_rfc8032_test_vector() {
        let seed: [u8; 32] =
            hex::decode("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
                .unwrap()
                .try_into()
                .unwrap();
        let expected_public =
            hex::decode("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
                .unwrap();
        assert_eq!(
            ed25519_public_key(&seed).as_slice(),
            expected_public.as_slice()
        );
        let signature = ed25519_sign(&seed, b"");
        assert_eq!(
            hex::encode(signature),
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );
        let public: [u8; 32] = expected_public.try_into().unwrap();
        assert!(ed25519_verify(&public, b"", &signature));
        assert!(!ed25519_verify(&public, b"tampered", &signature));
        let mut tampered = signature;
        tampered[0] ^= 1;
        assert!(!ed25519_verify(&public, b"", &tampered));
    }

    #[test]
    fn ed25519_rejects_non_canonical_public_keys() {
        let mut invalid = [0xFF_u8; 32];
        invalid[31] = 0x7F;
        let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
            .unwrap()
            .with_ed25519_public_key_hex(hex::encode(invalid))
            .unwrap();
        assert!(QqAdapter::new(config, test_secret("pairing")).is_err());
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
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let timestamp = now.unix_timestamp().to_string();
        let body = br#"{"op":0,"t":"MESSAGE_CREATE"}"#;
        let signature = hmac_signature(test_secret("webhook").as_str(), &timestamp, body);
        assert!(adapter.verify_hmac_signature_at(&timestamp, body, &signature, now));
        assert!(adapter.verify_webhook_signature_at(&timestamp, body, &signature, now));
        assert!(adapter.verify_webhook_signature_at(
            &timestamp,
            body,
            &format!(" {signature} "),
            now
        ));
        assert!(!adapter.verify_hmac_signature_at(&timestamp, body, "not-hex", now));
        assert!(!adapter.verify_hmac_signature_at(&timestamp, body, "", now));
        assert!(!adapter.verify_hmac_signature_at(&timestamp, body, &signature.repeat(8), now));
        assert!(!adapter.verify_hmac_signature_at(
            &timestamp,
            br#"{"op":0,"t":"TAMPERED"}"#,
            &signature,
            now
        ));
        let stale = (now.unix_timestamp() - QQ_MAX_CLOCK_SKEW_SECS - 1).to_string();
        let stale_signature = hmac_signature(test_secret("webhook").as_str(), &stale, body);
        assert!(!adapter.verify_hmac_signature_at(&stale, body, &stale_signature, now));
        let future = (now.unix_timestamp() + QQ_MAX_CLOCK_SKEW_SECS + 1).to_string();
        let future_signature = hmac_signature(test_secret("webhook").as_str(), &future, body);
        assert!(!adapter.verify_hmac_signature_at(&future, body, &future_signature, now));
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
        let timestamp = now.unix_timestamp().to_string();
        let body = br#"{"op":0,"t":"MESSAGE_CREATE"}"#;
        let seed_bytes: [u8; 32] = hex::decode(&seed).unwrap().try_into().unwrap();
        let mut message = Vec::new();
        message.extend_from_slice(timestamp.as_bytes());
        message.extend_from_slice(body);
        let signature = hex::encode(ed25519_sign(&seed_bytes, &message));
        assert!(adapter.verify_ed25519_signature_at(&timestamp, body, &signature, now));
        assert!(adapter.verify_webhook_signature_at(&timestamp, body, &signature, now));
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
    fn validation_opcode_returns_signed_challenge() {
        let seed = test_seed();
        let config = QqConfig::new("1024", test_secret("app-secret"), test_secret("webhook"))
            .unwrap()
            .with_ed25519_seed_hex(&seed)
            .unwrap();
        let adapter = QqAdapter::new(config, test_secret("pairing")).unwrap();
        let payload = serde_json::json!({
            "op": 13,
            "d": { "plain_token": "token-1", "event_ts": "1700000000" }
        });
        let response = adapter.handle_validation_event(&payload).unwrap().unwrap();
        assert_eq!(response["plain_token"], "token-1");
        let signature = response["signature"].as_str().unwrap();
        assert_eq!(signature.len(), 128);
        let public = adapter.ed25519_public_key_hex().unwrap();
        let public: [u8; 32] = hex::decode(public).unwrap().try_into().unwrap();
        let signature_bytes: [u8; 64] = hex::decode(signature).unwrap().try_into().unwrap();
        assert!(ed25519_verify(
            &public,
            b"1700000000token-1",
            &signature_bytes
        ));
        assert!(
            adapter
                .handle_validation_event(&serde_json::json!({ "op": 0 }))
                .unwrap()
                .is_none()
        );
        assert!(
            adapter
                .handle_validation_event(&serde_json::json!({
                    "op": 13,
                    "d": { "plain_token": "", "event_ts": "1" }
                }))
                .is_err()
        );
        let no_seed = default_adapter();
        assert!(no_seed.handle_validation_event(&payload).is_err());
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
