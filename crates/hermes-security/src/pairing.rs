//! Time-limited device/DM pairing codes for messaging platforms.
//!
//! [`PairingGate`] issues 8-character alphanumeric pairing codes derived from an
//! HMAC-SHA256 of a process secret under a per-issue nonce, so codes cannot be
//! predicted without the secret. Verification compares HMAC digests in constant
//! time, codes are single-use and expire after a configurable TTL, and too many
//! failed attempts lock the gate for the rest of its lifetime (fail closed).
//! Successfully paired senders are remembered in per-platform allowlists.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use chrono::{DateTime, Duration, Utc};
use hermes_core::HermesResult;
use hmac::{Hmac, Mac};
use sha2::Sha256;
use zeroize::Zeroizing;

use crate::SecurityViolation;
use crate::redact::Redactor;

/// HMAC-SHA256 keyed hasher type used for all pairing derivations.
type HmacSha256 = Hmac<Sha256>;

/// Default validity window of a pairing code, in seconds.
pub const DEFAULT_TTL_SECS: i64 = 300;

/// Default number of failed verification attempts before the gate locks.
pub const DEFAULT_MAX_ATTEMPTS: u32 = 5;

/// Upper bound on a pairing code's validity window, in seconds (one week).
const MAX_TTL_SECS: i64 = 604_800;

/// Upper bound on concurrently valid (unexpired, unused) pairing codes.
const MAX_OUTSTANDING_CODES: usize = 16;

/// Length of a pairing code in characters.
const CODE_LENGTH: usize = 8;

/// Alphabet for pairing codes: digits followed by upper- and lower-case letters.
const ALPHANUMERIC: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// One issued-but-unconsumed pairing code, stored as its verification digest.
struct OutstandingCode {
    /// Hex HMAC-SHA256 digest of the code under the gate secret (never the code).
    digest: String,
    /// Instant after which the code no longer verifies.
    expires_at: DateTime<Utc>,
}

/// Time-limited, attempt-limited pairing gate for DM platforms.
pub struct PairingGate {
    secret: Zeroizing<Vec<u8>>,
    ttl_secs: i64,
    max_attempts: u32,
    failed_attempts: u32,
    locked: bool,
    outstanding: Vec<OutstandingCode>,
    counter: u64,
    allowlist: BTreeMap<String, BTreeSet<String>>,
}

impl PairingGate {
    /// Create a gate with the default 5-minute TTL and 5-attempt lockout threshold.
    ///
    /// Returns an error when `secret` is empty.
    pub fn new(secret: impl Into<Vec<u8>>) -> HermesResult<Self> {
        Self::with_policy(secret, DEFAULT_TTL_SECS, DEFAULT_MAX_ATTEMPTS)
    }

    /// Create a gate with an explicit code TTL and lockout threshold.
    ///
    /// `ttl_secs` must be within `0..=604_800` (zero expires codes immediately) and
    /// `max_attempts` at least one; an empty `secret` is rejected.
    pub fn with_policy(
        secret: impl Into<Vec<u8>>,
        ttl_secs: i64,
        max_attempts: u32,
    ) -> HermesResult<Self> {
        let secret = secret.into();
        if secret.is_empty() {
            return Err(SecurityViolation::Pairing(
                "pairing secret key must not be empty".to_owned(),
            )
            .into());
        }
        if !(0..=MAX_TTL_SECS).contains(&ttl_secs) {
            return Err(SecurityViolation::Pairing(format!(
                "pairing TTL must be within 0..={MAX_TTL_SECS} seconds"
            ))
            .into());
        }
        if max_attempts == 0 {
            return Err(SecurityViolation::Pairing(
                "pairing max attempts must be at least one".to_owned(),
            )
            .into());
        }
        Ok(Self {
            secret: Zeroizing::new(secret),
            ttl_secs,
            max_attempts,
            failed_attempts: 0,
            locked: false,
            outstanding: Vec::new(),
            counter: 0,
            allowlist: BTreeMap::new(),
        })
    }

    /// Issue a fresh 8-character alphanumeric pairing code valid for the gate TTL.
    ///
    /// Codes are derived from `HMAC-SHA256(secret, "hermes-pairing-issue:<counter>:<now>")`
    /// and only their verification digest is retained. Fails closed once the gate is
    /// locked or too many codes are outstanding.
    pub fn issue_code(&mut self) -> HermesResult<String> {
        if self.locked {
            return Err(SecurityViolation::Pairing(
                "pairing gate is locked after too many failed attempts".to_owned(),
            )
            .into());
        }
        let now = Utc::now();
        self.outstanding.retain(|code| code.expires_at > now);
        if self.outstanding.len() >= MAX_OUTSTANDING_CODES {
            return Err(SecurityViolation::Pairing(format!(
                "too many outstanding pairing codes (max {MAX_OUTSTANDING_CODES})"
            ))
            .into());
        }
        let nonce = format!("{}:{}", self.counter, now.timestamp_micros());
        self.counter += 1;
        let tag = hmac_digest(&self.secret, &format!("hermes-pairing-issue:{nonce}"))?;
        let mut code = String::with_capacity(CODE_LENGTH);
        for byte in tag.iter().take(CODE_LENGTH) {
            code.push(ALPHANUMERIC[usize::from(*byte) % ALPHANUMERIC.len()] as char);
        }
        let digest = hex::encode(hmac_digest(
            &self.secret,
            &format!("hermes-pairing-verify:{code}"),
        )?);
        self.outstanding.push(OutstandingCode {
            digest,
            expires_at: now + Duration::seconds(self.ttl_secs),
        });
        Ok(code)
    }

    /// Verify `code` and, on success, add `sender_id` to `platform`'s allowlist.
    ///
    /// Verification compares the HMAC digest of the presented code against every
    /// outstanding digest in constant time. Codes are single-use; a wrong or expired
    /// code counts as a failed attempt, and once `max_attempts` failures accumulate the
    /// gate locks permanently (fail closed).
    pub fn pair(&mut self, platform: &str, sender_id: &str, code: &str) -> HermesResult<()> {
        if self.locked {
            tracing::warn!(platform, "pairing attempt on locked gate");
            return Err(SecurityViolation::Pairing(
                "pairing gate is locked after too many failed attempts".to_owned(),
            )
            .into());
        }
        validate_identity("platform", platform)?;
        validate_identity("sender id", sender_id)?;

        let now = Utc::now();
        self.outstanding.retain(|issued| issued.expires_at > now);
        let presented = hex::encode(hmac_digest(
            &self.secret,
            &format!("hermes-pairing-verify:{code}"),
        )?);

        let Some(index) = self.outstanding.iter().position(|issued| {
            Redactor::constant_time_eq(issued.digest.as_bytes(), presented.as_bytes())
        }) else {
            self.failed_attempts += 1;
            tracing::warn!(
                attempt = self.failed_attempts,
                platform,
                "pairing code rejected"
            );
            if self.failed_attempts >= self.max_attempts {
                self.locked = true;
                self.outstanding.clear();
                tracing::warn!("pairing gate locked after repeated verification failures");
            }
            return Err(
                SecurityViolation::Pairing("invalid or expired pairing code".to_owned()).into(),
            );
        };

        self.outstanding.remove(index);
        self.failed_attempts = 0;
        self.allowlist
            .entry(platform.to_owned())
            .or_default()
            .insert(sender_id.to_owned());
        Ok(())
    }

    /// Whether `sender_id` has been paired on `platform`.
    pub fn is_authorized(&self, platform: &str, sender_id: &str) -> bool {
        self.allowlist
            .get(platform)
            .is_some_and(|senders| senders.contains(sender_id))
    }

    /// Revoke `sender_id`'s pairing on `platform`; returns whether a pairing existed.
    pub fn revoke(&mut self, platform: &str, sender_id: &str) -> bool {
        let Some(senders) = self.allowlist.get_mut(platform) else {
            return false;
        };
        let removed = senders.remove(sender_id);
        if senders.is_empty() {
            self.allowlist.remove(platform);
        }
        removed
    }

    /// Whether the gate is permanently locked from too many failed attempts.
    pub fn is_locked(&self) -> bool {
        self.locked
    }
}

impl fmt::Debug for PairingGate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairingGate")
            .field("ttl_secs", &self.ttl_secs)
            .field("max_attempts", &self.max_attempts)
            .field("failed_attempts", &self.failed_attempts)
            .field("locked", &self.locked)
            .field("outstanding", &self.outstanding.len())
            .finish_non_exhaustive()
    }
}

/// Compute the HMAC-SHA256 of `context` keyed by `secret`.
fn hmac_digest(secret: &[u8], context: &str) -> HermesResult<Vec<u8>> {
    let mut mac = HmacSha256::new_from_slice(secret)
        .map_err(|err| SecurityViolation::Pairing(format!("HMAC secret was rejected: {err}")))?;
    mac.update(context.as_bytes());
    Ok(mac.finalize().into_bytes().to_vec())
}

/// Reject empty, oversized, or control-character pairing identities.
fn validate_identity(kind: &str, value: &str) -> HermesResult<()> {
    if value.is_empty() || value.len() > 128 || value.chars().any(char::is_control) {
        return Err(SecurityViolation::Pairing(format!(
            "{kind} must be 1..=128 characters without control characters"
        ))
        .into());
    }
    Ok(())
}
