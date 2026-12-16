//! Credential rotation and retry policy helpers for provider backends.
#![forbid(unsafe_code)]

use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use reqwest::header::{HeaderMap, RETRY_AFTER};
use zeroize::Zeroizing;

/// Provider reset wait beyond which a long first HTTP 429 may rotate immediately.
pub const LIVE_RETRY_WAIT_CAP: Duration = Duration::from_secs(60);

/// Maximum cooldown duration accepted from a provider `Retry-After` header (24 hours).
pub const MAX_RETRY_AFTER_COOLDOWN: Duration = Duration::from_hours(24);

/// One credential and the constraints under which it may serve a provider session.
#[derive(Clone)]
pub struct PooledCredential {
    key: Zeroizing<String>,
    base_url: Option<String>,
    opted_out: bool,
}

impl std::fmt::Debug for PooledCredential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PooledCredential")
            .field("key", &"[REDACTED]")
            .field("base_url", &self.base_url)
            .field("opted_out", &self.opted_out)
            .finish()
    }
}

impl PooledCredential {
    /// Construct an endpoint-unconstrained, opted-in credential.
    pub fn new(key: Zeroizing<String>) -> Self {
        Self {
            key,
            base_url: None,
            opted_out: false,
        }
    }

    /// Restrict this credential to a provider base URL or one of its descendants.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let normalized = base_url.into();
        let normalized = normalized.trim().trim_end_matches('/').to_owned();
        self.base_url = (!normalized.is_empty()).then_some(normalized);
        self
    }

    /// Mark whether the credential's owner opted it out of pool selection.
    pub fn with_opted_out(mut self, opted_out: bool) -> Self {
        self.opted_out = opted_out;
        self
    }
}

/// Thread-safe round-robin pool of provider credentials.
pub struct CredentialPool {
    /// Credential entries and rotation cursor.
    state: Mutex<PoolState>,
}

impl std::fmt::Debug for CredentialPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CredentialPool")
            .field("len", &self.len())
            .finish()
    }
}

/// Mutable credential-pool state.
struct PoolState {
    /// Credentials in rotation order.
    entries: Vec<CredentialEntry>,
    /// Index of the next candidate to inspect.
    cursor: usize,
}

/// A credential plus its optional cooldown deadline.
struct CredentialEntry {
    /// Secret API key, zeroized when dropped.
    key: Zeroizing<String>,
    /// Instant after which the credential may be reused.
    cooldown_until: Option<DateTime<Utc>>,
    /// Provider base URL this credential is allowed to serve.
    base_url: Option<String>,
    /// Whether the credential's owner removed it from pool selection.
    opted_out: bool,
}

impl CredentialEntry {
    fn serves_endpoint(&self, session_endpoint: &str) -> bool {
        let Some(base_url) = self.base_url.as_deref() else {
            return true;
        };
        let (Ok(base), Ok(endpoint)) = (
            reqwest::Url::parse(base_url),
            reqwest::Url::parse(session_endpoint.trim()),
        ) else {
            return false;
        };
        if base.scheme() != endpoint.scheme()
            || base.port_or_known_default() != endpoint.port_or_known_default()
            || base.username() != endpoint.username()
            || base.password() != endpoint.password()
        {
            return false;
        }
        let (Some(base_host), Some(endpoint_host)) = (base.host_str(), endpoint.host_str()) else {
            return false;
        };
        if !base_host.eq_ignore_ascii_case(endpoint_host) {
            return false;
        }
        let base_path = base.path().trim_end_matches('/');
        let endpoint_path = endpoint.path().trim_end_matches('/');
        endpoint_path == base_path
            || endpoint_path
                .strip_prefix(base_path)
                .is_some_and(|suffix| suffix.starts_with('/'))
    }

    fn usable_at(&self, now: DateTime<Utc>) -> bool {
        !self.opted_out
            && !self.key.trim().is_empty()
            && self
                .cooldown_until
                .as_ref()
                .is_none_or(|until| until <= &now)
    }
}

impl CredentialPool {
    /// Creates an endpoint-unconstrained pool from the supplied API keys.
    pub fn new(keys: Vec<Zeroizing<String>>) -> Self {
        Self::from_credentials(keys.into_iter().map(PooledCredential::new).collect())
    }

    /// Creates a pool whose entries retain their endpoint and opt-out constraints.
    pub fn from_credentials(credentials: Vec<PooledCredential>) -> Self {
        let entries = credentials
            .into_iter()
            .map(|credential| CredentialEntry {
                key: credential.key,
                cooldown_until: None,
                base_url: credential.base_url,
                opted_out: credential.opted_out,
            })
            .collect();

        Self {
            state: Mutex::new(PoolState { entries, cursor: 0 }),
        }
    }

    /// Returns the next usable endpoint-unconstrained credential in round-robin order.
    ///
    /// Keys whose cooldown has elapsed become eligible again automatically.
    /// Returns `None` when the pool is empty or every key is cooling down.
    pub fn next_key(&self) -> Option<Zeroizing<String>> {
        self.next_key_inner(None)
    }

    /// Returns the next usable credential that serves `session_endpoint`.
    pub fn next_key_for_endpoint(&self, session_endpoint: &str) -> Option<Zeroizing<String>> {
        self.next_key_inner(Some(session_endpoint))
    }

    fn next_key_inner(&self, session_endpoint: Option<&str>) -> Option<Zeroizing<String>> {
        let mut state = self.lock_state();
        let now = Utc::now();
        let key_count = state.entries.len();

        for offset in 0..key_count {
            let index = (state.cursor + offset) % key_count;
            let entry = &mut state.entries[index];
            let endpoint_mismatch = match session_endpoint {
                Some(endpoint) => !entry.serves_endpoint(endpoint),
                None => entry.base_url.is_some(),
            };
            if entry.opted_out || entry.key.trim().is_empty() || endpoint_mismatch {
                continue;
            }

            if entry
                .cooldown_until
                .as_ref()
                .is_some_and(|until| until <= &now)
            {
                entry.cooldown_until = None;
            }

            if entry.cooldown_until.is_none() {
                let key = Zeroizing::new(entry.key.as_str().to_owned());
                state.cursor = (index + 1) % key_count;
                return Some(key);
            }
        }

        None
    }

    /// Whether a long first HTTP 429 should rotate early instead of retrying the failed key.
    ///
    /// A distinct sibling must have a nonblank secret, differ from the failed key, serve the
    /// session endpoint, remain opted in, and have no active cooldown. The sibling snapshot is
    /// strictly read-only: it never advances the cursor, clears cooldowns, refreshes credentials,
    /// or persists authentication state.
    pub fn should_rotate_first_429(
        &self,
        failed_key: &str,
        session_endpoint: &str,
        reset_delay: Option<Duration>,
    ) -> bool {
        if reset_delay.is_none_or(|delay| delay <= LIVE_RETRY_WAIT_CAP) {
            return false;
        }
        let state = self.lock_state();
        let now = Utc::now();
        state.entries.iter().any(|entry| {
            entry.key.as_str() != failed_key
                && entry.usable_at(now)
                && entry.serves_endpoint(session_endpoint)
        })
    }

    /// Marks every credential equal to `key` as unavailable for `cooldown`.
    ///
    /// Unknown keys are ignored. Unrepresentably large cooldowns remain active
    /// through the maximum representable UTC instant.
    pub fn mark_rate_limited(&self, key: &str, cooldown: Duration) {
        let cooldown_until = match ChronoDuration::from_std(cooldown) {
            Ok(duration) => match Utc::now().checked_add_signed(duration) {
                Some(until) => until,
                None => DateTime::<Utc>::MAX_UTC,
            },
            Err(_) => DateTime::<Utc>::MAX_UTC,
        };

        let mut state = self.lock_state();
        for entry in state
            .entries
            .iter_mut()
            .filter(|entry| entry.key.as_str() == key)
        {
            entry.cooldown_until = Some(cooldown_until);
        }
    }

    /// Returns the shortest remaining cooldown among eligible credentials serving `session_endpoint`.
    pub(crate) fn next_cooldown_remaining(&self, session_endpoint: &str) -> Option<Duration> {
        let state = self.lock_state();
        let now = Utc::now();
        state
            .entries
            .iter()
            .filter(|entry| {
                !entry.opted_out
                    && !entry.key.trim().is_empty()
                    && entry.serves_endpoint(session_endpoint)
            })
            .filter_map(|entry| entry.cooldown_until.as_ref())
            .filter(|until| *until > &now)
            .filter_map(|until| until.signed_duration_since(now).to_std().ok())
            .min()
    }

    /// Returns `true` when the pool contains no credentials.
    pub fn is_empty(&self) -> bool {
        self.lock_state().entries.is_empty()
    }

    /// Returns the total number of credentials, including cooling-down keys.
    pub fn len(&self) -> usize {
        self.lock_state().entries.len()
    }

    /// Locks pool state, recovering the data if a thread panicked while holding it.
    fn lock_state(&self) -> MutexGuard<'_, PoolState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

pub(crate) fn retry_after_delay(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(seconds) = raw.parse::<f64>() {
        if !seconds.is_finite() || seconds.is_sign_negative() {
            return None;
        }
        let capped = seconds.min(MAX_RETRY_AFTER_COOLDOWN.as_secs_f64());
        return Duration::try_from_secs_f64(capped)
            .ok()
            .map(|delay| delay.min(MAX_RETRY_AFTER_COOLDOWN));
    }
    let reset_at = DateTime::parse_from_rfc2822(raw).ok()?.with_timezone(&Utc);
    let delay = reset_at
        .signed_duration_since(Utc::now())
        .to_std()
        .unwrap_or(Duration::ZERO);
    Some(delay.min(MAX_RETRY_AFTER_COOLDOWN))
}

/// Retry limits and exponential-backoff bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryConfig {
    /// Maximum number of retries after the initial attempt.
    pub max_retries: usize,
    /// Delay before the first retry, in milliseconds.
    pub base_delay_ms: u64,
    /// Maximum delay between attempts, in milliseconds.
    pub max_delay_ms: u64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_delay_ms: 500,
            max_delay_ms: 8_000,
        }
    }
}

/// Returns `true` when an HTTP status represents a transient provider failure.
///
/// Timeouts, throttling responses, and transient upstream or overload errors
/// are considered retryable; client and authentication errors are not.
pub fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 425 | 429 | 500 | 502 | 503 | 504 | 529)
}

/// Computes a deterministic exponential backoff delay for a zero-based attempt.
///
/// Attempt `0` uses `base_delay_ms`; each subsequent attempt doubles the delay
/// until `max_delay_ms` is reached. Extremely large attempts saturate safely.
pub fn compute_backoff(cfg: &RetryConfig, attempt: usize) -> Duration {
    let exponent = match u32::try_from(attempt) {
        Ok(value) => value.min(63),
        Err(_) => 63,
    };
    let multiplier = 1_u64 << exponent;
    let delay_ms = cfg
        .base_delay_ms
        .saturating_mul(multiplier)
        .min(cfg.max_delay_ms);
    Duration::from_millis(delay_ms)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const AZURE: &str = "https://resource.example.test/openai/v1";
    const PUBLIC: &str = "https://api.example.test/v1";
    const SESSION: &str = "https://resource.example.test/openai/v1/chat/completions";

    fn key(value: &str) -> Zeroizing<String> {
        Zeroizing::new(value.to_owned())
    }

    fn azure(value: &str) -> PooledCredential {
        PooledCredential::new(key(value)).with_base_url(AZURE)
    }

    #[test]
    fn long_first_429_requires_a_distinct_usable_endpoint_sibling() {
        for sibling in [
            PooledCredential::new(key("public")).with_base_url(PUBLIC),
            azure(""),
            azure(" \t"),
            azure("key-az"),
            azure("sibling").with_opted_out(true),
        ] {
            let pool = CredentialPool::from_credentials(vec![azure("key-az"), sibling]);
            assert!(!pool.should_rotate_first_429(
                "key-az",
                SESSION,
                Some(Duration::from_secs(600))
            ));
            assert_eq!(
                pool.next_key_for_endpoint(SESSION)
                    .as_deref()
                    .map(String::as_str),
                Some("key-az")
            );
        }

        let pool = CredentialPool::from_credentials(vec![azure("key-az"), azure("sibling")]);
        pool.mark_rate_limited("sibling", Duration::from_secs(600));
        assert!(!pool.should_rotate_first_429("key-az", SESSION, Some(Duration::from_secs(600))));
    }

    #[test]
    fn early_rotation_snapshot_does_not_mutate_pool_state() {
        let pool = CredentialPool::from_credentials(vec![azure("key-az"), azure("sibling")]);
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("key-az")
        );
        pool.mark_rate_limited("sibling", Duration::ZERO);
        let cursor = pool.lock_state().cursor;

        assert!(pool.should_rotate_first_429("key-az", SESSION, Some(Duration::from_secs(600))));
        assert!(!pool.should_rotate_first_429("key-az", SESSION, Some(LIVE_RETRY_WAIT_CAP)));

        let state = pool.lock_state();
        assert_eq!(state.cursor, cursor);
        assert!(state.entries[1].cooldown_until.is_some());
        drop(state);
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("sibling")
        );
    }

    #[test]
    fn serves_endpoint_normalizes_urls_and_enforces_path_boundaries() {
        let uppercase_with_port = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("key-upper"))
                .with_base_url("HTTPS://RESOURCE.EXAMPLE.TEST:443/openai/v1/"),
        ]);
        assert_eq!(
            uppercase_with_port
                .next_key_for_endpoint(
                    "https://resource.example.test/openai/v1/chat/completions?api-version=2024-02-01"
                )
                .as_deref()
                .map(String::as_str),
            Some("key-upper")
        );
        assert_eq!(
            uppercase_with_port
                .next_key_for_endpoint(
                    "https://resource.example.test:443/openai/v1?api-version=2024-02-01"
                )
                .as_deref()
                .map(String::as_str),
            Some("key-upper")
        );
        assert!(
            uppercase_with_port
                .next_key_for_endpoint(
                    "https://resource.example.test:8443/openai/v1/chat/completions"
                )
                .is_none()
        );
        assert!(
            uppercase_with_port
                .next_key_for_endpoint("http://resource.example.test/openai/v1/chat/completions")
                .is_none()
        );

        let http_default_port = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("key-http")).with_base_url("http://LOCAL.EXAMPLE.TEST:80/v1"),
        ]);
        assert_eq!(
            http_default_port
                .next_key_for_endpoint("http://local.example.test/v1/chat/completions")
                .as_deref()
                .map(String::as_str),
            Some("key-http")
        );

        let public_v1 = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("key-v1")).with_base_url(PUBLIC),
        ]);
        assert_eq!(
            public_v1
                .next_key_for_endpoint("https://api.example.test/v1/chat/completions")
                .as_deref()
                .map(String::as_str),
            Some("key-v1")
        );
        assert!(
            public_v1
                .next_key_for_endpoint("https://api.example.test/v10")
                .is_none()
        );
        assert!(
            public_v1
                .next_key_for_endpoint("https://api.example.test/v10/chat/completions")
                .is_none()
        );
        assert!(public_v1.next_key_for_endpoint("not a valid url").is_none());

        let unparseable_base = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("key-bad")).with_base_url("not a valid url"),
        ]);
        assert!(
            unparseable_base
                .next_key_for_endpoint("not a valid url")
                .is_none()
        );
        assert!(unparseable_base.next_key_for_endpoint(SESSION).is_none());
    }

    #[test]
    fn mark_rate_limited_updates_all_duplicate_key_entries() {
        let pool = CredentialPool::from_credentials(vec![
            azure("key-az"),
            azure("sibling"),
            azure("sibling"),
        ]);
        pool.mark_rate_limited("sibling", Duration::from_secs(600));
        assert!(!pool.should_rotate_first_429("key-az", SESSION, Some(Duration::from_secs(600))));
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("key-az")
        );
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("key-az")
        );

        let dup_only = CredentialPool::from_credentials(vec![azure("key-az"), azure("key-az")]);
        dup_only.mark_rate_limited("key-az", Duration::from_secs(600));
        assert!(dup_only.next_key_for_endpoint(SESSION).is_none());
    }

    #[test]
    fn next_key_returns_only_endpoint_unconstrained_credentials() {
        let pool = CredentialPool::from_credentials(vec![
            azure("scoped-only"),
            PooledCredential::new(key("public-only")).with_base_url(PUBLIC),
        ]);
        assert!(pool.next_key().is_none());
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("scoped-only")
        );

        let mixed = CredentialPool::from_credentials(vec![
            azure("scoped-first"),
            PooledCredential::new(key("unconstrained-a")),
            PooledCredential::new(key("scoped-second")).with_base_url(PUBLIC),
            PooledCredential::new(key("unconstrained-b")),
        ]);
        assert_eq!(
            mixed.next_key().as_deref().map(String::as_str),
            Some("unconstrained-a")
        );
        assert_eq!(
            mixed.next_key().as_deref().map(String::as_str),
            Some("unconstrained-b")
        );
        assert_eq!(
            mixed.next_key().as_deref().map(String::as_str),
            Some("unconstrained-a")
        );
    }

    #[test]
    fn retry_after_accepts_seconds_and_http_dates() {
        let mut headers = HeaderMap::new();
        assert_eq!(retry_after_delay(&headers), None);

        headers.insert(RETRY_AFTER, "600".parse().unwrap());
        assert_eq!(retry_after_delay(&headers), Some(Duration::from_secs(600)));

        headers.insert(RETRY_AFTER, "1.5".parse().unwrap());
        assert_eq!(
            retry_after_delay(&headers),
            Some(Duration::from_millis(1500))
        );

        headers.insert(RETRY_AFTER, "0".parse().unwrap());
        assert_eq!(retry_after_delay(&headers), Some(Duration::ZERO));

        for invalid in [
            "",
            "   ",
            "-1",
            "-0",
            "NaN",
            "nan",
            "inf",
            "+inf",
            "-inf",
            "not-a-delay",
        ] {
            headers.insert(RETRY_AFTER, invalid.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                None,
                "invalid Retry-After should return None: {invalid:?}"
            );
        }

        for huge in ["99999999999", "1e300"] {
            headers.insert(RETRY_AFTER, huge.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                Some(MAX_RETRY_AFTER_COOLDOWN),
                "huge Retry-After should clamp to 24h: {huge:?}"
            );
        }

        let future_date = (Utc::now() + ChronoDuration::seconds(600)).to_rfc2822();
        headers.insert(RETRY_AFTER, future_date.parse().unwrap());
        let parsed_future = retry_after_delay(&headers).unwrap();
        assert!(
            parsed_future > Duration::from_secs(580) && parsed_future <= Duration::from_secs(605),
            "unexpected parsed future HTTP-date delay: {parsed_future:?}"
        );

        for far_future in [
            "Thu, 31 Dec 2099 23:59:59 GMT".to_owned(),
            (Utc::now() + ChronoDuration::days(30)).to_rfc2822(),
        ] {
            headers.insert(RETRY_AFTER, far_future.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                Some(MAX_RETRY_AFTER_COOLDOWN),
                "far-future HTTP-date should clamp to 24h: {far_future:?}"
            );
        }

        for past_date in [
            "Sun, 06 Nov 1994 08:49:37 GMT".to_owned(),
            (Utc::now() - ChronoDuration::seconds(60)).to_rfc2822(),
        ] {
            headers.insert(RETRY_AFTER, past_date.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                Some(Duration::ZERO),
                "past HTTP-date should return Duration::ZERO: {past_date:?}"
            );
        }
    }
}
