//! Credential rotation and retry policy helpers for provider backends.
#![forbid(unsafe_code)]

use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use zeroize::Zeroizing;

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
}

impl CredentialPool {
    /// Creates a pool from the supplied API keys.
    pub fn new(keys: Vec<Zeroizing<String>>) -> Self {
        let entries = keys
            .into_iter()
            .map(|key| CredentialEntry {
                key,
                cooldown_until: None,
            })
            .collect();

        Self {
            state: Mutex::new(PoolState { entries, cursor: 0 }),
        }
    }

    /// Returns the next usable credential in round-robin order.
    ///
    /// Keys whose cooldown has elapsed become eligible again automatically.
    /// Returns `None` when the pool is empty or every key is cooling down.
    pub fn next_key(&self) -> Option<Zeroizing<String>> {
        let mut state = self.lock_state();
        let now = Utc::now();
        let key_count = state.entries.len();

        for offset in 0..key_count {
            let index = (state.cursor + offset) % key_count;
            let entry = &mut state.entries[index];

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

    /// Marks the first credential equal to `key` as unavailable for `cooldown`.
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
        if let Some(entry) = state
            .entries
            .iter_mut()
            .find(|entry| entry.key.as_str() == key)
        {
            entry.cooldown_until = Some(cooldown_until);
        }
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
