//! Credential rotation and retry policy helpers for provider backends.
#![forbid(unsafe_code)]

use std::cmp::Reverse;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde::{Deserialize, Serialize};
use time::format_description::well_known::Rfc2822;
use time::{Duration as TimeDuration, OffsetDateTime};
use zeroize::Zeroizing;

/// Provider reset wait beyond which a long first HTTP 429 may rotate immediately.
pub const LIVE_RETRY_WAIT_CAP: Duration = Duration::from_secs(60);

/// Maximum cooldown duration accepted from a provider `Retry-After` header (24 hours).
pub const MAX_RETRY_AFTER_COOLDOWN: Duration = Duration::from_hours(24);

/// Maximum Unicode scalar count retained in a recorded authentication failure reason.
const MAX_AUTH_ERROR_REASON_CHARS: usize = 160;

/// Authentication scheme used by a pooled provider credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CredentialAuthType {
    /// Static provider API key sent through the provider's native key header.
    #[default]
    ApiKey,
    /// OAuth access token obtained through a delegated authorization flow.
    OAuth,
    /// Pre-issued bearer token sent through the `Authorization` header.
    BearerToken,
}

/// Lifecycle state of one pooled provider credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CredentialState {
    /// Not dead and not in cooldown; still subject to opt-out, blank-key, and
    /// endpoint checks during selection.
    #[default]
    Active,
    /// Temporarily paused after rate limiting or quota exhaustion.
    Exhausted,
    /// Permanently unusable until an operator re-authenticates or replaces it.
    Dead,
}

/// Sanitized record of a terminal authentication failure for one credential.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialAuthError {
    /// Short, sanitized, control-free failure description; never secret material.
    pub reason: String,
    /// Whether an operator must re-authenticate before the credential is usable again.
    pub relogin_required: bool,
    /// Unix timestamp in seconds when the failure was recorded.
    pub recorded_at_epoch_secs: i64,
}

impl CredentialAuthError {
    /// Builds a sanitized record scrubbed against all supplied `secrets` and
    /// standard credential patterns before and after stripping control, bidi,
    /// isolate, and line-separator characters.
    fn sanitized(reason: &str, secrets: &[&str], relogin_required: bool) -> Self {
        let initial = redact_pass(reason, secrets);
        let stripped: String = initial
            .chars()
            .filter(|character| !is_disallowed_reason_char(*character))
            .collect();
        let scrubbed = redact_pass(&stripped, secrets);
        Self {
            reason: scrubbed.chars().take(MAX_AUTH_ERROR_REASON_CHARS).collect(),
            relogin_required,
            recorded_at_epoch_secs: OffsetDateTime::now_utc().unix_timestamp(),
        }
    }
}

const fn is_disallowed_reason_char(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn redact_pass(input: &str, secrets: &[&str]) -> String {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for secret in secrets {
        if secret.is_empty() {
            continue;
        }
        for (start, matched) in input.match_indices(secret) {
            spans.push((start, start + matched.len()));
        }
    }
    let replaced = if spans.is_empty() {
        input.to_owned()
    } else {
        spans.sort_unstable_by_key(|&(start, end)| (start, Reverse(end)));
        let mut out = String::with_capacity(input.len());
        let mut cursor = 0;
        let mut pos = 0;
        while pos < spans.len() {
            let (start, mut end) = spans[pos];
            pos += 1;
            while pos < spans.len() && spans[pos].0 < end {
                end = end.max(spans[pos].1);
                pos += 1;
            }
            out.push_str(&input[cursor..start]);
            out.push_str("[REDACTED]");
            cursor = end;
        }
        out.push_str(&input[cursor..]);
        out
    };
    crate::scrub_text(&replaced, None)
}

fn collect_pool_secrets(entries: &[CredentialEntry]) -> Vec<&str> {
    let mut secrets = Vec::with_capacity(entries.len().saturating_mul(2));
    for entry in entries {
        let raw = entry.key.as_str();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        secrets.push(raw);
        if trimmed != raw {
            secrets.push(trimmed);
        }
    }
    secrets.sort_unstable();
    secrets.dedup();
    secrets
        .sort_unstable_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    secrets
}

/// Aggregate health counts for every credential in a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CredentialPoolSummary {
    /// Total number of credentials tracked by the pool.
    pub total: usize,
    /// Number of credentials currently active.
    pub active: usize,
    /// Number of credentials temporarily exhausted by an active cooldown.
    pub exhausted: usize,
    /// Number of credentials marked permanently dead.
    pub dead: usize,
    /// Whether the pool has only dead credentials and at least one needs re-authentication.
    pub relogin_required: bool,
    /// Whether at least one dead credential requires operator re-authentication.
    pub any_relogin_required: bool,
}

/// One credential and the constraints under which it may serve a provider session.
#[derive(Clone)]
pub struct PooledCredential {
    key: Zeroizing<String>,
    base_url: Option<String>,
    opted_out: bool,
    auth_type: CredentialAuthType,
    dead: bool,
    last_auth_error: Option<CredentialAuthError>,
}

/// Returns `raw` with URL userinfo, query, fragment, and embedded secret patterns
/// or credential values scrubbed so debug output cannot leak secrets.
fn debug_redacted_base_url(raw: &str, key: &str) -> String {
    let rendered = if let Ok(mut parsed) = url::Url::parse(raw) {
        if parsed.host().is_none() && raw.contains('@') {
            return "[REDACTED]".to_owned();
        }
        if (!parsed.username().is_empty() || parsed.password().is_some())
            && (parsed.set_password(None).is_err() || parsed.set_username("").is_err())
        {
            return "[REDACTED]".to_owned();
        }
        parsed.set_query(None);
        parsed.set_fragment(None);
        parsed.to_string()
    } else {
        if raw.contains('@') {
            return "[REDACTED]".to_owned();
        }
        raw.to_owned()
    };
    let trimmed = key.trim();
    let mut secrets: Vec<&str> = Vec::with_capacity(2);
    if !trimmed.is_empty() {
        secrets.push(key);
        if trimmed != key {
            secrets.push(trimmed);
        }
        secrets.sort_unstable_by(|left, right| {
            right.len().cmp(&left.len()).then_with(|| left.cmp(right))
        });
    }
    redact_pass(&rendered, &secrets)
}

impl std::fmt::Debug for PooledCredential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let base_url = self
            .base_url
            .as_deref()
            .map(|url| debug_redacted_base_url(url, self.key.as_str()));
        formatter
            .debug_struct("PooledCredential")
            .field("key", &"[REDACTED]")
            .field("base_url", &base_url)
            .field("opted_out", &self.opted_out)
            .field("auth_type", &self.auth_type)
            .field("dead", &self.dead)
            .field("last_auth_error", &self.last_auth_error)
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
            auth_type: CredentialAuthType::ApiKey,
            dead: false,
            last_auth_error: None,
        }
    }

    /// Restrict this credential to a provider base URL or one of its descendants.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let normalized = base_url.into();
        let normalized = normalized.trim().trim_end_matches('/').to_owned();
        self.base_url = (!normalized.is_empty()).then_some(normalized);
        self
    }

    /// Mark whether the credential's owner opted it out of pool selection.
    #[must_use]
    pub fn with_opted_out(mut self, opted_out: bool) -> Self {
        self.opted_out = opted_out;
        self
    }

    /// Select the authentication scheme used when presenting this credential.
    #[must_use]
    pub fn with_auth_type(mut self, auth_type: CredentialAuthType) -> Self {
        self.auth_type = auth_type;
        self
    }

    /// Returns the authentication scheme used when presenting this credential.
    #[must_use]
    pub fn auth_type(&self) -> CredentialAuthType {
        self.auth_type
    }

    /// Returns whether this credential is marked permanently dead.
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.dead
    }

    /// Returns the last recorded authentication failure, when one was retained.
    #[must_use]
    pub fn last_auth_error(&self) -> Option<&CredentialAuthError> {
        self.last_auth_error.as_ref()
    }
}

/// Thread-safe round-robin pool of provider credentials.
pub struct CredentialPool {
    /// Credential entries and rotation cursor.
    state: Mutex<PoolState>,
    /// Monotonic and wall-clock anchor used by instant-based state and summary queries.
    clock_origin: ClockOrigin,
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

/// Pair of monotonic and wall-clock readings captured when a pool was created.
#[derive(Debug, Clone, Copy)]
struct ClockOrigin {
    /// Monotonic reading captured at pool creation.
    instant: Instant,
    /// Wall-clock reading captured at pool creation.
    utc: OffsetDateTime,
}

impl ClockOrigin {
    /// Captures the current monotonic and wall-clock readings.
    fn now() -> Self {
        Self {
            instant: Instant::now(),
            utc: OffsetDateTime::now_utc(),
        }
    }

    /// Converts a caller-supplied monotonic instant into pool wall-clock time.
    fn utc_at(self, instant: Instant) -> OffsetDateTime {
        let elapsed = instant.saturating_duration_since(self.instant);
        TimeDuration::try_from(elapsed)
            .ok()
            .and_then(|delta| self.utc.checked_add(delta))
            .unwrap_or_else(|| time::PrimitiveDateTime::MAX.assume_utc())
    }
}

/// A credential plus its optional cooldown deadline and terminal failure state.
struct CredentialEntry {
    /// Secret API key, zeroized when dropped.
    key: Zeroizing<String>,
    /// Instant after which the credential may be reused.
    cooldown_until: Option<OffsetDateTime>,
    /// Provider base URL this credential is allowed to serve.
    base_url: Option<String>,
    /// Whether the credential's owner removed it from pool selection.
    opted_out: bool,
    /// Authentication scheme used when presenting this credential.
    auth_type: CredentialAuthType,
    /// Whether an authentication failure permanently disabled this credential.
    dead: bool,
    /// Sanitized record of the failure that marked this credential dead.
    last_auth_error: Option<CredentialAuthError>,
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

    fn usable_at(&self, now: OffsetDateTime) -> bool {
        !self.dead
            && !self.opted_out
            && !self.key.trim().is_empty()
            && self
                .cooldown_until
                .as_ref()
                .is_none_or(|until| until <= &now)
    }

    /// Returns the lifecycle state of this entry at `now`, with `dead` taking precedence.
    fn state_at(&self, now: OffsetDateTime) -> CredentialState {
        if self.dead {
            CredentialState::Dead
        } else if self
            .cooldown_until
            .as_ref()
            .is_some_and(|until| until > &now)
        {
            CredentialState::Exhausted
        } else {
            CredentialState::Active
        }
    }
}

/// Records a sanitized terminal failure on `entry` and clears any active cooldown.
fn apply_dead_entry(entry: &mut CredentialEntry, auth_error: CredentialAuthError) {
    entry.last_auth_error = Some(auth_error);
    entry.dead = true;
    entry.cooldown_until = None;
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
                auth_type: credential.auth_type,
                dead: credential.dead,
                last_auth_error: credential.last_auth_error,
            })
            .collect();

        Self {
            state: Mutex::new(PoolState { entries, cursor: 0 }),
            clock_origin: ClockOrigin::now(),
        }
    }

    /// Returns the next usable endpoint-unconstrained credential in round-robin order.
    ///
    /// Keys whose cooldown has elapsed become eligible again automatically. Dead
    /// credentials are never returned. Returns `None` when the pool is empty, every
    /// key is cooling down, or every key is dead.
    pub fn next_key(&self) -> Option<Zeroizing<String>> {
        self.next_key_inner(None)
    }

    /// Returns the next usable credential that serves `session_endpoint`.
    ///
    /// Dead credentials are never returned.
    pub fn next_key_for_endpoint(&self, session_endpoint: &str) -> Option<Zeroizing<String>> {
        self.next_key_inner(Some(session_endpoint))
    }

    fn next_key_inner(&self, session_endpoint: Option<&str>) -> Option<Zeroizing<String>> {
        let mut state = self.lock_state();
        let now = OffsetDateTime::now_utc();
        let key_count = state.entries.len();

        for offset in 0..key_count {
            let index = (state.cursor + offset) % key_count;
            let entry = &mut state.entries[index];
            let endpoint_mismatch = match session_endpoint {
                Some(endpoint) => !entry.serves_endpoint(endpoint),
                None => entry.base_url.is_some(),
            };
            if entry.dead || entry.opted_out || entry.key.trim().is_empty() || endpoint_mismatch {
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
    /// session endpoint, remain opted in and alive, and have no active cooldown. The sibling
    /// snapshot is strictly read-only: it never advances the cursor, clears cooldowns, refreshes
    /// credentials, or persists authentication state.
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
        let now = OffsetDateTime::now_utc();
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
        let cooldown_until = match TimeDuration::try_from(cooldown) {
            Ok(duration) => match OffsetDateTime::now_utc().checked_add(duration) {
                Some(until) => until,
                None => time::PrimitiveDateTime::MAX.assume_utc(),
            },
            Err(_) => time::PrimitiveDateTime::MAX.assume_utc(),
        };

        let mut state = self.lock_state();
        for entry in state
            .entries
            .iter_mut()
            .filter(|entry| !entry.dead && entry.key.as_str() == key)
        {
            entry.cooldown_until = Some(cooldown_until);
        }
    }

    /// Returns the shortest remaining cooldown among eligible, non-dead credentials
    /// serving `session_endpoint`.
    pub(crate) fn next_cooldown_remaining(&self, session_endpoint: &str) -> Option<Duration> {
        let state = self.lock_state();
        let now = OffsetDateTime::now_utc();
        state
            .entries
            .iter()
            .filter(|entry| {
                !entry.dead
                    && !entry.opted_out
                    && !entry.key.trim().is_empty()
                    && entry.serves_endpoint(session_endpoint)
            })
            .filter_map(|entry| entry.cooldown_until.as_ref())
            .filter(|until| *until > &now)
            .filter_map(|until| std::time::Duration::try_from(*until - now).ok())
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

    /// Marks the credential at `index` permanently dead and records a sanitized failure.
    ///
    /// The reason is scrubbed against all non-blank raw and trimmed credentials
    /// currently in the pool as well as standard secret patterns, stripped of
    /// control, Unicode bidi/isolate, and line-separator characters (with a
    /// second redaction pass afterward to catch split secrets), and truncated to
    /// at most 160 `char`s. Marking a credential dead also clears any cooldown
    /// because `dead` supersedes [`CredentialState::Exhausted`], and preserves an
    /// existing `relogin_required` flag when the entry is already dead.
    ///
    /// Returns `false` when `index` is out of bounds.
    #[must_use]
    pub fn mark_dead(&self, index: usize, reason: &str, relogin_required: bool) -> bool {
        let mut state = self.lock_state();
        if index >= state.entries.len() {
            return false;
        }
        let merged_relogin = {
            let entry = &state.entries[index];
            relogin_required
                || (entry.dead
                    && entry
                        .last_auth_error
                        .as_ref()
                        .is_some_and(|error| error.relogin_required))
        };
        let auth_error = {
            let secrets = collect_pool_secrets(&state.entries);
            CredentialAuthError::sanitized(reason, &secrets, merged_relogin)
        };
        apply_dead_entry(&mut state.entries[index], auth_error);
        true
    }

    /// Marks every credential whose key exactly equals `key` permanently dead.
    ///
    /// The reason is sanitized once against all pool credentials and recorded on
    /// every matching slot. Marking a credential dead clears its cooldown, and an
    /// already-dead slot retains a previously recorded `relogin_required` flag.
    /// Empty keys and unknown keys are ignored.
    ///
    /// Returns the number of matching slots updated.
    #[must_use]
    pub fn mark_dead_by_key(&self, key: &str, reason: &str, relogin_required: bool) -> usize {
        if key.is_empty() {
            return 0;
        }
        let mut state = self.lock_state();
        let matching_indices: Vec<usize> = state
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.key.as_str() == key)
            .map(|(index, _)| index)
            .collect();
        if matching_indices.is_empty() {
            return 0;
        }
        let (relogin_error, terminal_error) = {
            let secrets = collect_pool_secrets(&state.entries);
            (
                CredentialAuthError::sanitized(reason, &secrets, true),
                CredentialAuthError::sanitized(reason, &secrets, false),
            )
        };
        let mut updated: usize = 0;
        for index in matching_indices {
            let Some(entry) = state.entries.get_mut(index) else {
                continue;
            };
            let merged_relogin = relogin_required
                || (entry.dead
                    && entry
                        .last_auth_error
                        .as_ref()
                        .is_some_and(|error| error.relogin_required));
            let auth_error = if merged_relogin {
                relogin_error.clone()
            } else {
                terminal_error.clone()
            };
            apply_dead_entry(entry, auth_error);
            updated = updated.saturating_add(1);
        }
        updated
    }

    /// Returns a cloned copy of the last authentication failure for `index`.
    ///
    /// Returns `None` when `index` is out of bounds or the credential has no
    /// recorded authentication failure.
    #[must_use]
    pub fn last_auth_error_of(&self, index: usize) -> Option<CredentialAuthError> {
        let state = self.lock_state();
        state
            .entries
            .get(index)
            .and_then(|entry| entry.last_auth_error.clone())
    }

    /// Revives the credential at `index` after re-login, rotation, or reload.
    ///
    /// Clears the dead flag, the recorded authentication failure, and any cooldown.
    ///
    /// Returns `false` when `index` is out of bounds.
    #[must_use]
    pub fn clear_dead(&self, index: usize) -> bool {
        let mut state = self.lock_state();
        let Some(entry) = state.entries.get_mut(index) else {
            return false;
        };
        entry.dead = false;
        entry.last_auth_error = None;
        entry.cooldown_until = None;
        true
    }

    /// Returns the lifecycle state of the credential at `index` at monotonic instant `now`.
    ///
    /// The instant is resolved through the pool's creation-time `ClockOrigin`
    /// monotonic and wall-clock anchor, preserving deterministic tests.
    ///
    /// Returns `None` when `index` is out of bounds.
    #[must_use]
    pub fn state_of(&self, index: usize, now: Instant) -> Option<CredentialState> {
        let evaluated_at = self.clock_origin.utc_at(now);
        let state = self.lock_state();
        let entry = state.entries.get(index)?;
        Some(entry.state_at(evaluated_at))
    }

    /// Returns the authentication scheme configured for the credential at `index`.
    ///
    /// Returns `None` when `index` is out of bounds.
    #[must_use]
    pub fn auth_type_of(&self, index: usize) -> Option<CredentialAuthType> {
        self.lock_state()
            .entries
            .get(index)
            .map(|entry| entry.auth_type)
    }

    /// Returns the number of credentials marked permanently dead.
    #[must_use]
    pub fn dead_count(&self) -> usize {
        self.lock_state()
            .entries
            .iter()
            .filter(|entry| entry.dead)
            .count()
    }

    /// Returns `true` only when the pool is nonempty and every credential is dead.
    #[must_use]
    pub fn all_dead(&self) -> bool {
        let state = self.lock_state();
        !state.entries.is_empty() && state.entries.iter().all(|entry| entry.dead)
    }

    /// Returns aggregate health counts evaluated at live `OffsetDateTime::now_utc()`.
    ///
    /// Cooldowns are compared against the live wall clock, matching
    /// [`Self::next_key`] and [`Self::mark_rate_limited`]. Use
    /// [`Self::summary_at`] for deterministic monotonic-instant queries.
    #[must_use]
    pub fn summary(&self) -> CredentialPoolSummary {
        self.summary_at_utc(OffsetDateTime::now_utc())
    }

    /// Returns aggregate health counts evaluated at monotonic instant `now`.
    ///
    /// The instant is resolved through the pool's creation-time `ClockOrigin`
    /// monotonic and wall-clock anchor, preserving deterministic tests.
    #[must_use]
    pub fn summary_at(&self, now: Instant) -> CredentialPoolSummary {
        self.summary_at_utc(self.clock_origin.utc_at(now))
    }

    /// Returns aggregate health counts evaluated at wall-clock time `now`.
    fn summary_at_utc(&self, now: OffsetDateTime) -> CredentialPoolSummary {
        let state = self.lock_state();
        let mut summary = CredentialPoolSummary {
            total: state.entries.len(),
            ..CredentialPoolSummary::default()
        };
        for entry in &state.entries {
            match entry.state_at(now) {
                CredentialState::Active => summary.active = summary.active.saturating_add(1),
                CredentialState::Exhausted => {
                    summary.exhausted = summary.exhausted.saturating_add(1);
                }
                CredentialState::Dead => {
                    summary.dead = summary.dead.saturating_add(1);
                    if entry
                        .last_auth_error
                        .as_ref()
                        .is_some_and(|error| error.relogin_required)
                    {
                        summary.any_relogin_required = true;
                    }
                }
            }
        }
        summary.relogin_required = summary.total > 0
            && summary.active == 0
            && summary.exhausted == 0
            && summary.any_relogin_required;
        summary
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
    let reset_at = OffsetDateTime::parse(raw, &Rfc2822).ok()?;
    let delay = std::time::Duration::try_from(reset_at - OffsetDateTime::now_utc())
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
    fn last_auth_error_of_reports_sanitized_dead_record_and_clears_on_revival() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("primary-secret")),
            PooledCredential::new(key("sibling-secret")),
        ]);
        assert!(pool.last_auth_error_of(0).is_none());
        assert!(pool.last_auth_error_of(2).is_none());
        assert!(pool.last_auth_error_of(usize::MAX).is_none());

        assert!(pool.mark_dead(0, "rejected sibling-secret", true));
        let error = pool.last_auth_error_of(0).unwrap();
        assert_eq!(error.reason, "rejected [REDACTED]");
        assert!(error.relogin_required);
        assert!(error.recorded_at_epoch_secs > 0);

        assert!(pool.clear_dead(0));
        assert!(pool.last_auth_error_of(0).is_none());
    }

    #[test]
    fn mark_dead_by_key_updates_duplicates_and_preserves_relogin() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("duplicate-key")),
            azure("untouched"),
            PooledCredential::new(key("duplicate-key")),
            PooledCredential::new(key("sibling-secret")),
        ]);
        pool.mark_rate_limited("duplicate-key", Duration::from_secs(600));
        {
            let state = pool.lock_state();
            assert!(state.entries[0].cooldown_until.is_some());
            assert!(state.entries[2].cooldown_until.is_some());
        }

        assert_eq!(pool.mark_dead_by_key("", "ignored", true), 0);
        assert_eq!(pool.mark_dead_by_key("missing", "ignored", true), 0);
        assert_eq!(
            pool.mark_dead_by_key("duplicate-key", "revoked sibling-secret", true),
            2
        );
        {
            let state = pool.lock_state();
            for index in [0, 2] {
                let entry = &state.entries[index];
                assert!(entry.dead);
                assert!(entry.cooldown_until.is_none());
                let error = entry.last_auth_error.as_ref().unwrap();
                assert_eq!(error.reason, "revoked [REDACTED]");
                assert!(error.relogin_required);
            }
            assert!(!state.entries[1].dead);
            assert!(!state.entries[3].dead);
        }
        assert_eq!(
            pool.state_of(1, Instant::now()),
            Some(CredentialState::Active)
        );

        assert_eq!(
            pool.mark_dead_by_key("duplicate-key", "still revoked", false),
            2
        );
        {
            let state = pool.lock_state();
            let error = state.entries[0].last_auth_error.as_ref().unwrap();
            assert_eq!(error.reason, "still revoked");
            assert!(error.relogin_required);
        }
    }

    #[test]
    fn debug_redacts_url_userinfo_and_preserves_plain_base_urls() {
        let credential = PooledCredential::new(key("debug-key"))
            .with_base_url("https://user:secretpass@proxy.example/v1");
        let rendered = format!("{credential:?}");
        assert!(!rendered.contains("user"));
        assert!(!rendered.contains("secretpass"));
        assert!(rendered.contains("proxy.example"));
        assert!(rendered.contains("https://proxy.example/v1"));

        let plain = PooledCredential::new(key("debug-key")).with_base_url("https://api.example/v1");
        let rendered = format!("{plain:?}");
        assert!(rendered.contains("https://api.example/v1"));

        assert_eq!(
            debug_redacted_base_url("not-a-url:secret@host", "debug-key"),
            "[REDACTED]"
        );

        let user_only =
            PooledCredential::new(key("debug-key")).with_base_url("https://user@proxy.example/v1");
        let rendered = format!("{user_only:?}");
        assert!(!rendered.contains("user"));
        assert!(rendered.contains("https://proxy.example/v1"));

        let pass_only = PooledCredential::new(key("debug-key"))
            .with_base_url("https://:secretpass@proxy.example/v1");
        let rendered = format!("{pass_only:?}");
        assert!(!rendered.contains("secretpass"));
        assert!(rendered.contains("https://proxy.example/v1"));

        let query = PooledCredential::new(key("debug-key"))
            .with_base_url("https://api.example/v1?api_key=supersecret123");
        let rendered = format!("{query:?}");
        assert!(!rendered.contains("supersecret123"));
        assert!(!rendered.contains("api_key"));
        assert!(rendered.contains("api.example"));
        assert!(rendered.contains("https://api.example/v1"));

        let full = PooledCredential::new(key("debug-key"))
            .with_base_url("https://user:pass@proxy.example/v1?token=secret123456#fragsecret");
        let rendered = format!("{full:?}");
        for leaked in ["user", "pass", "secret123456", "fragsecret"] {
            assert!(!rendered.contains(leaked), "{leaked} leaked in {rendered}");
        }
        assert!(rendered.contains("https://proxy.example/v1"));

        let path_key = PooledCredential::new(key("opaque-cred-xyz-99"))
            .with_base_url("https://api.example/opaque-cred-xyz-99/v1");
        let rendered = format!("{path_key:?}");
        assert!(!rendered.contains("opaque-cred-xyz-99"));
        assert!(rendered.contains("https://api.example/[REDACTED]/v1"));

        let padded_key = PooledCredential::new(key("  opaque-cred-xyz-99  "))
            .with_base_url("https://api.example/opaque-cred-xyz-99/v1");
        let rendered = format!("{padded_key:?}");
        assert!(!rendered.contains("opaque-cred-xyz-99"));
        assert!(rendered.contains("https://api.example/[REDACTED]/v1"));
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

        let future_date = (OffsetDateTime::now_utc() + TimeDuration::seconds(600))
            .format(&Rfc2822)
            .unwrap();
        headers.insert(RETRY_AFTER, future_date.parse().unwrap());
        let parsed_future = retry_after_delay(&headers).unwrap();
        assert!(
            parsed_future > Duration::from_secs(580) && parsed_future <= Duration::from_secs(605),
            "unexpected parsed future HTTP-date delay: {parsed_future:?}"
        );

        for far_future in [
            "Thu, 31 Dec 2099 23:59:59 GMT".to_owned(),
            (OffsetDateTime::now_utc() + TimeDuration::days(30))
                .format(&Rfc2822)
                .unwrap(),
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
            (OffsetDateTime::now_utc() - TimeDuration::seconds(60))
                .format(&Rfc2822)
                .unwrap(),
        ] {
            headers.insert(RETRY_AFTER, past_date.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                Some(Duration::ZERO),
                "past HTTP-date should return Duration::ZERO: {past_date:?}"
            );
        }
    }

    #[test]
    fn mark_dead_excludes_slot_even_when_siblings_are_exhausted() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-key")),
            PooledCredential::new(key("exhausted-key")),
        ]);
        assert!(pool.mark_dead(0, "provider revoked credential", true));
        assert_eq!(
            pool.next_key().as_deref().map(String::as_str),
            Some("exhausted-key")
        );
        pool.mark_rate_limited("exhausted-key", Duration::from_secs(600));

        let now = Instant::now();
        assert_eq!(pool.state_of(0, now), Some(CredentialState::Dead));
        assert_eq!(pool.state_of(1, now), Some(CredentialState::Exhausted));
        assert!(pool.next_key().is_none());
        assert!(!pool.all_dead());

        pool.mark_rate_limited("exhausted-key", Duration::ZERO);
        for _ in 0..3 {
            assert_eq!(
                pool.next_key().as_deref().map(String::as_str),
                Some("exhausted-key")
            );
        }
    }

    #[test]
    fn all_dead_returns_none_and_reports_relogin_required_summary() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-relogin")).with_auth_type(CredentialAuthType::OAuth),
            PooledCredential::new(key("dead-terminal"))
                .with_auth_type(CredentialAuthType::BearerToken),
        ]);
        assert_eq!(pool.auth_type_of(0), Some(CredentialAuthType::OAuth));
        assert_eq!(pool.auth_type_of(1), Some(CredentialAuthType::BearerToken));
        assert_eq!(pool.auth_type_of(2), None);
        assert!(pool.mark_dead(0, "oauth refresh token revoked", true));
        assert!(pool.mark_dead(1, "credential disabled", false));

        assert!(pool.all_dead());
        assert_eq!(pool.dead_count(), 2);
        assert!(pool.next_key().is_none());
        assert!(pool.next_key_for_endpoint(SESSION).is_none());

        let summary = pool.summary();
        assert_eq!(summary.total, 2);
        assert_eq!(summary.active, 0);
        assert_eq!(summary.exhausted, 0);
        assert_eq!(summary.dead, 2);
        assert!(summary.any_relogin_required);
        assert!(summary.relogin_required);
        assert_eq!(
            pool.summary_at(Instant::now() + Duration::from_secs(1)),
            summary
        );

        let partially_revoked = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-relogin")),
            PooledCredential::new(key("healthy")),
        ]);
        assert!(partially_revoked.mark_dead(0, "revoked", true));
        let partial = partially_revoked.summary();
        assert_eq!(partial.dead, 1);
        assert_eq!(partial.active, 1);
        assert!(partial.any_relogin_required);
        assert!(!partial.relogin_required);

        let all_dead_without_relogin =
            CredentialPool::from_credentials(vec![PooledCredential::new(key("dead-a"))]);
        assert!(all_dead_without_relogin.mark_dead(0, "disabled", false));
        assert!(all_dead_without_relogin.all_dead());
        assert!(!all_dead_without_relogin.summary().relogin_required);
    }

    #[test]
    fn clear_dead_and_reload_revive_credential() {
        let credential = PooledCredential::new(key("revived-key"))
            .with_auth_type(CredentialAuthType::BearerToken);
        assert_eq!(credential.auth_type(), CredentialAuthType::BearerToken);
        assert!(!credential.is_dead());
        assert!(credential.last_auth_error().is_none());

        let pool = CredentialPool::from_credentials(vec![credential]);
        assert!(pool.mark_dead(0, "401 invalid token", true));
        assert!(pool.all_dead());
        assert!(pool.next_key().is_none());
        assert_eq!(
            pool.state_of(0, Instant::now()),
            Some(CredentialState::Dead)
        );

        assert!(pool.clear_dead(0));
        assert!(!pool.all_dead());
        assert_eq!(pool.dead_count(), 0);
        let summary = pool.summary();
        assert_eq!(summary.dead, 0);
        assert_eq!(summary.active, 1);
        assert!(!summary.relogin_required);
        assert_eq!(
            pool.next_key().as_deref().map(String::as_str),
            Some("revived-key")
        );

        pool.mark_rate_limited("revived-key", Duration::from_secs(600));
        assert_eq!(
            pool.state_of(0, Instant::now()),
            Some(CredentialState::Exhausted)
        );
        assert!(pool.clear_dead(0));
        assert_eq!(
            pool.state_of(0, Instant::now()),
            Some(CredentialState::Active)
        );

        let reloaded =
            CredentialPool::from_credentials(vec![PooledCredential::new(key("rotated-key"))]);
        assert_eq!(reloaded.summary().active, 1);
        assert!(!reloaded.all_dead());
        assert_eq!(
            reloaded.next_key().as_deref().map(String::as_str),
            Some("rotated-key")
        );
    }

    #[test]
    fn mark_dead_sanitizes_reason_and_debug_never_leaks_secret() {
        const SECRET: &str = "sk-super-secret-debug-value";
        const REASON_CAP: usize = 160;

        let noisy_reason = format!(
            "revoked\u{0000} token\nwith\tcontrols\u{001b} and secret {SECRET} {}",
            "é".repeat(REASON_CAP * 2)
        );
        let credential =
            PooledCredential::new(key(SECRET)).with_auth_type(CredentialAuthType::OAuth);
        let pool = CredentialPool::from_credentials(vec![credential.clone()]);

        assert!(pool.mark_dead(0, &noisy_reason, true));

        {
            let state = pool.lock_state();
            let entry = &state.entries[0];
            let auth_error = entry.last_auth_error.as_ref().unwrap();
            assert!(entry.dead);
            assert!(auth_error.relogin_required);
            assert!(!auth_error.reason.chars().any(char::is_control));
            assert_eq!(auth_error.reason.chars().count(), REASON_CAP);
            assert!(!auth_error.reason.contains(SECRET));
            assert!(auth_error.recorded_at_epoch_secs > 0);
            assert!(!format!("{auth_error:?}").contains(SECRET));
        }

        let rendered_pool = format!("{pool:?}");
        assert!(!rendered_pool.contains(SECRET));
        let rendered_credential = format!("{credential:?}");
        assert!(!rendered_credential.contains(SECRET));
        assert!(rendered_credential.contains("[REDACTED]"));
    }

    #[test]
    fn out_of_bounds_index_returns_false_and_empty_pool_not_all_dead() {
        let empty = CredentialPool::new(Vec::new());
        assert!(!empty.mark_dead(0, "missing", true));
        assert!(!empty.clear_dead(0));
        assert!(empty.state_of(0, Instant::now()).is_none());
        assert_eq!(empty.dead_count(), 0);
        assert!(!empty.all_dead());
        assert_eq!(empty.summary(), CredentialPoolSummary::default());
        assert!(!empty.summary().relogin_required);
        assert!(!empty.summary().any_relogin_required);

        let pool = CredentialPool::new(vec![key("only-key")]);
        assert!(!pool.mark_dead(1, "missing", true));
        assert!(!pool.clear_dead(usize::MAX));
        assert!(pool.state_of(1, Instant::now()).is_none());
        assert_eq!(pool.dead_count(), 0);
        assert!(!pool.all_dead());

        assert!(pool.mark_dead(0, "revoked", true));
        assert!(pool.all_dead());
        assert!(pool.next_key().is_none());
        assert!(pool.summary().relogin_required);
    }

    #[test]
    fn mark_dead_redacts_standard_sibling_padded_split_and_boundary_secrets() {
        const SIBLING: &str = "opaque-sibling-secret";
        const PADDED_RAW: &str = "  padded-pool-token-xyz  ";
        const PADDED_TRIMMED: &str = "padded-pool-token-xyz";
        const BEARER_TOK: &str = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9";
        const SK_TOK: &str = "sk-proj-1234567890abcdef1234";
        const REFRESH_TOK: &str = "rtok_1234567890abcdef";

        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("primary-slot-token")),
            PooledCredential::new(key(SIBLING)),
            PooledCredential::new(key(PADDED_RAW)),
        ]);

        // (a) Standard secret shapes.
        let standard =
            format!("auth failed: Bearer {BEARER_TOK} key={SK_TOK} refresh_token={REFRESH_TOK}");
        assert!(pool.mark_dead(0, &standard, true));
        {
            let state = pool.lock_state();
            let reason = &state.entries[0].last_auth_error.as_ref().unwrap().reason;
            assert!(!reason.contains(BEARER_TOK), "{reason}");
            assert!(!reason.contains(SK_TOK), "{reason}");
            assert!(!reason.contains(REFRESH_TOK), "{reason}");
            assert!(reason.contains("[REDACTED]"), "{reason}");
        }

        // (b) Sibling opaque credential & (c) trimmed form of whitespace-padded key.
        let cross_slot = format!("echoed {SIBLING} and {PADDED_TRIMMED}");
        assert!(pool.mark_dead(0, &cross_slot, false));
        {
            let state = pool.lock_state();
            let reason = &state.entries[0].last_auth_error.as_ref().unwrap().reason;
            assert!(!reason.contains(SIBLING), "{reason}");
            assert!(!reason.contains(PADDED_TRIMMED), "{reason}");
            assert_eq!(reason, "echoed [REDACTED] and [REDACTED]");
        }

        // (d) Control-char-split secret, C1 controls, bidi override, and line separators.
        let split = "bad opaque\n-sibling-secret and sk-proj\u{0085}-1234567890abcdef1234 \
                     \u{009B}31m\u{202E}\u{2028}\u{2029}end";
        assert!(pool.mark_dead(0, split, false));
        {
            let state = pool.lock_state();
            let reason = &state.entries[0].last_auth_error.as_ref().unwrap().reason;
            assert!(!reason.contains(SIBLING), "{reason}");
            assert!(!reason.contains("opaque-sibling"), "{reason}");
            assert!(!reason.contains("1234567890abcdef"), "{reason}");
            assert!(!reason.chars().any(is_disallowed_reason_char), "{reason:?}");
            assert!(reason.contains("[REDACTED]"), "{reason}");
        }

        // (e) Secret straddling `MAX_AUTH_ERROR_REASON_CHARS` (160) is redacted before truncation.
        let boundary = format!("{} {SIBLING} tail", "a".repeat(154));
        assert!(pool.mark_dead(0, &boundary, false));
        {
            let state = pool.lock_state();
            let reason = &state.entries[0].last_auth_error.as_ref().unwrap().reason;
            assert_eq!(reason.chars().count(), MAX_AUTH_ERROR_REASON_CHARS);
            assert!(!reason.contains("opaque"), "{reason}");
            assert!(reason.ends_with("[REDA"), "{reason}");
        }
    }

    #[test]
    fn dead_siblings_block_early_rotation_and_cooldown_queries_and_keep_relogin() {
        let pool = CredentialPool::from_credentials(vec![azure("key-a"), azure("key-b")]);
        assert!(pool.mark_dead(1, "revoked", true));
        assert!(!pool.should_rotate_first_429("key-a", SESSION, Some(Duration::from_secs(600))));

        // Dead + Exhausted: `next_cooldown_remaining` returns only the exhausted sibling's delay.
        pool.mark_rate_limited("key-a", Duration::from_secs(120));
        let remaining = pool.next_cooldown_remaining(SESSION).unwrap();
        assert!(
            remaining > Duration::from_secs(100) && remaining <= Duration::from_secs(120),
            "{remaining:?}"
        );

        // Marking `key-a` dead clears its cooldown; all dead yields `None`.
        assert!(pool.mark_dead(0, "invalid", true));
        assert_eq!(pool.next_cooldown_remaining(SESSION), None);
        {
            let state = pool.lock_state();
            assert!(state.entries[0].cooldown_until.is_none());
        }

        // Subsequent `mark_rate_limited` leaves a dead slot Dead with no cooldown.
        pool.mark_rate_limited("key-a", Duration::from_secs(300));
        assert_eq!(
            pool.state_of(0, Instant::now()),
            Some(CredentialState::Dead)
        );
        assert_eq!(pool.next_cooldown_remaining(SESSION), None);
        {
            let state = pool.lock_state();
            assert!(state.entries[0].cooldown_until.is_none());
        }

        // A second `mark_dead(..., false)` does not downgrade `relogin_required`.
        assert!(pool.mark_dead(0, "still invalid", false));
        {
            let state = pool.lock_state();
            let auth_error = state.entries[0].last_auth_error.as_ref().unwrap();
            assert!(auth_error.relogin_required);
            assert_eq!(auth_error.reason, "still invalid");
        }
    }
}
