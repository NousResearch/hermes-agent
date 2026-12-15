//! Privacy-safe provider failure classification and turn-scoped attempt accounting.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, Utc};
use hermes_core::HermesError;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde::{Deserialize, Serialize};

use crate::router::ProviderRoute;
use crate::types::ProviderError;

static NEXT_PROVIDER_TURN_ID: AtomicU64 = AtomicU64::new(1);

tokio::task_local! {
    static ACTIVE_PROVIDER_TURN: Option<ProviderTurnTracker>;
}

/// Closed, provider-neutral classification of a failed logical provider request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderFailureClass {
    /// The provider advertised a transient request or quota rate limit.
    RateLimit,
    /// The credential has exhausted its credits or billing allowance.
    Billing,
    /// Authentication remained rejected after the bounded credential retry.
    AuthPermanent,
    /// Authentication or authorization was rejected.
    Auth,
    /// The provider returned an internal server failure.
    ServerError,
    /// The provider reported that it was overloaded or at capacity.
    Overloaded,
    /// The request or response timed out.
    Timeout,
    /// The request exceeded the model's usable context.
    ContextOverflow,
    /// The provider returned an HTTP 200 safety or content-policy refusal.
    #[serde(rename = "content_policy_blocked")]
    ContentPolicy,
    /// The provider rejected the request as malformed.
    #[serde(rename = "format_error")]
    Format,
    /// The HTTP transport failed before producing a usable response.
    Transport,
    /// The provider response violated its wire protocol or schema.
    Protocol,
    /// No more specific closed class applies.
    Unknown,
}

impl ProviderFailureClass {
    /// Return the stable upstream-compatible reason string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RateLimit => "rate_limit",
            Self::Billing => "billing",
            Self::AuthPermanent => "auth_permanent",
            Self::Auth => "auth",
            Self::ServerError => "server_error",
            Self::Overloaded => "overloaded",
            Self::Timeout => "timeout",
            Self::ContextOverflow => "context_overflow",
            Self::ContentPolicy => "content_policy_blocked",
            Self::Format => "format_error",
            Self::Transport => "transport",
            Self::Protocol => "protocol",
            Self::Unknown => "unknown",
        }
    }

    /// Return whether another request can recover without changing the request's meaning.
    #[must_use]
    pub const fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::RateLimit
                | Self::ServerError
                | Self::Overloaded
                | Self::Timeout
                | Self::ContextOverflow
                | Self::Transport
                | Self::Unknown
        )
    }

    /// Classify a provider transport error without retaining its message.
    #[must_use]
    pub fn from_provider_error(error: &ProviderError) -> Self {
        match error {
            ProviderError::RateLimited { message, .. } => classify_status(429, message),
            ProviderError::Auth(message) => classify_status(401, message),
            ProviderError::Http(message) => parse_http_status(message).map_or_else(
                || classify_transport(message, true),
                |status| classify_status(status, message),
            ),
            ProviderError::InvalidResponse(_) | ProviderError::Protocol(_) => Self::Protocol,
            ProviderError::Cancelled(_) | ProviderError::Ssrf(_) => Self::Unknown,
        }
    }

    /// Classify the public agent error when a custom provider did not report a typed verdict.
    #[must_use]
    pub fn from_agent_error(error: &HermesError) -> Option<Self> {
        match error {
            HermesError::Provider(message) => Some(parse_http_status(message).map_or_else(
                || classify_transport(message, false),
                |status| classify_status(status, message),
            )),
            HermesError::Protocol(_) => Some(Self::Protocol),
            HermesError::Timeout(_) => Some(Self::Timeout),
            HermesError::Cancelled(_)
            | HermesError::Config(_)
            | HermesError::Validation(_)
            | HermesError::NotFound(_)
            | HermesError::Storage(_)
            | HermesError::Security(_)
            | HermesError::Tool(_)
            | HermesError::Conflict(_)
            | HermesError::Serialization(_)
            | HermesError::Io(_) => None,
        }
    }
}

/// The four structured values exposed for one terminal provider failure.
///
/// This type deliberately has no message, body, transcript, endpoint, or credential field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderFailureVerdict {
    /// Closed failure classification.
    pub failure_class: ProviderFailureClass,
    /// Retry verdict derived from [`ProviderFailureClass`], not provider prose.
    pub failure_retryable: bool,
    /// Unix epoch seconds advertised through `Retry-After`, when present.
    pub failure_resets_at: Option<u64>,
    /// Failed logical requests on the current route visit in this turn.
    pub failure_attempts: u32,
}

impl ProviderFailureVerdict {
    fn new(
        failure_class: ProviderFailureClass,
        failure_resets_at: Option<u64>,
        failure_attempts: u32,
    ) -> Self {
        Self {
            failure_class,
            failure_retryable: failure_class.is_retryable(),
            failure_resets_at,
            failure_attempts,
        }
    }
}

/// Optional form of the four failure fields used by turn-end observers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnFailureFields {
    /// Present only for a terminal provider failure or HTTP 200 safety refusal.
    pub failure_class: Option<ProviderFailureClass>,
    /// The closed class's retry verdict, or `None` outside terminal provider failure.
    pub failure_retryable: Option<bool>,
    /// Advertised reset epoch, or `None` when unavailable or inapplicable.
    pub failure_resets_at: Option<u64>,
    /// Failed attempts on the terminal route visit, or `None` when inapplicable.
    pub failure_attempts: Option<u32>,
}

impl TurnFailureFields {
    /// Construct the all-`None` payload required for non-provider turn exits.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Copy only the four typed values from a terminal provider verdict.
    #[must_use]
    pub fn from_verdict(verdict: &ProviderFailureVerdict) -> Self {
        Self {
            failure_class: Some(verdict.failure_class),
            failure_retryable: Some(verdict.failure_retryable),
            failure_resets_at: verdict.failure_resets_at,
            failure_attempts: Some(verdict.failure_attempts),
        }
    }

    /// Return whether every field is absent.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.failure_class.is_none()
            && self.failure_retryable.is_none()
            && self.failure_resets_at.is_none()
            && self.failure_attempts.is_none()
    }
}

/// Failed logical requests for one `(turn, route visit)` pair.
///
/// Retry budgets may reset freely without affecting this counter. Recording a
/// different turn or route visit resets it; saturating arithmetic avoids overflow.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RouteAttemptTally {
    turn_id: Option<u64>,
    route_visit: Option<u64>,
    failed_attempts: u32,
}

impl RouteAttemptTally {
    /// Record one failed logical request and return the tally for this route visit.
    pub fn record(&mut self, turn_id: u64, route_visit: u64) -> u32 {
        if self.turn_id != Some(turn_id) || self.route_visit != Some(route_visit) {
            self.turn_id = Some(turn_id);
            self.route_visit = Some(route_visit);
            self.failed_attempts = 0;
        }
        self.failed_attempts = self.failed_attempts.saturating_add(1);
        self.failed_attempts
    }

    /// Return the current failed-request count.
    #[must_use]
    pub const fn failed_attempts(&self) -> u32 {
        self.failed_attempts
    }

    /// Return the current turn identifier, if any request has been recorded.
    #[must_use]
    pub const fn turn_id(&self) -> Option<u64> {
        self.turn_id
    }

    /// Return the current route visit, if any request has been recorded.
    #[must_use]
    pub const fn route_visit(&self) -> Option<u64> {
        self.route_visit
    }
}

#[derive(Debug)]
struct ProviderTurnState {
    turn_id: u64,
    route: Option<ProviderRoute>,
    route_visit: u64,
    tally: RouteAttemptTally,
    latest: Option<ProviderFailureVerdict>,
    terminal: Option<ProviderFailureVerdict>,
    revision: u64,
}

/// Mutable failure state scoped to exactly one agent turn.
///
/// Clones refer to the same turn. A delegated child receives a fresh tracker,
/// so sibling, parent, and child route tallies cannot affect one another.
#[derive(Debug, Clone)]
pub struct ProviderTurnTracker {
    inner: Arc<Mutex<ProviderTurnState>>,
}

impl Default for ProviderTurnTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ProviderTurnTracker {
    /// Create an independent turn tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ProviderTurnState {
                turn_id: NEXT_PROVIDER_TURN_ID.fetch_add(1, Ordering::Relaxed),
                route: None,
                route_visit: 0,
                tally: RouteAttemptTally::default(),
                latest: None,
                terminal: None,
                revision: 0,
            })),
        }
    }

    fn state(&self) -> MutexGuard<'_, ProviderTurnState> {
        match self.inner.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Record a failed logical request, including an HTTP 200 refusal.
    ///
    /// Both transport errors and refusals use this one method so a refusal adds
    /// exactly one attempt after any preceding failure on the same route.
    pub fn record_failure(
        &self,
        route: &ProviderRoute,
        failure_class: ProviderFailureClass,
        failure_resets_at: Option<u64>,
    ) -> u32 {
        let mut state = self.state();
        if state.route.as_ref() != Some(route) {
            state.route = Some(route.clone());
            state.route_visit = state.route_visit.saturating_add(1);
        }
        let turn_id = state.turn_id;
        let route_visit = state.route_visit;
        let failure_attempts = state.tally.record(turn_id, route_visit);
        let verdict =
            ProviderFailureVerdict::new(failure_class, failure_resets_at, failure_attempts);
        state.latest = Some(verdict.clone());
        state.terminal = None;
        state.revision = state.revision.saturating_add(1);
        failure_attempts
    }

    /// Record a failure with a relative `Retry-After` duration converted immediately to epoch time.
    pub fn record_failure_with_retry_after(
        &self,
        route: &ProviderRoute,
        failure_class: ProviderFailureClass,
        retry_after: Option<Duration>,
    ) -> u32 {
        self.record_failure(
            route,
            failure_class,
            retry_after.and_then(epoch_seconds_after),
        )
    }

    /// Return the most recent failure verdict, including transient attempts.
    #[must_use]
    pub fn latest_failure(&self) -> Option<ProviderFailureVerdict> {
        self.state().latest.clone()
    }

    /// Return a monotonically increasing count of recorded failed attempts.
    #[must_use]
    pub fn failure_revision(&self) -> u64 {
        self.state().revision
    }

    /// Mark the verdict that caused the current turn to terminate.
    pub fn set_terminal_failure(&self, failure: Option<ProviderFailureVerdict>) {
        self.state().terminal = failure;
    }

    /// Return failure fields only after the agent correlates a terminal provider result.
    #[must_use]
    pub fn terminal_failure(&self) -> Option<ProviderFailureVerdict> {
        self.state().terminal.clone()
    }
}

/// Install a fresh provider tracker for one future and restore the outer scope afterward.
pub async fn scope_provider_turn<F>(tracker: ProviderTurnTracker, future: F) -> F::Output
where
    F: Future,
{
    ACTIVE_PROVIDER_TURN.scope(Some(tracker), future).await
}

/// Exclude auxiliary or delegated work from an enclosing provider tracker.
pub async fn scope_without_provider_turn<F>(future: F) -> F::Output
where
    F: Future,
{
    ACTIVE_PROVIDER_TURN.scope(None, future).await
}

/// Return the provider tracker installed for the current turn.
#[must_use]
pub fn current_provider_turn() -> Option<ProviderTurnTracker> {
    ACTIVE_PROVIDER_TURN.try_with(Clone::clone).ok().flatten()
}

pub(crate) fn advertised_reset_at(headers: &HeaderMap) -> Option<u64> {
    let raw = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(seconds) = raw.parse::<f64>() {
        if !seconds.is_finite() || seconds.is_sign_negative() {
            return None;
        }
        let delay = Duration::try_from_secs_f64(seconds).ok()?;
        return epoch_seconds_after(delay);
    }
    let timestamp = DateTime::parse_from_rfc2822(raw)
        .ok()?
        .with_timezone(&Utc)
        .timestamp();
    u64::try_from(timestamp).ok()
}

fn epoch_seconds_after(delay: Duration) -> Option<u64> {
    let reset = SystemTime::now().checked_add(delay)?;
    let seconds = reset
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    i64::try_from(seconds).ok()?;
    Some(seconds)
}

fn parse_http_status(message: &str) -> Option<u16> {
    let suffix = message.strip_prefix("HTTP ")?;
    let code = suffix.split(':').next()?.trim().parse::<u16>().ok()?;
    (100..=599).contains(&code).then_some(code)
}

fn classify_transport(message: &str, transport_fallback: bool) -> ProviderFailureClass {
    let message = message.to_ascii_lowercase();
    if contains_any(&message, &["timed out", "timeout", "deadline exceeded"]) {
        ProviderFailureClass::Timeout
    } else if transport_fallback {
        ProviderFailureClass::Transport
    } else {
        ProviderFailureClass::Unknown
    }
}

fn classify_status(status: u16, message: &str) -> ProviderFailureClass {
    let message = message.to_ascii_lowercase();
    if contains_any(
        &message,
        &[
            "insufficient_quota",
            "insufficient credits",
            "insufficient balance",
            "credit balance",
            "credits exhausted",
            "payment required",
            "billing hard limit",
            "hard billing limit",
            "exceeded your current quota",
            "out of funds",
            "insufficient funds",
            "balance_depleted",
            "budget limit exceeded",
        ],
    ) {
        return ProviderFailureClass::Billing;
    }
    if contains_any(
        &message,
        &[
            "content_filter",
            "content policy",
            "content_policy",
            "safety filter",
            "safety system",
            "guardrail_intervened",
            "request refused due to safety",
        ],
    ) {
        return ProviderFailureClass::ContentPolicy;
    }
    if contains_any(
        &message,
        &[
            "context length",
            "context window",
            "maximum context",
            "too many tokens",
            "token limit",
            "request_too_large",
            "payload too large",
        ],
    ) {
        return ProviderFailureClass::ContextOverflow;
    }
    match status {
        402 => ProviderFailureClass::Billing,
        401 | 403 => ProviderFailureClass::Auth,
        408 => ProviderFailureClass::Timeout,
        413 => ProviderFailureClass::ContextOverflow,
        429 if contains_any(&message, &["overloaded", "at capacity", "over capacity"]) => {
            ProviderFailureClass::Overloaded
        }
        429 => ProviderFailureClass::RateLimit,
        503 | 529 => ProviderFailureClass::Overloaded,
        500..=599 => ProviderFailureClass::ServerError,
        400..=499 => ProviderFailureClass::Format,
        _ => ProviderFailureClass::Unknown,
    }
}

fn contains_any(message: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|pattern| message.contains(pattern))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn closed_taxonomy_has_stable_strings_and_retry_verdicts() {
        let cases = [
            (ProviderFailureClass::RateLimit, "rate_limit", true),
            (ProviderFailureClass::Billing, "billing", false),
            (ProviderFailureClass::AuthPermanent, "auth_permanent", false),
            (ProviderFailureClass::Auth, "auth", false),
            (ProviderFailureClass::ServerError, "server_error", true),
            (ProviderFailureClass::Overloaded, "overloaded", true),
            (ProviderFailureClass::Timeout, "timeout", true),
            (
                ProviderFailureClass::ContextOverflow,
                "context_overflow",
                true,
            ),
            (
                ProviderFailureClass::ContentPolicy,
                "content_policy_blocked",
                false,
            ),
            (ProviderFailureClass::Format, "format_error", false),
            (ProviderFailureClass::Transport, "transport", true),
            (ProviderFailureClass::Protocol, "protocol", false),
            (ProviderFailureClass::Unknown, "unknown", true),
        ];
        for (class, reason, retryable) in cases {
            assert_eq!(class.as_str(), reason);
            assert_eq!(class.is_retryable(), retryable);
            assert_eq!(
                serde_json::to_string(&class).unwrap(),
                format!("\"{reason}\"")
            );
            assert_eq!(
                serde_json::from_str::<ProviderFailureClass>(&format!("\"{reason}\"")).unwrap(),
                class
            );
        }
    }

    #[test]
    fn status_classification_covers_terminal_provider_families() {
        let cases = [
            (402, "payment required", ProviderFailureClass::Billing),
            (429, "slow down", ProviderFailureClass::RateLimit),
            (429, "overloaded", ProviderFailureClass::Overloaded),
            (401, "bad key", ProviderFailureClass::Auth),
            (503, "busy", ProviderFailureClass::Overloaded),
            (500, "broken", ProviderFailureClass::ServerError),
            (408, "late", ProviderFailureClass::Timeout),
            (413, "", ProviderFailureClass::ContextOverflow),
            (
                413,
                "request entity too large",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                400,
                "context length exceeded",
                ProviderFailureClass::ContextOverflow,
            ),
            (400, "bad request", ProviderFailureClass::Format),
            (400, "content_filter", ProviderFailureClass::ContentPolicy),
        ];
        for (status, message, expected) in cases {
            let wire = format!("HTTP {status}: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected
            );
        }
        assert_eq!(
            ProviderFailureClass::from_provider_error(&ProviderError::Http(
                "request failed: connection reset".to_owned()
            )),
            ProviderFailureClass::Transport
        );
        assert_eq!(
            ProviderFailureClass::from_provider_error(&ProviderError::Http(
                "request failed: operation timed out".to_owned()
            )),
            ProviderFailureClass::Timeout
        );
    }

    #[test]
    fn tally_outlives_retry_resets_and_restarts_only_for_turn_or_route_visit() {
        let mut tally = RouteAttemptTally::default();
        assert_eq!(tally.record(10, 3), 1);
        assert_eq!(tally.record(10, 3), 2);
        assert_eq!(tally.record(10, 3), 3);
        assert_eq!(tally.failed_attempts(), 3);
        assert_eq!(tally.record(10, 4), 1);
        assert_eq!(tally.record(10, 3), 1);
        assert_eq!(tally.record(11, 3), 1);
        assert_eq!(tally.turn_id(), Some(11));
        assert_eq!(tally.route_visit(), Some(3));
    }

    #[test]
    fn verdict_contains_only_typed_failure_values() {
        let tracker = ProviderTurnTracker::new();
        let route = ProviderRoute::new("test", "model");
        tracker.record_failure(&route, ProviderFailureClass::RateLimit, Some(1_234));
        tracker.record_failure(&route, ProviderFailureClass::ContentPolicy, None);
        let verdict = tracker.latest_failure().unwrap();
        let fields = TurnFailureFields::from_verdict(&verdict);
        assert_eq!(fields.failure_attempts, Some(2));
        assert_eq!(
            fields.failure_class,
            Some(ProviderFailureClass::ContentPolicy)
        );
        assert_eq!(fields.failure_retryable, Some(false));
        assert_eq!(fields.failure_resets_at, None);
        let encoded = serde_json::to_string(&fields).unwrap();
        assert!(!encoded.contains("provider-body-marker"));
        assert_eq!(
            encoded,
            "{\"failure_class\":\"content_policy_blocked\",\"failure_retryable\":false,\"failure_resets_at\":null,\"failure_attempts\":2}"
        );
    }

    #[test]
    fn advertised_reset_is_not_limited_by_retry_sleep_policy() {
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, "172800".parse().unwrap());
        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let reset = advertised_reset_at(&headers).unwrap();
        assert!(reset >= before.saturating_add(172_799));
        assert!(reset <= before.saturating_add(172_801));

        let date = Utc::now() + chrono::Duration::seconds(172_800);
        headers.insert(RETRY_AFTER, date.to_rfc2822().parse().unwrap());
        assert_eq!(
            advertised_reset_at(&headers),
            Some(u64::try_from(date.timestamp()).unwrap())
        );

        for unrepresentable in [
            "1e300",
            "18446744073709551615",
            "9223372036854775807",
            "-1",
            "NaN",
            "inf",
        ] {
            headers.insert(RETRY_AFTER, unrepresentable.parse().unwrap());
            assert_eq!(
                advertised_reset_at(&headers),
                None,
                "unrepresentable Retry-After must not fabricate u64::MAX: {unrepresentable}"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn nested_tracker_does_not_modify_parent_tally() {
        let parent = ProviderTurnTracker::new();
        let parent_route = ProviderRoute::new("parent", "model");
        scope_provider_turn(parent.clone(), async {
            parent.record_failure(&parent_route, ProviderFailureClass::RateLimit, None);
            let child = ProviderTurnTracker::new();
            scope_provider_turn(child.clone(), async {
                child.record_failure(
                    &ProviderRoute::new("child", "model"),
                    ProviderFailureClass::ContentPolicy,
                    None,
                );
            })
            .await;
            parent.record_failure(&parent_route, ProviderFailureClass::ContentPolicy, None);
        })
        .await;
        assert_eq!(parent.latest_failure().unwrap().failure_attempts, 2);
    }
}
