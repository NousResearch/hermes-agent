//! Privacy-safe provider failure classification and turn-scoped attempt accounting.

use std::borrow::Cow;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_core::HermesError;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc2822;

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
    /// The provider does not serve the requested model.
    #[serde(rename = "model_not_found")]
    ModelNotFound,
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
            Self::ModelNotFound => "model_not_found",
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
    let timestamp = OffsetDateTime::parse(raw, &Rfc2822).ok()?.unix_timestamp();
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

const CONTEXT_OVERFLOW_PATTERNS: [&str; 8] = [
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
    "token limit",
    "request_too_large",
    "payload too large",
    "prompt is too long",
];

const RESPONSE_SIZE_PREFIX_EXCLUSIONS: [&str; 6] = [
    "tool ",
    "function ",
    "function_response.",
    "request/",
    "request and ",
    "request or ",
];

/// Replace response-only size phrases with one space while preserving excluded and unmatched text.
#[must_use]
pub fn mask_response_size_phrases(message: &str) -> Cow<'_, str> {
    let mut masked: Option<String> = None;
    let mut copied_through = 0;
    for (start, _) in message.match_indices("response") {
        if start < copied_through {
            continue;
        }
        let Some(end) = response_size_match_end(message, start) else {
            continue;
        };
        let output = masked.get_or_insert_with(|| String::with_capacity(message.len()));
        output.push_str(&message[copied_through..start]);
        output.push(' ');
        copied_through = end;
    }
    if let Some(mut output) = masked {
        output.push_str(&message[copied_through..]);
        Cow::Owned(output)
    } else {
        Cow::Borrowed(message)
    }
}

fn response_size_match_end(message: &str, start: usize) -> Option<usize> {
    let prefix = &message[..start];
    if prefix.chars().next_back().is_some_and(is_word_character)
        || RESPONSE_SIZE_PREFIX_EXCLUSIONS
            .iter()
            .any(|exclusion| prefix.ends_with(exclusion))
    {
        return None;
    }
    let mut rest = &message[start + "response".len()..];
    if let Some(after_colon) = rest.strip_prefix(':') {
        rest = after_colon.trim_start_matches(char::is_whitespace);
    } else {
        rest = skip_required_regex_whitespace(rest)?;
    }
    if let Some(after_decoded) = rest.strip_prefix("decoded")
        && let Some(after_whitespace) = skip_required_regex_whitespace(after_decoded)
    {
        rest = after_whitespace;
    }
    let subject = [
        "content-length",
        "content length",
        "payload",
        "body",
        "size",
    ]
    .into_iter()
    .find(|subject| rest.starts_with(subject))?;
    let end = message.len() - rest.len() + subject.len();
    if message[end..].chars().next().is_some_and(is_word_character) {
        return None;
    }
    Some(response_overflow_end(message, end).unwrap_or(end))
}

fn response_overflow_end(message: &str, subject_end: usize) -> Option<usize> {
    let mut rest = &message[subject_end..];
    if let Some(after_whitespace) = skip_required_regex_whitespace(rest)
        && let Some(after_size) = after_whitespace.strip_prefix("size")
    {
        rest = after_size;
    }
    if let Some(after_whitespace) = skip_required_regex_whitespace(rest)
        && let Some(after_is) = after_whitespace.strip_prefix("is")
    {
        rest = after_is;
    }
    if let Some(after_whitespace) = skip_required_regex_whitespace(rest) {
        let digits_end = after_whitespace
            .find(|character: char| !character.is_numeric())
            .unwrap_or(after_whitespace.len());
        if digits_end > 0 {
            rest = &after_whitespace[digits_end..];
        }
    }
    let rest = skip_required_regex_whitespace(rest)?;
    for phrase in [
        "too large",
        "too big",
        "exceeds the limit",
        "exceed the limit",
        "exceeds",
        "exceed",
    ] {
        if let Some(after_phrase) = rest.strip_prefix(phrase)
            && !after_phrase.chars().next().is_some_and(is_word_character)
        {
            return Some(message.len() - after_phrase.len());
        }
    }
    None
}

fn skip_required_regex_whitespace(text: &str) -> Option<&str> {
    let trimmed = text.trim_start_matches(char::is_whitespace);
    (trimmed.len() != text.len()).then_some(trimmed)
}

fn is_word_character(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

fn classify_transport(message: &str, transport_fallback: bool) -> ProviderFailureClass {
    let message = message.to_ascii_lowercase();
    let size_text = mask_response_size_phrases(&message);
    if contains_any(&message, &["timed out", "timeout", "deadline exceeded"]) {
        ProviderFailureClass::Timeout
    } else if contains_any(size_text.as_ref(), &CONTEXT_OVERFLOW_PATTERNS)
        || is_hosted_byte_cap(size_text.as_ref())
    {
        ProviderFailureClass::ContextOverflow
    } else if transport_fallback {
        ProviderFailureClass::Transport
    } else {
        ProviderFailureClass::Unknown
    }
}

const MODEL_NOT_FOUND_PATTERNS: [&str; 11] = [
    "is not a valid model",
    "invalid model",
    "model not found",
    "model_not_found",
    "does not exist",
    "no such model",
    "unknown model",
    "unsupported model",
    "no endpoints found that support tool use",
    "openrouter catalog",
    "is no longer free",
];

/// Return whether a provider message says that the requested model is unavailable.
#[must_use]
pub fn names_missing_model(message: &str) -> bool {
    names_missing_model_lower(&message.to_ascii_lowercase())
}

fn names_missing_model_lower(message: &str) -> bool {
    contains_any(message, &MODEL_NOT_FOUND_PATTERNS) || names_quoted_missing_model(message)
}

fn names_quoted_missing_model(message: &str) -> bool {
    message.match_indices("model").any(|(offset, _)| {
        let preceded_by_word = message[..offset]
            .chars()
            .next_back()
            .is_some_and(|character| character == '_' || character.is_alphanumeric());
        !preceded_by_word && quoted_missing_model_suffix(&message[offset + "model".len()..])
    })
}

fn quoted_missing_model_suffix(text: &str) -> bool {
    let Some(text) = skip_required_ascii_whitespace(text) else {
        return false;
    };
    let Some(quote) = text.chars().next() else {
        return false;
    };
    if !matches!(quote, '\'' | '"' | '`') {
        return false;
    }
    let text = &text[quote.len_utf8()..];
    let Some(closing_quote) = text.find(['\'', '"', '`']) else {
        return false;
    };
    if closing_quote == 0 {
        return false;
    }
    let Some(mut text) = skip_required_ascii_whitespace(&text[closing_quote + 1..]) else {
        return false;
    };
    if let Some(after_was) = text.strip_prefix("was")
        && let Some(after_space) = skip_required_ascii_whitespace(after_was)
    {
        text = after_space;
    }
    let Some(text) = text.strip_prefix("not") else {
        return false;
    };
    skip_required_ascii_whitespace(text).is_some_and(|text| text.starts_with("found"))
}

fn skip_required_ascii_whitespace(text: &str) -> Option<&str> {
    let trimmed = text.trim_start_matches(|character: char| {
        matches!(character, ' ' | '\t' | '\n' | '\u{0b}' | '\u{0c}' | '\r')
    });
    (trimmed.len() != text.len()).then_some(trimmed)
}

fn classify_status(status: u16, message: &str) -> ProviderFailureClass {
    let message = message.to_ascii_lowercase();
    let size_text = mask_response_size_phrases(&message);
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
    if contains_any(size_text.as_ref(), &CONTEXT_OVERFLOW_PATTERNS) {
        return ProviderFailureClass::ContextOverflow;
    }
    match status {
        402 => ProviderFailureClass::Billing,
        401 | 403 => ProviderFailureClass::Auth,
        408 => ProviderFailureClass::Timeout,
        400 if is_hosted_byte_cap(size_text.as_ref()) => ProviderFailureClass::ContextOverflow,
        400 | 404 if names_missing_model_lower(&message) => ProviderFailureClass::ModelNotFound,
        413 => classify_413(&message),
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

/// Byte-size units recognized inside size-cap wording.
const BYTE_UNITS: [&str; 8] = ["byte", "bytes", "kb", "kib", "mb", "mib", "gb", "gib"];

/// Body-too-large phrases that keep a size-capped error on the byte path.
///
/// Mirrors the upstream payload patterns minus `"error code: 413"`, which rides on
/// every proxied 413, including pure throttles.
const PAYLOAD_TOO_LARGE_PHRASES: [&str; 5] = [
    "request entity too large",
    "payload too large",
    "request_too_large",
    "request exceeds the maximum size",
    "make sure your payload is below",
];

/// Throttle wording that routes a 413 to backoff instead of a size cap.
///
/// `try again in` demands a time qualifier such as "try again in a few
/// minutes", so generic retry advice like "try again with a smaller request"
/// is treated as a size cap rather than a throttle, and `throttl` stems over
/// "throttle", "throttled", and "throttling".
const THROTTLE_PHRASES: [&str; 12] = [
    "rate limit",
    "rate_limit",
    "rate limited",
    "rate-limited",
    "too many requests",
    "try again in",
    "slow down",
    "quota exceeded",
    "exceeded your quota",
    "requests per minute",
    "requests per second",
    "throttl",
];

/// Route an HTTP 413 by what it caps instead of always treating it as bytes.
///
/// A 413 names a size, not which one: byte quantities, payload phrases, and
/// token-cap or TPM wording classify as `ContextOverflow` (Groq reports
/// per-request TPM oversize as a 413) even when throttle prose rides along,
/// while throttle wording — rate limits, request frequency, quotas, "slow
/// down", or time-qualified retry advice such as "try again in a few
/// minutes" — classifies as `RateLimit`. Every other 413, including generic
/// "try again" advice, names neither a cap nor a throttle and falls back to
/// `ContextOverflow` as a byte cap.
fn classify_413(message: &str) -> ProviderFailureClass {
    if names_byte_quantity(message)
        || contains_any(message, &PAYLOAD_TOO_LARGE_PHRASES)
        || names_token_cap(message)
    {
        ProviderFailureClass::ContextOverflow
    } else if contains_any(message, &THROTTLE_PHRASES) {
        ProviderFailureClass::RateLimit
    } else {
        ProviderFailureClass::ContextOverflow
    }
}

/// Return whether a 400 or status-less message reports a whole-body byte cap.
///
/// Hosted gateways enforce byte caps with a 400 instead of a 413: "The message
/// size (30037042 bytes) exceeds 30.000MB limit.", Anthropic's re-wrapped
/// "Request exceeds the maximum size", NVIDIA NIM's "make sure your payload is
/// below 26214400 bytes", and proxies embedding "decoded body exceeds N
/// bytes". The `message size` wording is anchored to `the` so system, tool,
/// and image message length caps stay format errors, token-cap wording keeps
/// its own class, and non-byte `maximum size of N <unit>` caps are excluded.
/// Response-qualified subjects remain only for tool, function, and shared
/// request/response caps after response-only phrases have been masked.
fn is_hosted_byte_cap(message: &str) -> bool {
    if contains_any(
        message,
        &[
            "request body too large",
            "response size exceeds",
            "response body exceeds",
            "response payload exceeds",
            "response content-length exceeds",
            "response content length exceeds",
        ],
    ) {
        return true;
    }
    if message.contains("the message size (")
        && message.contains("exceeds")
        && names_byte_quantity(message)
    {
        return true;
    }
    if message.contains("request exceeds the maximum size")
        && !names_token_cap(message)
        && !names_non_byte_max_size(message)
    {
        return true;
    }
    if message.contains("make sure your payload is below") && message.contains("byte") {
        return true;
    }
    (message.contains("decoded body exceeds") || message.contains("request body exceeds"))
        && names_byte_quantity(message)
}

/// Return whether the message names a byte quantity such as `26214400 bytes`,
/// `25MB`, or `30.000 mb`, so a size-capped error that counts bytes stays on
/// the byte path even when token or throttle prose rides along.
fn names_byte_quantity(message: &str) -> bool {
    let mut previous_was_number = false;
    for raw in message.split_whitespace() {
        let token = trim_punctuation(raw);
        if token.is_empty() {
            continue;
        }
        if is_numbered_byte_unit(token) || (is_byte_unit(token) && previous_was_number) {
            return true;
        }
        previous_was_number = is_plain_number(token);
    }
    false
}

/// Return whether the message carries explicit token-cap or TPM wording:
/// a counted cap like `8k tokens`, `token(s) limit`, `too many tokens`,
/// `prompt is too long`, context-size phrasing, or Groq TPM markers.
fn names_token_cap(message: &str) -> bool {
    contains_any(
        message,
        &[
            "(tpm)",
            "tokens per minute",
            "tokens/min",
            "token limit",
            "tokens limit",
            "too many tokens",
            "prompt is too long",
            "context length",
            "context size",
            "maximum context",
        ],
    ) || names_token_count(message)
}

/// Return whether the message counts tokens with a number, like
/// `250000 tokens` or `max size: 8k tokens`.
fn names_token_count(message: &str) -> bool {
    let mut previous_was_count = false;
    for raw in message.split_whitespace() {
        let token = trim_punctuation(raw);
        if token.is_empty() {
            continue;
        }
        if (token == "token" || token == "tokens") && previous_was_count {
            return true;
        }
        previous_was_count = is_numeric_count(token);
    }
    false
}

/// Return whether a `maximum size` phrase caps something other than body
/// bytes, like `maximum size of 100 tools` or `maximum size allowed for
/// max_tokens`.
fn names_non_byte_max_size(message: &str) -> bool {
    if message.contains("maximum size allowed for") {
        return true;
    }
    let mut rest = message;
    while let Some(found) = rest.find("maximum size of ") {
        let after = &rest[found + "maximum size of ".len()..];
        let number_end = after
            .find(|character: char| !matches!(character, '0'..='9' | ',' | '.'))
            .unwrap_or(after.len());
        let unit: String = after[number_end..]
            .trim_start()
            .chars()
            .take_while(char::is_ascii_alphanumeric)
            .collect();
        if number_end > 0 && !unit.is_empty() && !is_byte_unit(&unit) {
            return true;
        }
        rest = &rest[found + 1..];
    }
    false
}

/// Trim ASCII punctuation from both ends of a whitespace-separated token.
fn trim_punctuation(token: &str) -> &str {
    token.trim_matches(|character: char| !character.is_ascii_alphanumeric())
}

/// Return whether `token` is exactly a byte unit such as `bytes` or `mb`.
fn is_byte_unit(token: &str) -> bool {
    BYTE_UNITS.contains(&token)
}

/// Return whether `token` is a number immediately followed by a byte unit,
/// like `25MB` or `30.000kb`.
fn is_numbered_byte_unit(token: &str) -> bool {
    BYTE_UNITS
        .iter()
        .any(|unit| token.strip_suffix(unit).is_some_and(is_plain_number))
}

/// Return whether `token` is a plain numeric count like `4096` or `1,000,000`.
fn is_plain_number(token: &str) -> bool {
    !token.is_empty()
        && token.chars().any(|character| character.is_ascii_digit())
        && token
            .chars()
            .all(|character| character.is_ascii_digit() || matches!(character, ',' | '.'))
}

/// Return whether `token` is a numeric count optionally suffixed with one
/// `k`/`m` magnitude marker, like `4096`, `1,000,000`, or `8k`.
fn is_numeric_count(token: &str) -> bool {
    let body = token
        .strip_suffix(|character: char| matches!(character, 'k' | 'm'))
        .unwrap_or(token);
    is_plain_number(body)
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
                ProviderFailureClass::ModelNotFound,
                "model_not_found",
                false,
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
    fn missing_model_matcher_covers_upstream_phrases_case_insensitively() {
        for phrase in MODEL_NOT_FOUND_PATTERNS {
            let message = format!("provider: {}", phrase.to_ascii_uppercase());
            assert!(names_missing_model(&message), "{message}");
        }
        assert!(crate::diagnostics::names_missing_model(
            "MODEL `foo` WAS NOT FOUND"
        ));
    }

    #[test]
    fn quoted_missing_models_classify_as_model_not_found() {
        assert_eq!(
            ProviderFailureClass::ModelNotFound.as_str(),
            "model_not_found"
        );
        assert!(!ProviderFailureClass::ModelNotFound.is_retryable());

        let cases = [
            (400, "model 'Big-33B-Q4_K_M' not found"),
            (400, "model 'Inkling-2-Mini-UD-IQ3_XXS' not found"),
            (404, "model \"llama3.1-8b\" not found, try pulling it first"),
            (400, "model `foo` was not found"),
            (400, "model\t'foo'\r\nwas\nnot\tfound"),
        ];
        for (status, message) in cases {
            assert!(names_missing_model(message), "{message}");
            let wire = format!("HTTP {status}: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::ModelNotFound,
                "{message}"
            );
        }
    }

    #[test]
    fn quoted_non_models_and_malformed_ids_stay_format_errors() {
        let cases = [
            (400, "tool 'browser_click' not found"),
            (400, "remodel 'x' not found"),
            (400, "model '' not found"),
            (404, "not found"),
            (400, "_model 'x' not found"),
            (400, "model 'x'not found"),
            (400, "model\u{a0}'x' not found"),
        ];
        for (status, message) in cases {
            let wire = format!("HTTP {status}: {message}");
            assert!(!names_missing_model(&wire), "{wire}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::Format,
                "{message}"
            );
        }
    }

    #[test]
    fn missing_model_does_not_override_more_specific_classes() {
        let cases = [
            (
                "insufficient_quota: model 'x' not found",
                ProviderFailureClass::Billing,
            ),
            (
                "content_filter: model 'x' not found",
                ProviderFailureClass::ContentPolicy,
            ),
            (
                "context length exceeded: model 'x' not found",
                ProviderFailureClass::ContextOverflow,
            ),
        ];
        for (message, expected) in cases {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected,
                "{message}"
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
    fn http_413_routes_by_what_it_caps() {
        let cases = [
            // A 413 naming bytes stays a byte cap even with token or throttle prose.
            (
                "Request Entity Too Large",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "413 Request Entity Too Large. Please reduce the size and try again in a few minutes.",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request too large. Max body size is 20MB (about 1,000,000 tokens).",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "413 Request Entity Too Large. Tip: large images use ~1600 tokens; reduce image size.",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request body too large (25MB > 20MB). Reduce images or tokens.",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "request exceeds the maximum size",
                ProviderFailureClass::ContextOverflow,
            ),
            // Token-cap / TPM wording compacts instead of shrinking images.
            (
                "prompt is too long: 250000 tokens > 200000 maximum",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request body too large. Max size: 8k tokens.",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request too large for model `llama-3.3-70b-versatile` on tokens per minute (TPM): \
                 Limit 6000, Requested 7934, please reduce your message size (code: rate_limit_exceeded)",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request too large (TPM): Limit 6000, Requested 7934",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Payload size exceeds the token limit of 8192",
                ProviderFailureClass::ContextOverflow,
            ),
            // Pure throttle wording backs off instead of shrinking a single body.
            (
                "Rate limit exceeded: too many requests, try again in 20s",
                ProviderFailureClass::RateLimit,
            ),
            // Fallback: a 413 with no recognized wording is treated as bytes.
            (
                "Error code: 413 - {\"error\": \"request too large\", \"max_tokens\": 4096}",
                ProviderFailureClass::ContextOverflow,
            ),
        ];
        for (message, expected) in cases {
            let wire = format!("HTTP 413: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected,
                "413 message: {message}"
            );
        }
    }

    #[test]
    fn http_413_backs_off_only_for_throttle_wording() {
        // Generic "try again" advice signals no cap and no throttle, so it
        // falls back to the byte-cap class instead of backing off.
        let generic = "The request is too large. Please try again with a smaller request.";
        assert_eq!(classify_413(generic), ProviderFailureClass::ContextOverflow);
        let wire = format!("HTTP 413: {generic}");
        assert_eq!(
            ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
            ProviderFailureClass::ContextOverflow
        );
        // Time-qualified retry advice and explicit throttle wording still
        // back off.
        for message in [
            "Request Entity Too Large ... try again in a few minutes",
            "rate limit exceeded",
            "too many requests",
            "requests per minute exceeded",
            "requests per second exceeded",
            "request throttled",
            "please slow down",
        ] {
            assert_eq!(
                classify_413(message),
                ProviderFailureClass::RateLimit,
                "413 throttle wording: {message}"
            );
        }
    }

    #[test]
    fn hosted_400_byte_caps_recover_instead_of_failing_the_turn() {
        let byte_caps = [
            "The message size (30037042 bytes) exceeds 30.000MB limit.",
            "Request exceeds the maximum size",
            "Please make sure your payload is below 26214400 bytes in size. For larger payloads, \
             please use the Assets API.",
            "Upstream request failed: [invalid_request_error] decoded body exceeds 50331648 bytes",
        ];
        for message in byte_caps {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::ContextOverflow,
                "hosted 400 byte cap: {message}"
            );
            // Status-less re-wraps reach the same recovery through the transport path.
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(message.to_owned())),
                ProviderFailureClass::ContextOverflow,
                "status-less byte cap: {message}"
            );
        }

        let not_byte_caps = [
            (
                "system message size exceeds 32 kb",
                ProviderFailureClass::Format,
            ),
            (
                "tool message size exceeds 1 kb limit",
                ProviderFailureClass::Format,
            ),
            (
                "image message size exceeds 5 mb",
                ProviderFailureClass::Format,
            ),
            (
                "message size exceeds 1000 characters",
                ProviderFailureClass::Format,
            ),
            (
                "Request exceeds the maximum size of 100 tools",
                ProviderFailureClass::Format,
            ),
            (
                "request exceeds the maximum size allowed for max_tokens",
                ProviderFailureClass::Format,
            ),
            (
                "response body exceeds 50331648 bytes",
                ProviderFailureClass::Format,
            ),
        ];
        for (message, expected) in not_byte_caps {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected,
                "non-body 400 cap: {message}"
            );
        }
    }

    #[test]
    fn response_size_errors_do_not_trigger_request_compression() {
        for message in [
            "Response payload too large",
            "Response size exceeds the limit of 8000 bytes",
            "Response body is larger than the maximum allowed size",
            "Response: body size exceeds 50331648 bytes",
            "Response content-length exceeds 50331648 bytes",
            "Response content-length exceeds the limit of 50331648 bytes",
            "Response content-length 50331649 exceeds 50331648 bytes",
            "Response content-length 50331649 exceeds the limit of 50331648 bytes",
            "Response  decoded body exceeds 50331648 bytes",
        ] {
            for (wire, expected) in [
                (message.to_owned(), ProviderFailureClass::Transport),
                (format!("HTTP 400: {message}"), ProviderFailureClass::Format),
            ] {
                assert_eq!(
                    ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                    expected,
                    "response-only cap: {message}"
                );
            }
            for mixed in [
                format!("{message}; prompt is too long"),
                format!("{message}; request body too large"),
            ] {
                for wire in [mixed.clone(), format!("HTTP 400: {mixed}")] {
                    assert_eq!(
                        ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                        ProviderFailureClass::ContextOverflow,
                        "mixed cap: {mixed}"
                    );
                }
            }
        }
    }

    #[test]
    fn request_history_response_caps_still_compress() {
        for message in [
            "MCP tool response payload too large",
            "function response size exceeds the limit",
            "function_response.response payload exceeds the limit of 1048576 bytes",
            "The request/response size exceeds the limit",
            "request and response size exceeds the limit",
            "request or response size exceeds the limit",
        ] {
            for wire in [message.to_owned(), format!("HTTP 400: {message}")] {
                assert_eq!(
                    ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                    ProviderFailureClass::ContextOverflow,
                    "request-history cap: {message}"
                );
            }
        }
    }

    #[test]
    fn response_size_mask_is_utf8_safe_and_matches_upstream_boundaries() {
        assert_eq!(mask_response_size_phrases(""), "");
        for (message, expected) in [
            ("🦀 雪; response body too large; λ", "🦀 雪;  ; λ"),
            ("response\u{a0}decoded\u{2003}content length too large", " "),
            ("response:size 42 exceeds the limit", " "),
            ("response payload too big", " "),
            (
                "response body is larger than the maximum allowed size",
                "  is larger than the maximum allowed size",
            ),
            ("preresponse size too large", "preresponse size too large"),
            ("response sizes too large", "response sizes too large"),
            ("response_body too large", "response_body too large"),
            ("\0🦀\u{200b}", "\0🦀\u{200b}"),
        ] {
            assert_eq!(mask_response_size_phrases(message), expected, "{message:?}");
        }
        for prefix in [
            "tool ",
            "function ",
            "function_response.",
            "request/",
            "request and ",
            "request or ",
        ] {
            let message = format!("{prefix}response size exceeds the limit");
            let masked = mask_response_size_phrases(&message);
            assert_eq!(masked.as_ref(), message.as_str());
        }
    }

    #[test]
    fn explicit_token_cap_400_is_context_overflow() {
        for message in [
            "Payload size exceeds the token limit of 8192",
            "Request body too large: too many tokens",
        ] {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::ContextOverflow,
                "token cap 400: {message}"
            );
        }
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

        let date = OffsetDateTime::now_utc() + time::Duration::seconds(172_800);
        headers.insert(RETRY_AFTER, date.format(&Rfc2822).unwrap().parse().unwrap());
        assert_eq!(
            advertised_reset_at(&headers),
            Some(u64::try_from(date.unix_timestamp()).unwrap())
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
