//! Monotonic per-attempt and per-turn latency diagnostics.

use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use crate::failure::advertised_reset_at;
pub use crate::failure::{
    ProviderFailureClass, ProviderFailureVerdict, ProviderTurnTracker, RouteAttemptTally,
    TurnFailureFields, current_provider_turn, names_missing_model, scope_provider_turn,
    scope_without_provider_turn,
};
use crate::router::ProviderRoute;
use crate::types::{ChatResponse, ProviderError};

const TURN_PHASE_COUNT: usize = 12;

tokio::task_local! {
    static ACTIVE_TURN_TRACE: Option<TurnTrace>;
}

/// First kind of user-visible output produced by an API attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstOutputKind {
    /// Assistant response text.
    Text,
    /// Model reasoning shown to the user.
    Reasoning,
    /// A tool call start or argument delta.
    Tool,
    /// A structured refusal or refusal stop reason.
    Refusal,
}

impl FirstOutputKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Reasoning => "reasoning",
            Self::Tool => "tool",
            Self::Refusal => "refusal",
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(usize)]
enum TurnPhase {
    Received = 0,
    Inbound,
    Admitted,
    SessionLoaded,
    WorkerStart,
    AgentReady,
    PromptStart,
    PromptBuilt,
    HttpSend,
    Headers,
    FirstChunk,
    FirstOutput,
}

#[derive(Debug)]
struct TurnTraceState {
    received: Instant,
    marks: [Option<Instant>; TURN_PHASE_COUNT],
    session_id: String,
    session_load_ms: Option<u64>,
    session_rows: Option<u64>,
    prompt_build_ms: Option<u64>,
    first_output: Option<FirstOutputKind>,
    current_attempt: Option<u64>,
    next_attempt: u64,
    logged: bool,
    finished: bool,
}

impl TurnTraceState {
    fn new(session_id: String) -> Self {
        let received = Instant::now();
        let mut marks = [None; TURN_PHASE_COUNT];
        marks[TurnPhase::Received as usize] = Some(received);
        Self {
            received,
            marks,
            session_id,
            session_load_ms: None,
            session_rows: None,
            prompt_build_ms: None,
            first_output: None,
            current_attempt: None,
            next_attempt: 0,
            logged: false,
            finished: false,
        }
    }

    fn mark(&mut self, phase: TurnPhase, at: Instant) {
        let slot = &mut self.marks[phase as usize];
        if slot.is_none() {
            *slot = Some(at);
        }
    }

    fn owns(&self, attempt: u64) -> bool {
        !self.finished && self.current_attempt == Some(attempt)
    }
}

/// Monotonic milestones and bounded metadata for one agent or gateway turn.
///
/// Attempt clocks contain only a weak reference to their turn. Dropping a turn
/// therefore releases its state even if a late transport future still exists.
#[derive(Debug, Clone)]
pub struct TurnTrace {
    inner: Arc<Mutex<TurnTraceState>>,
}

impl TurnTrace {
    /// Begin a trace at turn receipt.
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(TurnTraceState::new(session_id.into()))),
        }
    }

    fn state(&self) -> MutexGuard<'_, TurnTraceState> {
        match self.inner.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Return whether this trace has not yet been finished.
    pub fn is_active(&self) -> bool {
        !self.state().finished
    }

    /// Return whether this trace is active and belongs to `session_id`.
    pub fn matches_active_session(&self, session_id: &str) -> bool {
        let state = self.state();
        !state.finished && state.session_id == session_id
    }

    fn begin_attempt(&self) -> Option<u64> {
        let mut state = self.state();
        if state.finished {
            return None;
        }
        let generation = state.next_attempt;
        state.next_attempt = state.next_attempt.saturating_add(1);
        state.current_attempt = Some(generation);
        Some(generation)
    }

    /// Mark entry into the agent worker.
    pub fn worker_start(&self) {
        self.state().mark(TurnPhase::WorkerStart, Instant::now());
    }

    /// Mark the point at which the shared agent is ready.
    pub fn agent_ready(&self) {
        self.state().mark(TurnPhase::AgentReady, Instant::now());
    }

    /// Mark receipt-to-session-load milestones not otherwise present in this transport.
    pub fn admitted(&self) {
        self.state().mark(TurnPhase::Admitted, Instant::now());
    }

    /// Mark admission to a gateway session.
    pub fn inbound(&self) {
        self.state().mark(TurnPhase::Inbound, Instant::now());
    }

    /// Record the completed session load without retaining transcript content.
    pub fn session_loaded(&self, started: Instant, rows: usize) {
        let now = Instant::now();
        let mut state = self.state();
        state.session_load_ms = Some(duration_ms(started, now));
        state.session_rows = Some(as_u64(rows));
        state.mark(TurnPhase::SessionLoaded, now);
    }

    /// Begin assembling the turn prompt.
    pub fn prompt_start(&self) {
        self.state().mark(TurnPhase::PromptStart, Instant::now());
    }

    /// Record prompt assembly duration without retaining prompt content.
    pub fn prompt_built(&self, started: Instant) {
        let now = Instant::now();
        let mut state = self.state();
        state.prompt_build_ms = Some(duration_ms(started, now));
        state.mark(TurnPhase::PromptBuilt, now);
    }

    fn first_output(&self, attempt: u64, snapshot: ApiTimingSnapshot) {
        let line = {
            let mut state = self.state();
            if !state.owns(attempt) || state.logged {
                return;
            }
            state.marks[TurnPhase::HttpSend as usize] = Some(snapshot.request_sent);
            state.marks[TurnPhase::Headers as usize] = snapshot.headers;
            state.marks[TurnPhase::FirstChunk as usize] = snapshot.first_chunk;
            state.marks[TurnPhase::FirstOutput as usize] = snapshot.first_output;
            state.first_output = Some(snapshot.kind);
            state.logged = true;
            TurnLogSnapshot::from_state(&state)
        };
        log_turn(&line);
    }

    fn finish(&self) {
        let mut state = self.state();
        state.finished = true;
        state.current_attempt = None;
    }

    #[cfg(test)]
    pub(crate) fn log_count(&self) -> usize {
        usize::from(self.state().logged)
    }

    #[cfg(test)]
    pub(crate) fn recorded_first_output(&self) -> Option<FirstOutputKind> {
        self.state().first_output
    }

    #[cfg(test)]
    pub(crate) fn attempt_marks(
        &self,
    ) -> (
        Option<Instant>,
        Option<Instant>,
        Option<Instant>,
        Option<Instant>,
    ) {
        let state = self.state();
        (
            state.marks[TurnPhase::HttpSend as usize],
            state.marks[TurnPhase::Headers as usize],
            state.marks[TurnPhase::FirstChunk as usize],
            state.marks[TurnPhase::FirstOutput as usize],
        )
    }
}

/// Owns and closes one turn trace on every normal, error, or cancellation exit.
#[derive(Debug)]
pub struct TurnTraceGuard {
    trace: TurnTrace,
}

impl TurnTraceGuard {
    /// Create a guard and its turn trace.
    pub fn new(session_id: impl Into<String>) -> Self {
        Self::from_trace(TurnTrace::new(session_id))
    }

    /// Guard an existing trace received from an outer gateway scope.
    pub fn from_trace(trace: TurnTrace) -> Self {
        Self { trace }
    }

    /// Clone the task-scoped trace used by provider attempts.
    pub fn trace(&self) -> TurnTrace {
        self.trace.clone()
    }
}

impl Drop for TurnTraceGuard {
    fn drop(&mut self) {
        self.trace.finish();
    }
}

/// Install a trace only for `future`, restoring any outer trace on every exit.
pub async fn scope_turn_trace<F>(trace: TurnTrace, future: F) -> F::Output
where
    F: Future,
{
    ACTIVE_TURN_TRACE.scope(Some(trace), future).await
}

/// Exclude delegated child work from any enclosing turn trace and provider tally.
pub async fn scope_without_turn_trace<F>(future: F) -> F::Output
where
    F: Future,
{
    scope_without_provider_turn(ACTIVE_TURN_TRACE.scope(None, future)).await
}

/// Return the current non-delegated turn trace, if one is active.
pub fn current_turn_trace() -> Option<TurnTrace> {
    ACTIVE_TURN_TRACE.try_with(Clone::clone).ok().flatten()
}

#[derive(Debug)]
struct ApiAttemptState {
    request_sent: Instant,
    headers: Option<Instant>,
    first_chunk: Option<Instant>,
    first_output: Option<Instant>,
    kind: Option<FirstOutputKind>,
    refusal_reason: Option<String>,
    failure_resets_at: Option<u64>,
    failure_recorded: bool,
    logged: bool,
}

#[derive(Debug, Clone, Copy)]
struct ApiTimingSnapshot {
    request_sent: Instant,
    headers: Option<Instant>,
    first_chunk: Option<Instant>,
    first_output: Option<Instant>,
    kind: FirstOutputKind,
}

/// One owned HTTP-attempt clock and its logical provider route.
pub(crate) struct ApiAttemptTiming {
    provider: String,
    model: String,
    streaming: bool,
    route: ProviderRoute,
    state: Arc<Mutex<ApiAttemptState>>,
    turn: Option<(Weak<Mutex<TurnTraceState>>, u64)>,
}

impl std::fmt::Debug for ApiAttemptTiming {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ApiAttemptTiming")
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("streaming", &self.streaming)
            .finish_non_exhaustive()
    }
}

impl ApiAttemptTiming {
    pub(crate) fn new(provider: &str, model: &str, streaming: bool) -> Self {
        let request_sent = Instant::now();
        let turn = current_turn_trace().and_then(|trace| {
            trace
                .begin_attempt()
                .map(|generation| (Arc::downgrade(&trace.inner), generation))
        });
        Self {
            provider: provider.to_owned(),
            model: model.to_owned(),
            streaming,
            route: ProviderRoute::new(provider, model),
            state: Arc::new(Mutex::new(ApiAttemptState {
                request_sent,
                headers: None,
                first_chunk: None,
                first_output: None,
                kind: None,
                refusal_reason: None,
                failure_resets_at: None,
                failure_recorded: false,
                logged: false,
            })),
            turn,
        }
    }

    fn state(&self) -> MutexGuard<'_, ApiAttemptState> {
        match self.state.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn turn(&self) -> Option<(TurnTrace, u64)> {
        self.turn.as_ref().and_then(|(weak, generation)| {
            weak.upgrade()
                .map(|inner| (TurnTrace { inner }, *generation))
        })
    }

    pub(crate) fn headers(&self) {
        let at = Instant::now();
        let mut state = self.state();
        if state.headers.is_none() {
            state.headers = Some(at);
        }
    }

    pub(crate) fn first_chunk(&self) {
        let at = Instant::now();
        let mut state = self.state();
        if state.first_chunk.is_none() {
            state.first_chunk = Some(at);
        }
    }

    pub(crate) fn first_output(&self, kind: FirstOutputKind) {
        let at = Instant::now();
        let snapshot = {
            let mut state = self.state();
            if state.first_output.is_some() {
                return;
            }
            state.first_output = Some(at);
            state.kind = Some(kind);
            ApiTimingSnapshot {
                request_sent: state.request_sent,
                headers: state.headers,
                first_chunk: state.first_chunk,
                first_output: state.first_output,
                kind,
            }
        };
        if let Some((trace, generation)) = self.turn() {
            trace.first_output(generation, snapshot);
        }
    }

    pub(crate) fn advertised_reset(&self, headers: &reqwest::header::HeaderMap) {
        self.state().failure_resets_at = advertised_reset_at(headers);
    }

    pub(crate) fn failure(&self, error: &ProviderError) {
        self.failure_as(error, ProviderFailureClass::from_provider_error(error));
    }

    pub(crate) fn failure_as(&self, error: &ProviderError, class: ProviderFailureClass) {
        let advertised = {
            let mut state = self.state();
            if state.failure_recorded {
                return;
            }
            state.failure_recorded = true;
            state.failure_resets_at
        };
        if let Some(tracker) = current_provider_turn() {
            if let Some(resets_at) = advertised {
                tracker.record_failure(&self.route, class, Some(resets_at));
            } else {
                tracker.record_failure_with_retry_after(&self.route, class, error.retry_after());
            }
        }
    }

    pub(crate) fn refusal_finish(&self, reason: &str) {
        if !is_refusal_finish(reason) {
            return;
        }
        {
            let mut state = self.state();
            if state.refusal_reason.is_none() {
                state.refusal_reason = Some(reason.to_owned());
            }
        }
        self.first_output(FirstOutputKind::Refusal);
    }

    pub(crate) fn record_refusal_if_present(&self) {
        let should_record = {
            let mut state = self.state();
            if state.refusal_reason.is_some() && !state.failure_recorded {
                state.failure_recorded = true;
                true
            } else {
                false
            }
        };
        if should_record && let Some(tracker) = current_provider_turn() {
            tracker.record_failure(&self.route, ProviderFailureClass::ContentPolicy, None);
        }
    }

    pub(crate) fn refusal_reason(&self) -> Option<String> {
        self.state().refusal_reason.clone()
    }

    pub(crate) fn response_output(&self, response: &ChatResponse) {
        if !response.message.content.is_empty() {
            self.first_output(FirstOutputKind::Text);
        } else if response
            .message
            .reasoning
            .as_deref()
            .is_some_and(|text| !text.is_empty())
        {
            self.first_output(FirstOutputKind::Reasoning);
        } else if !response.message.tool_calls.is_empty() {
            self.first_output(FirstOutputKind::Tool);
        }
        self.refusal_finish(&response.finish_reason);
    }

    fn emit(&self) {
        let snapshot = {
            let mut state = self.state();
            if state.logged {
                return;
            }
            state.logged = true;
            ApiLogSnapshot {
                hdr_ms: state.headers.map(|at| duration_ms(state.request_sent, at)),
                ttfb_ms: state
                    .first_chunk
                    .map(|at| duration_ms(state.request_sent, at)),
                ttft_ms: state
                    .first_output
                    .map(|at| duration_ms(state.request_sent, at)),
                first_output: state.kind,
                latency_ms: duration_ms(state.request_sent, Instant::now()),
            }
        };
        let provider = self.provider.clone();
        let model = self.model.clone();
        let streaming = self.streaming;
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tracing::info!(
                provider = %provider,
                model = %model,
                streaming,
                latency_ms = snapshot.latency_ms,
                hdr_ms = snapshot.hdr_ms,
                ttfb_ms = snapshot.ttfb_ms,
                ttft_ms = snapshot.ttft_ms,
                first_output = snapshot.first_output.map(FirstOutputKind::as_str),
                "API call timing"
            );
        }));
    }

    #[cfg(test)]
    fn snapshot(&self) -> (Option<Instant>, Option<FirstOutputKind>) {
        let state = self.state();
        (state.first_output, state.kind)
    }

    #[cfg(test)]
    fn weak_clock(&self) -> Weak<Mutex<ApiAttemptState>> {
        Arc::downgrade(&self.state)
    }
}

impl Drop for ApiAttemptTiming {
    fn drop(&mut self) {
        self.emit();
    }
}

#[derive(Debug, Clone, Copy)]
struct ApiLogSnapshot {
    hdr_ms: Option<u64>,
    ttfb_ms: Option<u64>,
    ttft_ms: Option<u64>,
    first_output: Option<FirstOutputKind>,
    latency_ms: u64,
}

#[derive(Debug)]
struct TurnLogSnapshot {
    session_id: String,
    inbound_ms: Option<u64>,
    admitted_ms: Option<u64>,
    session_loaded_ms: Option<u64>,
    worker_start_ms: Option<u64>,
    agent_ready_ms: Option<u64>,
    prompt_start_ms: Option<u64>,
    prompt_built_ms: Option<u64>,
    http_send_ms: Option<u64>,
    headers_ms: Option<u64>,
    first_chunk_ms: Option<u64>,
    first_output_ms: Option<u64>,
    session_load_ms: Option<u64>,
    session_rows: Option<u64>,
    prompt_build_ms: Option<u64>,
    first_output: Option<FirstOutputKind>,
}

impl TurnLogSnapshot {
    fn from_state(state: &TurnTraceState) -> Self {
        let hop = |phase| state.marks[phase as usize].map(|at| duration_ms(state.received, at));
        Self {
            session_id: state.session_id.clone(),
            inbound_ms: hop(TurnPhase::Inbound),
            admitted_ms: hop(TurnPhase::Admitted),
            session_loaded_ms: hop(TurnPhase::SessionLoaded),
            worker_start_ms: hop(TurnPhase::WorkerStart),
            agent_ready_ms: hop(TurnPhase::AgentReady),
            prompt_start_ms: hop(TurnPhase::PromptStart),
            prompt_built_ms: hop(TurnPhase::PromptBuilt),
            http_send_ms: hop(TurnPhase::HttpSend),
            headers_ms: hop(TurnPhase::Headers),
            first_chunk_ms: hop(TurnPhase::FirstChunk),
            first_output_ms: hop(TurnPhase::FirstOutput),
            session_load_ms: state.session_load_ms,
            session_rows: state.session_rows,
            prompt_build_ms: state.prompt_build_ms,
            first_output: state.first_output,
        }
    }
}

fn log_turn(snapshot: &TurnLogSnapshot) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tracing::info!(
            session = %snapshot.session_id,
            received_ms = 0_u64,
            inbound_ms = snapshot.inbound_ms,
            admitted_ms = snapshot.admitted_ms,
            session_loaded_ms = snapshot.session_loaded_ms,
            worker_start_ms = snapshot.worker_start_ms,
            agent_ready_ms = snapshot.agent_ready_ms,
            prompt_start_ms = snapshot.prompt_start_ms,
            prompt_built_ms = snapshot.prompt_built_ms,
            http_send_ms = snapshot.http_send_ms,
            headers_ms = snapshot.headers_ms,
            first_chunk_ms = snapshot.first_chunk_ms,
            first_output_ms = snapshot.first_output_ms,
            session_load_ms = snapshot.session_load_ms,
            rows = snapshot.session_rows,
            prompt_build_ms = snapshot.prompt_build_ms,
            first_output = snapshot.first_output.map(FirstOutputKind::as_str),
            "Turn timing"
        );
    }));
}

fn duration_ms(start: Instant, end: Instant) -> u64 {
    milliseconds(end.saturating_duration_since(start))
}

fn milliseconds(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn as_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Return whether a provider stop reason is an HTTP 200 safety refusal.
#[must_use]
pub fn is_refusal_finish(reason: &str) -> bool {
    matches!(
        reason,
        "refusal" | "content_filter" | "content_filtered" | "guardrail_intervened"
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn attempt() -> ApiAttemptTiming {
        ApiAttemptTiming::new("test-provider", "test-model", true)
    }

    #[test]
    fn first_output_covers_every_kind_and_first_stamp_wins() {
        for kind in [
            FirstOutputKind::Text,
            FirstOutputKind::Reasoning,
            FirstOutputKind::Tool,
            FirstOutputKind::Refusal,
        ] {
            let timing = attempt();
            timing.first_output(kind);
            assert_eq!(timing.snapshot(), (timing.snapshot().0, Some(kind)));
        }

        let timing = attempt();
        timing.first_output(FirstOutputKind::Text);
        let first = timing.snapshot();
        timing.first_output(FirstOutputKind::Tool);
        timing.first_output(FirstOutputKind::Refusal);
        assert_eq!(timing.snapshot(), first);
        assert_eq!(first.1, Some(FirstOutputKind::Text));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn retired_attempt_cannot_stamp_retry_or_emit_the_turn_line() {
        let trace = TurnTrace::new("parent");
        let _guard = TurnTraceGuard::from_trace(trace.clone());
        scope_turn_trace(trace.clone(), async {
            let retired = attempt();
            let retry = attempt();
            retired.first_chunk();
            retired.first_output(FirstOutputKind::Refusal);
            retired.first_output(FirstOutputKind::Text);
            assert_eq!(retry.snapshot(), (None, None));
            assert_eq!(trace.log_count(), 0);

            retry.first_output(FirstOutputKind::Text);
            retry.first_output(FirstOutputKind::Tool);
            assert_eq!(retry.snapshot().1, Some(FirstOutputKind::Text));
            assert_eq!(trace.log_count(), 1);
        })
        .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn delegated_child_cannot_consume_the_parent_turn_line() {
        let parent = TurnTrace::new("parent");
        let _guard = TurnTraceGuard::from_trace(parent.clone());
        scope_turn_trace(parent.clone(), async {
            let child = scope_without_turn_trace(async {
                assert!(current_turn_trace().is_none());
                attempt()
            })
            .await;
            child.first_output(FirstOutputKind::Text);
            assert_eq!(parent.log_count(), 0);

            let parent_attempt = attempt();
            parent_attempt.first_output(FirstOutputKind::Text);
            assert_eq!(parent.log_count(), 1);
        })
        .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn guard_unwinds_ok_error_and_cancel_without_double_logging() {
        let trace = TurnTrace::new("ok");
        {
            let _guard = TurnTraceGuard::from_trace(trace.clone());
            scope_turn_trace(trace.clone(), async {
                let timing = attempt();
                timing.first_output(FirstOutputKind::Text);
                timing.first_output(FirstOutputKind::Reasoning);
            })
            .await;
        }
        assert_eq!(trace.log_count(), 1);

        let result = {
            let trace = TurnTrace::new("error");
            let _guard = TurnTraceGuard::from_trace(trace.clone());
            scope_turn_trace(trace, async { Err::<(), _>("diagnostic test error") }).await
        };
        assert_eq!(result, Err("diagnostic test error"));

        let task = tokio::spawn(async {
            let trace = TurnTrace::new("cancel");
            let _guard = TurnTraceGuard::from_trace(trace.clone());
            scope_turn_trace(trace, std::future::pending::<()>()).await;
        });
        tokio::task::yield_now().await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
    }

    #[test]
    fn finished_agent_releases_its_attempt_clock() {
        let timing = attempt();
        let clock = timing.weak_clock();
        assert!(clock.upgrade().is_some());
        drop(timing);
        assert!(clock.upgrade().is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn failed_attempt_does_not_corrupt_retry_turn_timing_marks() {
        let trace = TurnTrace::new("retry-marks");
        let _guard = TurnTraceGuard::from_trace(trace.clone());
        scope_turn_trace(trace.clone(), async {
            let failed = attempt();
            failed.headers();
            failed.first_chunk();
            let failed_send = failed.state().request_sent;
            let failed_headers = failed.state().headers.unwrap();
            let failed_chunk = failed.state().first_chunk.unwrap();
            drop(failed);

            tokio::time::sleep(Duration::from_millis(5)).await;

            let retry = attempt();
            retry.headers();
            retry.first_chunk();
            retry.first_output(FirstOutputKind::Text);
            let retry_send = retry.state().request_sent;
            let retry_headers = retry.state().headers.unwrap();
            let retry_chunk = retry.state().first_chunk.unwrap();
            let retry_output = retry.state().first_output.unwrap();

            assert_eq!(
                trace.attempt_marks(),
                (
                    Some(retry_send),
                    Some(retry_headers),
                    Some(retry_chunk),
                    Some(retry_output),
                )
            );
            assert!(retry_send > failed_send);
            assert!(retry_headers > failed_headers);
            assert!(retry_chunk > failed_chunk);
            assert_eq!(trace.log_count(), 1);
        })
        .await;
    }
}
