use std::collections::VecDeque;
use std::fs;
use std::sync::{Arc, Mutex, OnceLock};

use hermes_core::{
    AgentEvent, HermesConfig, HermesError, HermesResult, Message, SecretScope, SessionId,
    TerminalBackendKind, TokenUsage, ToolCall,
};
use hermes_providers::diagnostics::{ProviderFailureClass, current_provider_turn};
use hermes_providers::router::ProviderRoute;
use hermes_providers::types::{ChatResponse, LlmProvider};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, ExecOutput, ExecRequest, TerminalBackend};
use hermes_tools::registry::ToolRegistry;
use serde_json::json;
use tempfile::{TempDir, tempdir};
use tokio::sync::{Notify, watch};
use tokio::time::{Duration, timeout};

use super::*;
use crate::engine::{AIAgent, AgentConfig};
use crate::interceptor::{AllowAllApprovalHandler, ApprovalHandler};

const PROVIDER_MARKER: &str = "provider-body-marker-observer-91b7";

#[derive(Default)]
struct RecordingObserver {
    starts: Mutex<Vec<TurnStartInfo>>,
    ends: Mutex<Vec<TurnEndInfo>>,
    panic_on_start: bool,
    panic_on_end: bool,
}

impl RecordingObserver {
    fn start_count(&self) -> usize {
        self.starts.lock().unwrap().len()
    }

    fn end_count(&self) -> usize {
        self.ends.lock().unwrap().len()
    }

    fn only_end(&self) -> TurnEndInfo {
        let ends = self.ends.lock().unwrap();
        assert_eq!(ends.len(), 1, "expected one turn end, got {ends:?}");
        ends[0].clone()
    }

    fn end_for(&self, session_id: &SessionId) -> TurnEndInfo {
        self.ends
            .lock()
            .unwrap()
            .iter()
            .find(|info| &info.session_id == session_id)
            .cloned()
            .expect("missing turn end for session")
    }
}

impl TurnObserver for RecordingObserver {
    fn on_turn_start(&self, info: &TurnStartInfo) {
        self.starts.lock().unwrap().push(info.clone());
        assert!(!self.panic_on_start, "intentional observer start panic");
    }

    fn on_turn_end(&self, info: &TurnEndInfo) {
        self.ends.lock().unwrap().push(info.clone());
        assert!(!self.panic_on_end, "intentional observer end panic");
    }
}

struct TestTerminal;

#[async_trait::async_trait]
impl TerminalBackend for TestTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Local
    }

    async fn execute(&self, _request: &ExecRequest) -> HermesResult<ExecOutput> {
        Ok(ExecOutput {
            exit_code: 0,
            stdout: String::new(),
            stderr: String::new(),
            truncated: false,
            timed_out: false,
            duration_ms: 0,
        })
    }
}

struct Harness {
    _dir: TempDir,
    agent: Arc<AIAgent>,
}

impl Harness {
    fn new(provider: Arc<dyn LlmProvider>, max_iterations: usize) -> Self {
        let dir = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
        let config = AgentConfig {
            config: HermesConfig {
                max_iterations,
                ..HermesConfig::default()
            },
            context_window: 128_000,
            workspace_root: workspace,
            home: home.clone(),
        };
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let skills = Arc::new(SkillManager::new(&home, Vec::new()));
        let secrets = Arc::new(SecretScope::in_memory());
        let approval: Arc<dyn ApprovalHandler> = Arc::new(AllowAllApprovalHandler);
        let terminal: Arc<dyn TerminalBackend> = Arc::new(TestTerminal);
        let agent = AIAgent::new(
            config,
            provider,
            Arc::new(ToolRegistry::new()),
            store,
            skills,
            secrets,
            approval,
            terminal,
            background,
            Vec::new(),
        )
        .unwrap()
        .with_turn_observer(Arc::new(NoopTurnObserver));
        Self {
            _dir: dir,
            agent: Arc::new(agent),
        }
    }
}

fn response(text: &str) -> ChatResponse {
    ChatResponse {
        message: Message::assistant(text, None, Vec::new()),
        usage: TokenUsage::default(),
        finish_reason: "stop".to_owned(),
        model: "test-model".to_owned(),
    }
}

fn tool_response() -> ChatResponse {
    ChatResponse {
        message: Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "call-1".to_owned(),
                name: "read_file".to_owned(),
                arguments: json!({"path": "missing"}),
            }],
        ),
        usage: TokenUsage::default(),
        finish_reason: "tool_calls".to_owned(),
        model: "test-model".to_owned(),
    }
}

struct FixedProvider {
    replies: Mutex<VecDeque<HermesResult<ChatResponse>>>,
}

impl FixedProvider {
    fn new(replies: Vec<HermesResult<ChatResponse>>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().collect()),
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for FixedProvider {
    fn name(&self) -> &'static str {
        "fixed"
    }

    async fn complete(
        &self,
        _req: &hermes_providers::types::ChatRequest,
        _stream_tx: Option<hermes_providers::types::ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Err(HermesError::Provider("no scripted reply".to_owned())))
    }
}

struct RetryProvider {
    failed_requests: u32,
    recover: bool,
    wait_for_cancel: bool,
    started: Option<Arc<Notify>>,
}

impl RetryProvider {
    async fn execute(
        &self,
        model: &str,
        cancel: Option<watch::Receiver<bool>>,
    ) -> HermesResult<ChatResponse> {
        let tracker = current_provider_turn().expect("agent must install provider tracker");
        let route = ProviderRoute::new("retry-test", model);
        for _ in 0..self.failed_requests {
            tracker.record_failure(&route, ProviderFailureClass::RateLimit, Some(4_102_444_800));
        }
        if let Some(started) = &self.started {
            started.notify_waiters();
        }
        if self.wait_for_cancel {
            let mut cancel = cancel.expect("cancellation watch is required for retry test");
            loop {
                if *cancel.borrow() {
                    return Err(HermesError::Cancelled(
                        "cancelled during retry delay".to_owned(),
                    ));
                }
                if cancel.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        }
        if self.recover {
            Ok(response("recovered"))
        } else {
            Err(HermesError::Provider(format!(
                "HTTP 429: {PROVIDER_MARKER}"
            )))
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for RetryProvider {
    fn name(&self) -> &'static str {
        "retry-test"
    }

    async fn complete(
        &self,
        req: &hermes_providers::types::ChatRequest,
        _stream_tx: Option<hermes_providers::types::ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.execute(&req.model, None).await
    }

    async fn complete_with_cancellation(
        &self,
        req: &hermes_providers::types::ChatRequest,
        _stream_tx: Option<hermes_providers::types::ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        self.execute(&req.model, Some(cancel)).await
    }
}

struct PendingProvider {
    started: Arc<Notify>,
}

#[async_trait::async_trait]
impl LlmProvider for PendingProvider {
    fn name(&self) -> &'static str {
        "pending"
    }

    async fn complete(
        &self,
        _req: &hermes_providers::types::ChatRequest,
        _stream_tx: Option<hermes_providers::types::ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.started.notify_waiters();
        std::future::pending().await
    }
}

struct DelegatingProvider {
    agent: OnceLock<Arc<AIAgent>>,
    child: OnceLock<SessionId>,
}

impl DelegatingProvider {
    fn new() -> Self {
        Self {
            agent: OnceLock::new(),
            child: OnceLock::new(),
        }
    }

    fn bind(&self, agent: Arc<AIAgent>, child: SessionId) {
        assert!(self.agent.set(agent).is_ok());
        self.child.set(child).unwrap();
    }
}

#[async_trait::async_trait]
impl LlmProvider for DelegatingProvider {
    fn name(&self) -> &'static str {
        "delegating"
    }

    async fn complete(
        &self,
        req: &hermes_providers::types::ChatRequest,
        _stream_tx: Option<hermes_providers::types::ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        let route = ProviderRoute::new("delegating", &req.model);
        let tracker = current_provider_turn().expect("turn tracker");
        let user = req
            .messages
            .iter()
            .rev()
            .find(|message| message.role == hermes_core::Role::User)
            .map_or_default(|message| message.content.as_str());
        if user == "child prompt" {
            tracker.record_failure(&route, ProviderFailureClass::ContentPolicy, None);
            let mut refused = response("child refusal text");
            refused.finish_reason = "content_filter".to_owned();
            return Ok(refused);
        }

        tracker.record_failure(&route, ProviderFailureClass::RateLimit, None);
        let child = self.child.get().expect("child session");
        let child_result = self
            .agent
            .get()
            .expect("bound agent")
            .run_turn_with_delegation_limit(child, "child prompt", watch::channel(false).1, 1, 1, 2)
            .await;
        assert!(
            child_result.is_err(),
            "child refusal must fail its own turn"
        );
        assert_eq!(
            tracker.latest_failure().unwrap().failure_attempts,
            1,
            " delegated child reset or modified the parent tally"
        );
        tracker.record_failure(&route, ProviderFailureClass::ContentPolicy, None);
        let mut refused = response("parent refusal text");
        refused.finish_reason = "content_filter".to_owned();
        Ok(refused)
    }
}

fn assert_no_failure_fields(info: &TurnEndInfo) {
    assert!(
        info.failure_fields().is_none(),
        "unexpected fields: {info:?}"
    );
    for value in [
        info.failure_class.map(ProviderFailureClass::as_str),
        info.failure_resets_at.map(|_| "reset"),
        info.failure_attempts.map(|_| "attempts"),
    ] {
        assert_eq!(value, None);
    }
    assert_eq!(info.failure_retryable, None);
}

#[tokio::test]
async fn success_balances_observers_and_preserves_agent_event_serde() {
    let harness = Harness::new(Arc::new(FixedProvider::new(vec![Ok(response("done"))])), 4);
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("observer", "test").unwrap();

    let outcome = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap();

    assert_eq!(outcome.final_response, "done");
    assert_eq!(observer.start_count(), 1);
    assert_eq!(observer.end_count(), 1);
    let end = observer.only_end();
    assert!(end.completed);
    assert_eq!(end.exit_reason, "completed");
    assert_eq!(end.turn_number, 1);
    assert_no_failure_fields(&end);
    assert_eq!(
        serde_json::to_value(AgentEvent::TurnStarted {
            session_id: session.id.clone(),
            turn: 1,
        })
        .unwrap(),
        json!({"type": "turn_started", "session_id": session.id, "turn": 1})
    );
    assert_eq!(
        serde_json::to_value(AgentEvent::TurnFailed {
            session_id: SessionId("serde-check".to_owned()),
            error: "same shape".to_owned(),
        })
        .unwrap(),
        json!({"type": "turn_failed", "session_id": "serde-check", "error": "same shape"})
    );
}

#[tokio::test]
async fn provider_error_is_classified_once_and_panics_never_replace_the_error() {
    let harness = Harness::new(
        Arc::new(FixedProvider::new(vec![Err(HermesError::Provider(
            format!("HTTP 503: {PROVIDER_MARKER}"),
        ))])),
        4,
    );
    let observer = Arc::new(RecordingObserver {
        panic_on_start: true,
        panic_on_end: true,
        ..RecordingObserver::default()
    });
    let follower = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    harness.agent.add_turn_observer(follower.clone());
    let session = harness.agent.new_session("provider", "test").unwrap();

    let error = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap_err();

    assert!(error.to_string().contains(PROVIDER_MARKER));
    for recorded in [&observer, &follower] {
        assert_eq!(recorded.start_count(), 1);
        assert_eq!(recorded.end_count(), 1);
        let end = recorded.only_end();
        assert!(!end.completed);
        assert_eq!(end.exit_reason, "overloaded");
        assert_eq!(end.failure_class, Some(ProviderFailureClass::Overloaded));
        assert_eq!(end.failure_retryable, Some(true));
        assert_eq!(end.failure_resets_at, None);
        assert_eq!(end.failure_attempts, Some(1));
        assert!(
            !serde_json::to_string(&end)
                .unwrap()
                .contains(PROVIDER_MARKER)
        );
    }
}

#[tokio::test]
async fn recovered_rate_limit_exposes_no_terminal_failure() {
    let harness = Harness::new(
        Arc::new(RetryProvider {
            failed_requests: 2,
            recover: true,
            wait_for_cancel: false,
            started: None,
        }),
        4,
    );
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("recovered", "test").unwrap();

    let outcome = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap();

    assert_eq!(outcome.final_response, "recovered");
    let end = observer.only_end();
    assert!(end.completed);
    assert_no_failure_fields(&end);
    assert!(!serde_json::to_string(&end).unwrap().contains("4102444800"));
}

#[tokio::test]
async fn exhausted_rate_limit_retains_reset_and_all_failed_attempts() {
    let harness = Harness::new(
        Arc::new(RetryProvider {
            failed_requests: 3,
            recover: false,
            wait_for_cancel: false,
            started: None,
        }),
        4,
    );
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("exhausted", "test").unwrap();

    let error = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap_err();

    assert!(matches!(error, HermesError::Provider(_)));
    let end = observer.only_end();
    assert_eq!(end.exit_reason, "rate_limit");
    assert_eq!(end.failure_class, Some(ProviderFailureClass::RateLimit));
    assert_eq!(end.failure_retryable, Some(true));
    assert_eq!(end.failure_resets_at, Some(4_102_444_800));
    assert_eq!(end.failure_attempts, Some(3));
    assert!(
        !serde_json::to_string(&end)
            .unwrap()
            .contains(PROVIDER_MARKER)
    );
}

#[tokio::test]
async fn cancellation_during_retry_delay_balances_once_without_failure_fields() {
    let started = Arc::new(Notify::new());
    let harness = Harness::new(
        Arc::new(RetryProvider {
            failed_requests: 1,
            recover: false,
            wait_for_cancel: true,
            started: Some(Arc::clone(&started)),
        }),
        4,
    );
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("cancel", "test").unwrap();
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let agent = Arc::clone(&harness.agent);
    let session_id = session.id.clone();
    let task = tokio::spawn(async move { agent.run_turn(&session_id, "hello", cancel_rx).await });

    timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    cancel_tx.send(true).unwrap();
    let error = timeout(Duration::from_secs(2), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();

    assert!(matches!(error, HermesError::Cancelled(_)));
    assert_eq!(observer.start_count(), 1);
    assert_eq!(observer.end_count(), 1);
    let end = observer.only_end();
    assert!(!end.completed);
    assert_eq!(end.exit_reason, "interrupted");
    assert_no_failure_fields(&end);
}

#[tokio::test]
async fn missing_session_is_a_balanced_local_failure_without_provider_fields() {
    let harness = Harness::new(Arc::new(FixedProvider::new(Vec::new())), 4);
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let missing = SessionId("missing-local-session".to_owned());

    let error = harness
        .agent
        .run_turn(&missing, "hello", watch::channel(false).1)
        .await
        .unwrap_err();

    assert!(matches!(error, HermesError::NotFound(_)));
    assert_eq!(observer.start_count(), 1);
    let end = observer.only_end();
    assert!(!end.completed);
    assert_eq!(end.exit_reason, "exception");
    assert_no_failure_fields(&end);
}

#[tokio::test]
async fn max_iteration_grace_exit_balances_once_without_provider_fields() {
    let harness = Harness::new(
        Arc::new(FixedProvider::new(vec![
            Ok(tool_response()),
            Ok(response("grace reply")),
        ])),
        1,
    );
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("early", "test").unwrap();

    let outcome = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap();

    assert_eq!(outcome.final_response, "grace reply");
    assert_eq!(observer.start_count(), 1);
    let end = observer.only_end();
    assert!(end.completed);
    assert_no_failure_fields(&end);
}

#[tokio::test]
async fn dropping_the_turn_future_emits_one_end_and_never_duplicates_it() {
    let started = Arc::new(Notify::new());
    let harness = Harness::new(
        Arc::new(PendingProvider {
            started: Arc::clone(&started),
        }),
        4,
    );
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("drop", "test").unwrap();
    let agent = Arc::clone(&harness.agent);
    let session_id = session.id.clone();
    let task = tokio::spawn(async move {
        agent
            .run_turn(&session_id, "hello", watch::channel(false).1)
            .await
    });

    timeout(Duration::from_secs(2), started.notified())
        .await
        .unwrap();
    task.abort();
    let join_error = task.await.unwrap_err();
    assert!(join_error.is_cancelled());

    assert_eq!(observer.start_count(), 1);
    assert_eq!(observer.end_count(), 1);
    let end = observer.only_end();
    assert!(!end.completed);
    assert_eq!(end.exit_reason, "future_dropped");
    assert_no_failure_fields(&end);
    tokio::task::yield_now().await;
    assert_eq!(observer.end_count(), 1);
}

#[tokio::test]
async fn http_200_refusal_fails_the_turn_without_leaking_refusal_text() {
    let mut refusal = response(PROVIDER_MARKER);
    refusal.finish_reason = "content_filter".to_owned();
    let harness = Harness::new(Arc::new(FixedProvider::new(vec![Ok(refusal)])), 4);
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("refusal", "test").unwrap();

    let error = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap_err();

    assert!(matches!(error, HermesError::Provider(_)));
    let end = observer.only_end();
    assert!(!end.completed);
    assert_eq!(end.exit_reason, "content_policy_blocked");
    assert_eq!(end.failure_class, Some(ProviderFailureClass::ContentPolicy));
    assert_eq!(end.failure_retryable, Some(false));
    assert_eq!(end.failure_attempts, Some(1));
    assert!(
        !serde_json::to_string(&end)
            .unwrap()
            .contains(PROVIDER_MARKER)
    );
}

#[tokio::test]
async fn delegated_child_has_independent_tally_and_observer_scope() {
    let provider = Arc::new(DelegatingProvider::new());
    let harness = Harness::new(provider.clone(), 4);
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let parent = harness.agent.new_session("parent", "test").unwrap();
    let child = harness
        .agent
        .create_child_session("child", "test", &parent.id)
        .unwrap();
    provider.bind(Arc::clone(&harness.agent), child.id.clone());

    let error = harness
        .agent
        .run_turn(&parent.id, "parent prompt", watch::channel(false).1)
        .await
        .unwrap_err();

    assert!(matches!(error, HermesError::Provider(_)));
    assert_eq!(observer.start_count(), 2);
    assert_eq!(observer.end_count(), 2);
    let parent_end = observer.end_for(&parent.id);
    let child_end = observer.end_for(&child.id);
    assert_eq!(parent_end.exit_reason, "content_policy_blocked");
    assert_eq!(parent_end.failure_attempts, Some(2));
    assert_eq!(child_end.exit_reason, "content_policy_blocked");
    assert_eq!(child_end.failure_attempts, Some(1));
}

#[test]
fn active_guard_closes_interrupted_and_failed_turns_exactly_once() {
    let session = SessionId("guard".to_owned());
    let observer = Arc::new(RecordingObserver::default());
    let mut observation = ActiveTurnObservation::start(session, 7, vec![observer.clone()]);
    observation.finish(TurnExit::Interrupted);
    observation.finish(TurnExit::Dropped);
    drop(observation);
    assert_eq!(observer.start_count(), 1);
    assert_eq!(observer.end_count(), 1);
    assert_eq!(observer.only_end().turn_number, 7);
}

#[test]
fn active_guard_drop_distinguishes_panic_unwind_from_future_drop() {
    let panic_observer = Arc::new(RecordingObserver::default());
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = ActiveTurnObservation::start(
            SessionId("panic-unwind".to_owned()),
            2,
            vec![panic_observer.clone()],
        );
        panic!("simulated turn panic");
    }));
    assert!(result.is_err());
    let panic_end = panic_observer.only_end();
    assert!(!panic_end.completed);
    assert_eq!(panic_end.exit_reason, "exception");
    assert_no_failure_fields(&panic_end);

    let drop_observer = Arc::new(RecordingObserver::default());
    {
        let _guard = ActiveTurnObservation::start(
            SessionId("normal-drop".to_owned()),
            3,
            vec![drop_observer.clone()],
        );
    }
    let drop_end = drop_observer.only_end();
    assert!(!drop_end.completed);
    assert_eq!(drop_end.exit_reason, "future_dropped");
    assert_no_failure_fields(&drop_end);
}

struct TransientThenFinalProvider {
    transient_class: ProviderFailureClass,
    transient_reset: Option<u64>,
    final_recorded: Option<ProviderFailureClass>,
    final_result: Mutex<Option<HermesResult<ChatResponse>>>,
}

#[async_trait::async_trait]
impl LlmProvider for TransientThenFinalProvider {
    fn name(&self) -> &'static str {
        "transient-then-final"
    }

    async fn complete(
        &self,
        req: &hermes_providers::types::ChatRequest,
        _stream_tx: Option<hermes_providers::types::ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        let tracker = current_provider_turn().expect("agent must install provider tracker");
        let route = ProviderRoute::new("transient-then-final", &req.model);
        tracker.record_failure(&route, self.transient_class, self.transient_reset);
        if let Some(final_class) = self.final_recorded {
            tracker.record_failure(&route, final_class, None);
        }
        self.final_result
            .lock()
            .unwrap()
            .take()
            .expect("scripted final result")
    }
}

#[tokio::test]
async fn custom_provider_unrecorded_refusal_replaces_stale_transient_rate_limit() {
    let mut refusal = response(PROVIDER_MARKER);
    refusal.finish_reason = "content_filter".to_owned();
    let provider = Arc::new(TransientThenFinalProvider {
        transient_class: ProviderFailureClass::RateLimit,
        transient_reset: Some(4_102_444_800),
        final_recorded: None,
        final_result: Mutex::new(Some(Ok(refusal))),
    });
    let harness = Harness::new(provider, 4);
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("stale-refusal", "test").unwrap();

    let error = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Provider(_)));

    let end = observer.only_end();
    assert!(!end.completed);
    assert_eq!(end.exit_reason, "content_policy_blocked");
    assert_eq!(end.failure_class, Some(ProviderFailureClass::ContentPolicy));
    assert_eq!(end.failure_retryable, Some(false));
    assert_eq!(end.failure_resets_at, None);
    assert_eq!(end.failure_attempts, Some(2));
}

#[tokio::test]
async fn custom_provider_unrecorded_terminal_error_replaces_stale_transient_verdict() {
    let cases = [
        (
            HermesError::Provider(format!("HTTP 401: {PROVIDER_MARKER}")),
            ProviderFailureClass::Auth,
            "auth",
            false,
        ),
        (
            HermesError::Protocol("broken stream".to_owned()),
            ProviderFailureClass::Protocol,
            "protocol",
            false,
        ),
        (
            HermesError::Timeout("request timed out".to_owned()),
            ProviderFailureClass::Timeout,
            "timeout",
            true,
        ),
    ];
    for (terminal_error, expected_class, expected_reason, expected_retryable) in cases {
        let provider = Arc::new(TransientThenFinalProvider {
            transient_class: ProviderFailureClass::RateLimit,
            transient_reset: Some(4_102_444_800),
            final_recorded: None,
            final_result: Mutex::new(Some(Err(terminal_error))),
        });
        let harness = Harness::new(provider, 4);
        let observer = Arc::new(RecordingObserver::default());
        harness.agent.add_turn_observer(observer.clone());
        let session = harness.agent.new_session("stale-error", "test").unwrap();

        let _ = harness
            .agent
            .run_turn(&session.id, "hello", watch::channel(false).1)
            .await
            .unwrap_err();

        let end = observer.only_end();
        assert!(!end.completed);
        assert_eq!(end.exit_reason, expected_reason);
        assert_eq!(end.failure_class, Some(expected_class));
        assert_eq!(end.failure_retryable, Some(expected_retryable));
        assert_eq!(end.failure_resets_at, None);
        assert_eq!(end.failure_attempts, Some(2));
    }

    // A transport-recorded AuthPermanent after rotated 401 must be preserved without
    // downgrading to Auth or double-counting attempts.
    let provider = Arc::new(TransientThenFinalProvider {
        transient_class: ProviderFailureClass::Auth,
        transient_reset: None,
        final_recorded: Some(ProviderFailureClass::AuthPermanent),
        final_result: Mutex::new(Some(Err(HermesError::Provider(
            "HTTP 401: rejected after rotation".to_owned(),
        )))),
    });
    let harness = Harness::new(provider, 4);
    let observer = Arc::new(RecordingObserver::default());
    harness.agent.add_turn_observer(observer.clone());
    let session = harness.agent.new_session("auth-perm", "test").unwrap();

    let _ = harness
        .agent
        .run_turn(&session.id, "hello", watch::channel(false).1)
        .await
        .unwrap_err();

    let end = observer.only_end();
    assert_eq!(end.exit_reason, "auth_permanent");
    assert_eq!(end.failure_class, Some(ProviderFailureClass::AuthPermanent));
    assert_eq!(end.failure_retryable, Some(false));
    assert_eq!(end.failure_resets_at, None);
    assert_eq!(end.failure_attempts, Some(2));
}
