//! `hermes-agent` crate of the Hermes Agent Rust workspace.
//!
//! The crate provides the prompt-stable turn engine, depth-bounded subagent
//! delegation, context compression, tool interception and approval contracts,
//! deterministic system-prompt construction, and redacted trajectory writing.

#![forbid(unsafe_code)]

pub mod compressor;
pub mod delegate;
pub mod engine;
pub mod interceptor;
pub mod observer;
pub mod prompt;
pub mod trajectory;

pub use compressor::{CompressionOutcome, ContextCompressor};
pub use delegate::{IntoSessionId, SubagentOutcome, SubagentSpec, run_subagent};
pub use engine::{AIAgent, AgentConfig, TurnOutcome};
pub use hermes_providers::diagnostics::{
    FirstOutputKind, TurnTrace, TurnTraceGuard, current_turn_trace, scope_turn_trace,
    scope_without_turn_trace,
};
pub use interceptor::{
    AllowAllApprovalHandler, ApprovalHandler, ApprovalRequest, DenyAllApprovalHandler,
    NoopToolInterceptor, ToolInterceptor,
};
pub use observer::{NoopTurnObserver, TurnEndInfo, TurnObserver, TurnStartInfo};
pub use prompt::{DEFAULT_SKILL_INDEX_LIMIT, build_system_prompt, render_system_prompt};
pub use trajectory::{TrajectoryTurn, TrajectoryWriter};

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use chrono::Utc;
    use hermes_core::{
        AgentEvent, ApprovalChoice, ApprovalConfig, ApprovalMode, HermesConfig, HermesError,
        HermesHome, HermesResult, Message, Role, SecretScope, SessionId, TerminalBackendKind,
        TokenUsage, ToolCall,
    };
    use hermes_providers::types::{ChatResponse, LlmProvider, MockProvider};
    use hermes_skills::{SkillFrontmatter, SkillManager};
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, ExecOutput, ExecRequest, TerminalBackend};
    use hermes_tools::registry::ToolRegistry;
    use hermes_tools::state_tools::DelegateTaskTool;
    use hermes_tools::trait_def::{Tool, ToolContext, ToolResult};
    use serde_json::Value;
    use tempfile::{TempDir, tempdir};
    use tokio::sync::broadcast::error::TryRecvError;
    use tokio::sync::watch;
    use tokio::time::{Duration, timeout};

    use super::*;

    /// Test-only foreground terminal backend.
    struct TestTerminal;

    #[async_trait::async_trait]
    impl TerminalBackend for TestTerminal {
        fn kind(&self) -> TerminalBackendKind {
            TerminalBackendKind::Local
        }

        async fn execute(&self, _request: &ExecRequest) -> HermesResult<ExecOutput> {
            Ok(ExecOutput {
                exit_code: 0,
                stdout: "test-terminal".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
                duration_ms: 0,
            })
        }
    }

    /// Counting test tool with optional domain-level failure.
    struct CountingTool {
        name: &'static str,
        toolset: &'static str,
        calls: Arc<AtomicUsize>,
        fail: bool,
    }

    #[async_trait::async_trait]
    impl Tool for CountingTool {
        fn name(&self) -> &str {
            self.name
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn description(&self) -> &str {
            "Count invocations from engine tests."
        }

        fn toolset(&self) -> &str {
            self.toolset
        }

        fn parameters_schema(&self) -> Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Ok(ToolResult::err("simulated failure"))
            } else {
                Ok(ToolResult::ok("tool-ok"))
            }
        }
    }

    /// Tool that never completes, used to hold a batch open for cancellation.
    struct PendingTool;

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl Tool for PendingTool {
        fn name(&self) -> &str {
            "pending_tool"
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn description(&self) -> &str {
            "Block until the turn is cancelled."
        }

        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            std::future::pending::<HermesResult<ToolResult>>().await
        }
    }

    /// Scripted human approval callback for deterministic tests.
    struct ScriptedApprovalHandler {
        choices: Mutex<VecDeque<ApprovalChoice>>,
        calls: AtomicUsize,
    }

    impl ScriptedApprovalHandler {
        fn new(choices: Vec<ApprovalChoice>) -> Self {
            Self {
                choices: Mutex::new(VecDeque::from(choices)),
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl ApprovalHandler for ScriptedApprovalHandler {
        async fn request_approval(
            &self,
            _request: ApprovalRequest,
        ) -> HermesResult<ApprovalChoice> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut choices = self.choices.lock().unwrap();
            Ok(choices.pop_front().unwrap_or(ApprovalChoice::Deny))
        }
    }

    /// Fully wired agent fixture owning its temporary directory.
    struct TestHarness {
        _dir: TempDir,
        home: HermesHome,
        agent: Arc<AIAgent>,
        store: Arc<StateStore>,
        skills: Arc<SkillManager>,
        provider: Arc<MockProvider>,
    }

    impl TestHarness {
        fn new(
            config: HermesConfig,
            context_window: usize,
            responses: Vec<ChatResponse>,
            tools: Vec<Arc<dyn Tool>>,
            handler: Arc<dyn ApprovalHandler>,
        ) -> Self {
            Self::with_secrets(
                config,
                context_window,
                responses,
                tools,
                handler,
                SecretScope::in_memory(),
            )
        }

        fn with_secrets(
            config: HermesConfig,
            context_window: usize,
            responses: Vec<ChatResponse>,
            tools: Vec<Arc<dyn Tool>>,
            handler: Arc<dyn ApprovalHandler>,
            secrets: SecretScope,
        ) -> Self {
            let dir = tempdir().unwrap();
            let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
            home.ensure_layout().unwrap();
            let workspace = dir.path().join("workspace");
            fs::create_dir_all(&workspace).unwrap();
            let store = Arc::new(StateStore::open_in_memory().unwrap());
            let skills = Arc::new(SkillManager::new(&home, Vec::new()));
            let secrets = Arc::new(secrets);
            let mut registry = ToolRegistry::new();
            for tool in tools {
                registry.register(tool);
            }
            let provider = Arc::new(MockProvider::new(responses));
            let provider_dyn: Arc<dyn LlmProvider> = provider.clone();
            let terminal: Arc<dyn TerminalBackend> = Arc::new(TestTerminal);
            let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
            let agent = Arc::new(
                AIAgent::new(
                    AgentConfig {
                        config,
                        context_window,
                        workspace_root: workspace,
                        home: home.clone(),
                    },
                    provider_dyn,
                    Arc::new(registry),
                    Arc::clone(&store),
                    Arc::clone(&skills),
                    Arc::clone(&secrets),
                    handler,
                    terminal,
                    background,
                    Vec::new(),
                )
                .unwrap(),
            );
            Self {
                _dir: dir,
                home,
                agent,
                store,
                skills,
                provider,
            }
        }
    }

    fn base_config() -> HermesConfig {
        let mut config = HermesConfig {
            max_iterations: 8,
            ..HermesConfig::default()
        };
        config.approval.mode = ApprovalMode::Smart;
        config.compression.enabled = true;
        config.compression.threshold_pct = 60;
        config.compression.keep_recent_turns = 2;
        config.memory.enabled = true;
        config.memory.nudge_every_turns = 10;
        config
    }

    fn usage(input_tokens: u64, output_tokens: u64) -> TokenUsage {
        TokenUsage {
            input_tokens,
            output_tokens,
            ..TokenUsage::default()
        }
    }

    fn final_response(text: &str) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(text, None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "mock-model".to_owned(),
        }
    }

    fn final_response_with_usage(text: &str, token_usage: TokenUsage) -> ChatResponse {
        ChatResponse {
            usage: token_usage,
            ..final_response(text)
        }
    }

    fn tool_response(call: ToolCall) -> ChatResponse {
        ChatResponse {
            message: Message::assistant("", None, vec![call]),
            usage: TokenUsage::default(),
            finish_reason: "tool_calls".to_owned(),
            model: "mock-model".to_owned(),
        }
    }

    fn tool_call(id: &str, name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments,
        }
    }

    fn counting_tool(
        name: &'static str,
        toolset: &'static str,
        fail: bool,
    ) -> (Arc<CountingTool>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Arc::new(CountingTool {
                name,
                toolset,
                calls: Arc::clone(&calls),
                fail,
            }),
            calls,
        )
    }

    fn drain_events(
        receiver: &mut tokio::sync::broadcast::Receiver<AgentEvent>,
    ) -> Vec<AgentEvent> {
        let mut events = Vec::new();
        loop {
            match receiver.try_recv() {
                Ok(event) => events.push(event),
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
                Err(TryRecvError::Lagged(_)) => {}
            }
        }
        events
    }

    fn assert_alternation(messages: &[Message]) {
        assert_eq!(messages.first().unwrap().role, Role::System);
        for (index, message) in messages.iter().enumerate().skip(1) {
            assert_ne!(message.role, Role::System, "system prompt repeated");
            if message.role == Role::Tool {
                assert!(
                    matches!(messages[index - 1].role, Role::Assistant | Role::Tool),
                    "tool result without an assistant tool call at index {index}"
                );
                if messages[index - 1].role == Role::Assistant {
                    assert!(
                        messages[index - 1]
                            .tool_calls
                            .iter()
                            .any(|call| Some(&call.id) == message.tool_call_id.as_ref()),
                        "tool result id does not match its assistant call"
                    );
                }
            } else {
                assert_ne!(
                    message.role,
                    messages[index - 1].role,
                    "non-tool role repeated at index {index}"
                );
            }
        }
    }

    fn seed_history(store: &StateStore, session_id: &SessionId, turns: usize) {
        for index in 0..turns {
            store
                .append_message(
                    session_id,
                    &Message::user(format!(
                        "old user turn {index} with enough characters to count"
                    )),
                )
                .unwrap();
            store
                .append_message(
                    session_id,
                    &Message::assistant(
                        format!("old assistant turn {index} with a useful historical decision"),
                        None,
                        Vec::new(),
                    ),
                )
                .unwrap();
        }
    }

    // ---------------------------------------------------------------- crate

    #[test]
    fn crate_version_is_exposed() {
        assert_ne!(CRATE_VERSION, "");
        assert_eq!(CRATE_VERSION, env!("CARGO_PKG_VERSION"));
    }

    // ------------------------------------------------------------- sessions

    #[test]
    fn new_session_persists_exactly_one_system_prompt() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Demo", "cli").unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, Role::System);
        assert!(messages[0].content.contains("# Hermes Agent"));
        assert_eq!(session.message_count, 1);
        assert_eq!(
            harness
                .store
                .get_session(&session.id)
                .unwrap()
                .unwrap()
                .message_count,
            1
        );
    }

    #[tokio::test]
    async fn system_prompt_is_byte_stable_across_three_turns() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                final_response("one"),
                final_response("two"),
                final_response("three"),
            ],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Stable", "cli").unwrap();
        let original = harness.store.load_messages(&session.id).unwrap()[0]
            .content
            .clone();
        for input in ["first", "second", "third"] {
            harness
                .agent
                .run_turn(&session.id, input, watch::channel(false).1)
                .await
                .unwrap();
            let messages = harness.store.load_messages(&session.id).unwrap();
            assert_eq!(messages[0].content, original);
            assert_eq!(
                messages
                    .iter()
                    .filter(|message| message.role == Role::System)
                    .count(),
                1
            );
        }
    }

    #[tokio::test]
    async fn slash_skill_injection_never_mutates_system_prompt() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("skill handled")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let frontmatter = SkillFrontmatter {
            name: "deploy".to_owned(),
            description: "Ship the stack.".to_owned(),
            ..SkillFrontmatter::default()
        };
        harness
            .skills
            .create(&frontmatter, "DEPLOY BODY INSTRUCTIONS")
            .unwrap();
        let session = harness.agent.new_session("Skill", "cli").unwrap();
        let original_system = harness.store.load_messages(&session.id).unwrap()[0]
            .content
            .clone();
        harness
            .agent
            .run_turn(&session.id, "/deploy ship it now", watch::channel(false).1)
            .await
            .unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(messages[0].content, original_system);
        let injected = messages
            .iter()
            .find(|message| message.role == Role::User)
            .unwrap();
        assert!(injected.content.contains("<skill_context name=\"deploy\">"));
        assert!(injected.content.contains("DEPLOY BODY INSTRUCTIONS"));
        assert!(injected.content.contains("ship it now"));
        assert!(!messages[0].content.contains("DEPLOY BODY INSTRUCTIONS"));
    }

    #[tokio::test]
    async fn strict_role_alternation_survives_tools_and_multiple_turns() {
        let (tool, calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("first done"),
                final_response("second done"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Alternation", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "use a tool", watch::channel(false).1)
            .await
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "again", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_alternation(&harness.store.load_messages(&session.id).unwrap());
    }

    // ----------------------------------------------------------------- tools

    #[tokio::test]
    async fn tool_execution_allowed_runs_registered_tool() {
        let (tool, calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("finished"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Tools", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "read", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(outcome.final_response, "finished");
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(
            messages.iter().any(|message| {
                message.role == Role::Tool && message.content.contains("tool-ok")
            })
        );
    }

    #[tokio::test]
    async fn approval_deny_skips_tool_execution() {
        let (tool, calls) = counting_tool("write_file", "filesystem", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![ApprovalChoice::Deny]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "write_file",
                    serde_json::json!({"path": "x", "content": "y"}),
                )),
                final_response("denied and done"),
            ],
            vec![tool as Arc<dyn Tool>],
            handler,
        );
        let session = harness.agent.new_session("Deny", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "write", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::Tool && message.content.to_lowercase().contains("denied")
        }));
    }

    #[tokio::test]
    async fn approval_approve_once_executes_tool() {
        let (tool, calls) = counting_tool("write_file", "filesystem", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveOnce,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "write_file",
                    serde_json::json!({"path": "x", "content": "y"}),
                )),
                final_response("approved"),
            ],
            vec![tool as Arc<dyn Tool>],
            handler,
        );
        let session = harness.agent.new_session("Approve", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "write", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn approval_approve_session_updates_engine_for_later_calls() {
        let (tool, calls) = counting_tool("terminal", "terminal", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "terminal",
                    serde_json::json!({"command": "mkdir build"}),
                )),
                final_response("first"),
                tool_response(tool_call(
                    "call-2",
                    "terminal",
                    serde_json::json!({"command": "mkdir build"}),
                )),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness
            .agent
            .new_session("Session approval", "cli")
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(handler.calls(), 1);
    }

    #[tokio::test]
    async fn approve_session_covers_non_terminal_tool_names() {
        let (tool, calls) = counting_tool("write_file", "filesystem", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "write_file",
                    serde_json::json!({"path": "x", "content": "one"}),
                )),
                final_response("first"),
                tool_response(tool_call(
                    "call-2",
                    "write_file",
                    serde_json::json!({"path": "y", "content": "two"}),
                )),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness
            .agent
            .new_session("Session tool approval", "cli")
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(handler.calls(), 1);
    }

    async fn assert_dynamic_execution_needs_approval_for_every_payload(
        tool_name: &'static str,
        first_args: Value,
        second_args: Value,
    ) {
        let (tool, calls) = counting_tool(tool_name, "test", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call("call-1", tool_name, first_args)),
                final_response("first"),
                tool_response(tool_call("call-2", tool_name, second_args)),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness
            .agent
            .new_session("Per-payload approval", "cli")
            .unwrap();
        for input in ["one", "two"] {
            harness
                .agent
                .run_turn(&session.id, input, watch::channel(false).1)
                .await
                .unwrap();
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(handler.calls(), 2);
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::Tool && message.content.to_lowercase().contains("denied")
        }));
    }

    #[tokio::test]
    async fn approve_session_does_not_cover_later_code_execution_payloads() {
        assert_dynamic_execution_needs_approval_for_every_payload(
            "code_execution",
            serde_json::json!({"language": "python", "code": "print('first')"}),
            serde_json::json!({"language": "python", "code": "print('second')"}),
        )
        .await;
    }

    #[tokio::test]
    async fn approve_session_does_not_cover_later_browser_evaluate_payloads() {
        assert_dynamic_execution_needs_approval_for_every_payload(
            "browser",
            serde_json::json!({"action": "evaluate", "expression": "1 + 1"}),
            serde_json::json!({"action": " evaluate ", "expression": "2 + 2"}),
        )
        .await;
    }

    #[tokio::test]
    async fn tool_errors_become_recoverable_tool_results() {
        let (tool, calls) = counting_tool("read_file", "filesystem", true);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("recovered"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Errors", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "read", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "recovered");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            harness
                .store
                .load_messages(&session.id)
                .unwrap()
                .iter()
                .any(|message| {
                    message.role == Role::Tool && message.content.contains("simulated failure")
                })
        );
    }

    #[tokio::test]
    async fn learning_nudge_is_injected_on_error_recovery() {
        let mut config = base_config();
        config.memory.nudge_every_turns = 1;
        let (tool, _) = counting_tool("read_file", "filesystem", true);
        let harness = TestHarness::new(
            config,
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("after nudge"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Nudge", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "read", watch::channel(false).1)
            .await
            .unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::User && message.content.contains("Learning hint")
        }));
    }

    // ----------------------------------------------------------------- steer

    #[tokio::test]
    async fn steer_is_placed_after_all_tool_results() {
        let (tool, _) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("steered"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Steer", "cli").unwrap();
        harness.agent.queue_steer("focus on the failing test");
        let outcome = harness
            .agent
            .run_turn(&session.id, "start", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "steered");
        let messages = harness.store.load_messages(&session.id).unwrap();
        let tool_index = messages
            .iter()
            .position(|message| message.role == Role::Tool)
            .unwrap();
        let steer_index = messages
            .iter()
            .position(|message| {
                message.role == Role::User && message.content.contains("focus on the failing test")
            })
            .unwrap();
        assert!(steer_index > tool_index);
        let requests = harness.provider.recorded_requests();
        let second = requests.get(1).unwrap();
        assert_eq!(second.messages.last().unwrap().role, Role::User);
        assert_eq!(second.messages[second.messages.len() - 2].role, Role::Tool);
    }

    #[tokio::test]
    async fn multiple_steers_are_combined_into_one_user_message() {
        let (tool, _) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("steered"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Steer multiple", "cli").unwrap();
        harness.agent.queue_steer("first steer");
        harness.agent.queue_steer("second steer");
        harness
            .agent
            .run_turn(&session.id, "start", watch::channel(false).1)
            .await
            .unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        let combined = messages
            .iter()
            .filter(|message| message.role == Role::User)
            .filter(|message| message.content.contains("first steer"))
            .collect::<Vec<_>>();
        assert_eq!(combined.len(), 1);
        assert!(combined[0].content.contains("second steer"));
        assert_alternation(&messages);
    }

    // -------------------------------------------------------- max iterations

    #[tokio::test]
    async fn max_iterations_runs_exactly_one_grace_turn() {
        let mut config = base_config();
        config.max_iterations = 1;
        let (tool, calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            config,
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("grace response"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Grace", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "go", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.iterations, 2);
        assert_eq!(outcome.final_response, "grace response");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let requests = harness.provider.recorded_requests();
        assert_eq!(requests.len(), 2);
        assert!(!requests[0].tools.is_empty());
        assert!(requests[1].tools.is_empty());
    }

    #[tokio::test]
    async fn grace_turn_ignores_illegal_tool_calls() {
        let mut config = base_config();
        config.max_iterations = 1;
        let (tool, calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            config,
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                tool_response(tool_call(
                    "call-2",
                    "read_file",
                    serde_json::json!({"path": "y"}),
                )),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Grace tools", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "go", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.iterations, 2);
        assert!(
            outcome
                .final_response
                .contains("maximum number of iterations")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.last().unwrap().tool_calls.is_empty());
    }

    // ----------------------------------------------------------- compression

    #[test]
    fn deterministic_compression_preserves_tool_call_pairs() {
        let call = tool_call("call-pair", "read_file", serde_json::json!({"path": "x"}));
        let messages = vec![
            Message::system("SYSTEM BYTES"),
            Message::user("oldest user"),
            Message::assistant("oldest assistant", None, Vec::new()),
            Message::user("tool turn"),
            Message::assistant("", None, vec![call.clone()]),
            Message::tool_result(call.id.clone(), call.name.clone(), "tool output"),
            Message::user("latest user"),
        ];
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 10,
            keep_recent_turns: 2,
            model: None,
        });
        let first = compressor.compress_deterministic(&messages, 2);
        let second = compressor.compress_deterministic(&messages, 2);
        assert!(first.compressed);
        assert_eq!(first.messages, second.messages);
        assert_eq!(first.messages[0], messages[0]);
        let call_index = first
            .messages
            .iter()
            .position(|message| {
                message
                    .tool_calls
                    .iter()
                    .any(|candidate| candidate.id == call.id)
            })
            .unwrap();
        assert!(
            first.messages[call_index + 1..]
                .iter()
                .any(|message| message.role == Role::Tool
                    && message.tool_call_id.as_deref() == Some(call.id.as_str()))
        );
    }

    #[test]
    fn compression_preserves_system_prompt_byte_for_byte() {
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 10,
            keep_recent_turns: 1,
            model: None,
        });
        let mut messages = vec![
            Message::system("EXACT SYSTEM PROMPT"),
            Message::user("ancient one"),
            Message::assistant("ancient reply", None, Vec::new()),
        ];
        for index in 0..6 {
            messages.push(Message::user(format!("history user {index}")));
            messages.push(Message::assistant(
                format!("history assistant {index}"),
                None,
                Vec::new(),
            ));
        }
        messages.push(Message::user("current"));
        let outcome = compressor.compress_deterministic(&messages, 1);
        assert!(outcome.compressed);
        assert_eq!(outcome.messages[0].content, "EXACT SYSTEM PROMPT");
        assert_eq!(outcome.messages[0], messages[0]);
    }

    #[tokio::test]
    async fn compression_event_is_emitted_and_persisted() {
        let mut config = base_config();
        config.compression.threshold_pct = 10;
        config.compression.keep_recent_turns = 1;
        let harness = TestHarness::new(
            config,
            64,
            vec![final_response("compressed turn")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Compression", "cli").unwrap();
        seed_history(&harness.store, &session.id, 4);
        let system = harness.store.load_messages(&session.id).unwrap()[0]
            .content
            .clone();
        let mut receiver = harness.agent.subscribe();
        let outcome = harness
            .agent
            .run_turn(&session.id, "newest input", watch::channel(false).1)
            .await
            .unwrap();
        assert!(outcome.compressed);
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::ContextCompressed {
                before_messages,
                after_messages,
            } if before_messages > after_messages
        )));
        assert_eq!(
            harness.store.load_messages(&session.id).unwrap()[0].content,
            system
        );
        assert!(
            !harness
                .store
                .list_compressions(&session.id)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn compression_falls_back_when_provider_fails() {
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 10,
            keep_recent_turns: 1,
            model: None,
        });
        let mut messages = vec![Message::system("SYS")];
        for index in 0..5 {
            messages.push(Message::user(format!("user {index} {}", "x".repeat(200))));
            messages.push(Message::assistant(
                format!("assistant {index}"),
                None,
                Vec::new(),
            ));
        }
        messages.push(Message::user("current"));
        let provider = MockProvider::new(Vec::new());
        let outcome = compressor
            .compress_with_provider(&provider, "mock-model", &messages, 64)
            .await
            .unwrap();
        assert!(outcome.compressed);
        assert_eq!(outcome.messages[0], messages[0]);
    }

    // ---------------------------------------------------------- cancellation

    #[tokio::test]
    async fn cancellation_before_turn_stops_before_provider_call() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("never")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Cancel", "cli").unwrap();
        let (sender, receiver) = watch::channel(false);
        sender.send(true).unwrap();
        let error = harness
            .agent
            .run_turn(&session.id, "stop", receiver)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        assert!(harness.provider.recorded_requests().is_empty());
        assert_eq!(harness.store.load_messages(&session.id).unwrap().len(), 1);
    }

    // ------------------------------------------------------------- subagents

    #[tokio::test]
    async fn subagent_delegation_creates_lineage_and_events() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("child completed the task")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Parent", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        let outcome = run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                role: "researcher".to_owned(),
                prompt: "inspect the repository".to_owned(),
                max_iterations: 4,
            },
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap();
        assert!(outcome.ok);
        assert!(outcome.summary.contains("child completed"));
        let children = harness.store.list_child_sessions(&parent.id).unwrap();
        assert_eq!(children.len(), 1);
        assert_eq!(children[0].id, outcome.child_session_id);
        assert_eq!(children[0].parent_session_id, Some(parent.id.clone()));
        let child_messages = harness
            .store
            .load_messages(&outcome.child_session_id)
            .unwrap();
        assert_eq!(child_messages[0].role, Role::System);
        assert!(child_messages.iter().any(|message| {
            message.role == Role::User && message.content.contains("inspect the repository")
        }));
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::SubagentUpdated { state, .. } if state == "running"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::SubagentUpdated { state, .. } if state == "completed"
        )));
    }

    #[tokio::test]
    async fn subagent_depth_cap_rejects_without_creating_child() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Parent depth", "cli").unwrap();
        let error = run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                role: "too deep".to_owned(),
                prompt: "should not run".to_owned(),
                max_iterations: 1,
            },
            2,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert!(
            harness
                .store
                .list_child_sessions(&parent.id)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn subagent_failure_marks_outcome_and_emits_failed() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Parent fail", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        let outcome = run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                role: "broken".to_owned(),
                prompt: "fail now".to_owned(),
                max_iterations: 1,
            },
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap();
        assert!(!outcome.ok);
        assert!(!outcome.summary.is_empty());
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::SubagentUpdated { state, .. } if state == "failed"
        )));
        let child_messages = harness
            .store
            .load_messages(&outcome.child_session_id)
            .unwrap();
        assert!(child_messages.iter().any(|message| {
            message.role == Role::Assistant && message.content.contains("failed")
        }));
    }

    // ------------------------------------------------------------ trajectory

    #[tokio::test]
    async fn trajectory_redacts_known_secrets() {
        let secret = "super-secret-value-42";
        let mut secrets = SecretScope::in_memory();
        secrets.set("API_TOKEN", secret).unwrap();
        let mut config = base_config();
        config.save_trajectories = true;
        let harness = TestHarness::with_secrets(
            config,
            128_000,
            vec![final_response(&format!("leaked {secret} in answer"))],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
            secrets,
        );
        let session = harness.agent.new_session("Trajectory", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "run", watch::channel(false).1)
            .await
            .unwrap();
        let mut contents = String::new();
        for entry in fs::read_dir(harness.home.trajectories_dir()).unwrap() {
            let path = entry.unwrap().path();
            contents.push_str(&fs::read_to_string(path).unwrap());
        }
        assert!(!contents.contains(secret));
        assert!(contents.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn trajectory_record_contains_session_turn_and_messages() {
        let mut config = base_config();
        config.save_trajectories = true;
        let harness = TestHarness::new(
            config,
            128_000,
            vec![final_response("recorded")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness
            .agent
            .new_session("Trajectory record", "cli")
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "run", watch::channel(false).1)
            .await
            .unwrap();
        let path = fs::read_dir(harness.home.trajectories_dir())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let value: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(value["session_id"], session.id.as_str());
        assert_eq!(value["turn"].as_u64(), Some(1));
        assert!(value["messages"].as_array().is_some());
    }

    // ----------------------------------------------------------------- events

    #[tokio::test]
    async fn live_event_stream_emits_text_and_completion() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("live stream text")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Events", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        harness
            .agent
            .run_turn(&session.id, "stream", watch::channel(false).1)
            .await
            .unwrap();
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TextDelta { delta } if delta.contains("live stream text")
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnStarted { session_id, .. } if session_id == &session.id
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { final_response, .. } if final_response == "live stream text"
        )));
    }

    #[tokio::test]
    async fn multiple_subscribers_receive_the_same_live_turn_events() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("broadcast")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Broadcast", "cli").unwrap();
        let mut first = harness.agent.subscribe();
        let mut second = harness.agent.subscribe();
        harness
            .agent
            .run_turn(&session.id, "hello", watch::channel(false).1)
            .await
            .unwrap();
        let first_events = drain_events(&mut first);
        let second_events = drain_events(&mut second);
        assert!(
            first_events
                .iter()
                .any(|event| matches!(event, AgentEvent::TurnCompleted { .. }))
        );
        assert!(
            second_events
                .iter()
                .any(|event| matches!(event, AgentEvent::TurnCompleted { .. }))
        );
    }

    // ------------------------------------------------------------------ usage

    #[tokio::test]
    async fn session_usage_accumulates_across_turns() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                final_response_with_usage("one", usage(10, 5)),
                final_response_with_usage("two", usage(3, 2)),
            ],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Usage", "cli").unwrap();
        let first = harness
            .agent
            .run_turn(&session.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(first.usage, usage(10, 5));
        let second = harness
            .agent
            .run_turn(&session.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        let expected = usage(13, 7);
        assert_eq!(second.usage, usage(3, 2));
        let stored = harness.store.get_session(&session.id).unwrap().unwrap();
        assert_eq!(stored.usage, expected);
        assert_eq!(
            stored.message_count,
            harness.store.load_messages(&session.id).unwrap().len()
        );
    }

    #[tokio::test]
    async fn empty_steer_instructions_are_ignored() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("ok")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Empty steer", "cli").unwrap();
        harness.agent.queue_steer("   ");
        harness
            .agent
            .run_turn(&session.id, "hello", watch::channel(false).1)
            .await
            .unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(
            messages
                .iter()
                .filter(|message| message.role == Role::User)
                .count(),
            1
        );
    }

    #[test]
    fn approval_request_carries_policy_context() {
        let request = ApprovalRequest::new(
            SessionId("session".to_owned()),
            "terminal".to_owned(),
            serde_json::json!({"command": "mkdir x"}),
            "requires approval".to_owned(),
            hermes_security::RiskLevel::Medium,
        );
        assert_eq!(request.session_id.as_str(), "session");
        assert_eq!(request.tool_name, "terminal");
        assert_eq!(request.risk, hermes_security::RiskLevel::Medium);
        assert!(request.arguments.get("command").is_some());
    }

    #[test]
    fn approval_config_modes_roundtrip_through_engine_construction() {
        for mode in [
            ApprovalMode::Ask,
            ApprovalMode::Safe,
            ApprovalMode::Smart,
            ApprovalMode::Yolo,
        ] {
            let mut config = base_config();
            config.approval = ApprovalConfig {
                mode,
                ..ApprovalConfig::default()
            };
            let harness = TestHarness::new(
                config,
                128_000,
                Vec::new(),
                Vec::new(),
                Arc::new(AllowAllApprovalHandler),
            );
            assert_eq!(harness.agent.config().approval.mode, mode);
        }
    }

    #[test]
    fn trajectory_turn_constructor_keeps_metadata() {
        let now = Utc::now();
        let session_id = SessionId("trajectory-session".to_owned());
        let turn = TrajectoryTurn::new(
            session_id.clone(),
            3,
            true,
            usage(1, 2),
            "final".to_owned(),
            vec![Message::user("hello")],
        );
        assert_eq!(turn.session_id, session_id);
        assert_eq!(turn.turn, 3);
        assert!(turn.compressed);
        assert_eq!(turn.usage, usage(1, 2));
        assert_eq!(turn.final_response, "final");
        assert!(turn.messages[0].created_at >= now);
    }

    #[test]
    fn single_turn_tool_loop_compresses_without_splitting_pairs() {
        let mut messages = vec![
            Message::system("SYSTEM BYTES"),
            Message::user("INITIAL USER PROMPT"),
        ];
        for index in 0..10 {
            let call = tool_call(
                &format!("call-{index}"),
                "read_file",
                serde_json::json!({"path": format!("{index}.txt")}),
            );
            messages.push(Message::assistant("", None, vec![call.clone()]));
            messages.push(Message::tool_result(
                call.id.clone(),
                call.name.clone(),
                format!("tool output {index}"),
            ));
        }
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 1,
            keep_recent_turns: 1,
            model: None,
        });
        let outcome = compressor.compress_deterministic(&messages, 1);
        assert!(outcome.compressed);
        assert_eq!(outcome.messages[0], messages[0]);
        assert_eq!(outcome.messages[1].role, Role::User);
        assert!(
            outcome.messages[1]
                .content
                .starts_with("INITIAL USER PROMPT")
        );
        assert!(outcome.messages[1].content.contains("<compressed_context>"));
        assert_alternation(&outcome.messages);
        assert_eq!(
            &outcome.messages[outcome.messages.len() - 2..],
            &messages[messages.len() - 2..]
        );
        for (index, message) in outcome.messages.iter().enumerate() {
            for call in &message.tool_calls {
                assert!(
                    outcome.messages[index + 1..].iter().any(|candidate| {
                        candidate.role == Role::Tool
                            && candidate.tool_call_id.as_deref() == Some(call.id.as_str())
                    }),
                    "tool call {} was split from its result",
                    call.id
                );
            }
        }
    }

    #[tokio::test]
    async fn approval_request_emits_live_event() {
        let (tool, _) = counting_tool("write_file", "filesystem", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveOnce,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-approval",
                    "write_file",
                    serde_json::json!({"path": "x", "content": "y"}),
                )),
                final_response("approved"),
            ],
            vec![tool as Arc<dyn Tool>],
            handler,
        );
        let session = harness.agent.new_session("Approval event", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        harness
            .agent
            .run_turn(&session.id, "write", watch::channel(false).1)
            .await
            .unwrap();
        let events = drain_events(&mut receiver);
        let requested = events
            .iter()
            .find_map(|event| match event {
                AgentEvent::ApprovalRequested {
                    call_id,
                    tool,
                    command_preview,
                    risk,
                    reason,
                } => Some((
                    call_id.clone(),
                    tool.clone(),
                    command_preview.clone(),
                    risk.clone(),
                    reason.clone(),
                )),
                _ => None,
            })
            .unwrap();
        assert_eq!(requested.0, "call-approval");
        assert_eq!(requested.1, "write_file");
        assert!(!requested.2.is_empty());
        assert_eq!(requested.3, "medium");
        assert!(!requested.4.is_empty());
    }

    #[tokio::test]
    async fn approve_session_is_isolated_between_sessions() {
        let (tool, calls) = counting_tool("terminal", "terminal", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-a",
                    "terminal",
                    serde_json::json!({"command": "mkdir build"}),
                )),
                final_response("first"),
                tool_response(tool_call(
                    "call-b",
                    "terminal",
                    serde_json::json!({"command": "mkdir build"}),
                )),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let first = harness.agent.new_session("First", "cli").unwrap();
        let second = harness.agent.new_session("Second", "cli").unwrap();
        harness
            .agent
            .run_turn(&first.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        harness
            .agent
            .run_turn(&second.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(handler.calls(), 2);
    }

    #[tokio::test]
    async fn steer_session_is_isolated_between_sessions() {
        let (tool, _) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-steer",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("first complete"),
                final_response("second before steer"),
                final_response("second after steer"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let first = harness.agent.new_session("First steer", "cli").unwrap();
        let second = harness.agent.new_session("Second steer", "cli").unwrap();
        harness
            .agent
            .steer_session(&second.id, "SECOND-SESSION-ONLY STEER");
        harness
            .agent
            .run_turn(&first.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        assert!(
            !harness
                .store
                .load_messages(&first.id)
                .unwrap()
                .iter()
                .any(|message| message.content.contains("SECOND-SESSION-ONLY STEER"))
        );
        harness
            .agent
            .run_turn(&second.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        assert!(
            harness
                .store
                .load_messages(&second.id)
                .unwrap()
                .iter()
                .any(|message| message.content.contains("SECOND-SESSION-ONLY STEER"))
        );
    }

    #[tokio::test]
    async fn mid_batch_cancellation_preserves_tool_call_pairing() {
        let calls = vec![
            tool_call(
                "call-pending-1",
                "pending_tool",
                serde_json::json!({"step": 1}),
            ),
            tool_call(
                "call-pending-2",
                "pending_tool",
                serde_json::json!({"step": 2}),
            ),
        ];
        let response = ChatResponse {
            message: Message::assistant("", None, calls),
            usage: TokenUsage::default(),
            finish_reason: "tool_calls".to_owned(),
            model: "mock-model".to_owned(),
        };
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![response],
            vec![Arc::new(PendingTool) as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness
            .agent
            .new_session("Cancellation pairing", "cli")
            .unwrap();
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let mut receiver = harness.agent.subscribe();
        let agent = Arc::clone(&harness.agent);
        let session_id = session.id.clone();
        let turn =
            tokio::spawn(async move { agent.run_turn(&session_id, "start", cancel_rx).await });
        timeout(Duration::from_secs(2), async {
            loop {
                match receiver.recv().await {
                    Ok(AgentEvent::ToolStarted { call_id, .. }) if call_id == "call-pending-1" => {
                        break;
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        })
        .await
        .unwrap();
        cancel_tx.send(true).unwrap();
        let error = turn.await.unwrap().unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        let messages = harness.store.load_messages(&session.id).unwrap();
        let assistant_index = messages
            .iter()
            .position(|message| message.tool_calls.len() == 2)
            .unwrap();
        assert_eq!(messages[assistant_index].tool_calls[0].id, "call-pending-1");
        assert_eq!(messages[assistant_index].tool_calls[1].id, "call-pending-2");
        assert_eq!(messages[assistant_index + 1].role, Role::Tool);
        assert_eq!(
            messages[assistant_index + 1].tool_call_id.as_deref(),
            Some("call-pending-1")
        );
        assert_eq!(messages[assistant_index + 2].role, Role::Tool);
        assert_eq!(
            messages[assistant_index + 2].tool_call_id.as_deref(),
            Some("call-pending-2")
        );
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnFailed { session_id, .. } if session_id == &session.id
        )));
        assert_alternation(&messages);
    }

    #[test]
    fn recursive_trajectory_redaction_preserves_valid_json() {
        let secret = "quoted\"value\\with\nnewline";
        let mut secrets = SecretScope::in_memory();
        secrets.set("TOKEN", secret).unwrap();
        let directory = tempdir().unwrap();
        let writer = TrajectoryWriter::new(directory.path().join("trajectories"));
        let call = tool_call(
            "call-redact",
            "read_file",
            serde_json::json!({"nested": {"value": secret}, secret: "adjacent"}),
        );
        let messages = vec![
            Message::system("system"),
            Message::user(format!("leak {secret}")),
            Message::assistant("", None, vec![call]),
        ];
        let turn = TrajectoryTurn::new(
            SessionId("redaction".to_owned()),
            1,
            false,
            TokenUsage::default(),
            format!("final {secret}"),
            messages,
        );
        let path = writer.write(&turn, &secrets).unwrap();
        let raw = fs::read_to_string(path).unwrap();
        assert!(!raw.contains(secret));
        assert!(raw.contains("[REDACTED]"));
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert!(parsed["messages"].is_array());
    }

    #[tokio::test]
    async fn runtime_model_switch_changes_chat_request_model() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("model switched")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        harness.agent.set_model("runtime-model").unwrap();
        assert_eq!(harness.agent.current_model(), "runtime-model");
        let session = harness.agent.new_session("Model", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "hello", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(
            harness.provider.recorded_requests()[0].model,
            "runtime-model"
        );
    }

    #[tokio::test]
    async fn llm_delegate_task_runs_a_real_subagent() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-delegate",
                    "delegate_task",
                    serde_json::json!({"task": "inspect the child transcript", "role": "researcher"}),
                )),
                final_response("child result"),
                final_response("parent done"),
            ],
            vec![Arc::new(DelegateTaskTool::new()) as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Delegation", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&parent.id, "delegate", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "parent done");
        let children = harness.store.list_child_sessions(&parent.id).unwrap();
        assert_eq!(children.len(), 1);
        let messages = harness.store.load_messages(&parent.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::Tool && message.content.contains("child result")
        }));
    }

    #[tokio::test]
    async fn session_event_subscriptions_do_not_bleed_across_sessions() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("reply-alpha"), final_response("reply-beta")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let alpha = harness.agent.new_session("Alpha", "ws").unwrap();
        let beta = harness.agent.new_session("Beta", "ws").unwrap();
        let mut rx_alpha = harness.agent.subscribe_session(alpha.id.clone());
        let mut rx_beta = harness.agent.subscribe_session(beta.id.clone());

        harness
            .agent
            .run_turn(&alpha.id, "from alpha", watch::channel(false).1)
            .await
            .unwrap();
        harness
            .agent
            .run_turn(&beta.id, "from beta", watch::channel(false).1)
            .await
            .unwrap();

        let mut alpha_events = Vec::new();
        while let Ok(event) = rx_alpha.try_recv() {
            alpha_events.push(event);
        }
        let mut beta_events = Vec::new();
        while let Ok(event) = rx_beta.try_recv() {
            beta_events.push(event);
        }

        assert!(alpha_events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { session_id, final_response, .. }
                if session_id == &alpha.id && final_response == "reply-alpha"
        )));
        assert!(!alpha_events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnStarted { session_id, .. }
                | AgentEvent::TurnCompleted { session_id, .. }
                | AgentEvent::TurnFailed { session_id, .. }
                if session_id == &beta.id
        )));
        assert!(!alpha_events.iter().any(|event| matches!(
            event,
            AgentEvent::TextDelta { delta } if delta.contains("reply-beta")
        )));

        assert!(beta_events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { session_id, final_response, .. }
                if session_id == &beta.id && final_response == "reply-beta"
        )));
        assert!(!beta_events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnStarted { session_id, .. }
                | AgentEvent::TurnCompleted { session_id, .. }
                | AgentEvent::TurnFailed { session_id, .. }
                if session_id == &alpha.id
        )));
    }

    #[test]
    fn compression_with_preserve_initial_user_keeps_strict_role_alternation() {
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 10,
            keep_recent_turns: 1,
            model: None,
        });
        let call = tool_call("call-c1", "read_file", serde_json::json!({"path": "a"}));
        let messages = vec![
            Message::system("SYSTEM"),
            Message::user("original task"),
            Message::assistant("step 1", None, vec![call.clone()]),
            Message::tool_result(call.id, call.name, "output 1"),
            Message::assistant("step 2", None, Vec::new()),
            Message::user("follow up"),
            Message::assistant("final step", None, Vec::new()),
        ];
        let outcome = compressor.compress_deterministic(&messages, 1);
        assert!(outcome.compressed);
        assert_alternation(&outcome.messages);
        for pair in outcome.messages.windows(2) {
            assert!(
                !(pair[0].role == Role::User && pair[1].role == Role::User),
                "compression must never produce adjacent User messages"
            );
        }
    }

    #[tokio::test]
    async fn outer_turn_trace_is_isolated_across_sessions_and_owned_by_outer_guard() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("nested-b"), final_response("parent-a")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session_a = harness.agent.new_session("Parent", "cli").unwrap();
        let session_b = harness.agent.new_session("Other", "cli").unwrap();

        let guard = hermes_providers::diagnostics::TurnTraceGuard::new(session_a.id.to_string());
        let outer = guard.trace();
        hermes_providers::diagnostics::scope_turn_trace(outer.clone(), async {
            // A nested call for a different session must not hijack or finish outer's trace.
            let nested = harness
                .agent
                .run_turn(&session_b.id, "other session", watch::channel(false).1)
                .await
                .unwrap();
            assert_eq!(nested.final_response, "nested-b");
            assert!(outer.is_active());

            // Same-session call adopts outer without finishing it prematurely.
            let parent = harness
                .agent
                .run_turn(&session_a.id, "parent session", watch::channel(false).1)
                .await
                .unwrap();
            assert_eq!(parent.final_response, "parent-a");
            assert!(outer.is_active());
        })
        .await;
        drop(guard);
        assert!(!outer.is_active());
    }
}
